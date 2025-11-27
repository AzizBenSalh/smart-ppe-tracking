import cv2
import joblib
import numpy as np
import os
import time
from features_utils import extract_combined_features # Ton fichier utilitaire

# --- CONFIGURATION ---
MODEL_PATH = "modele_fusion.pkl"
VIDEO_PATH = r"C:\Users\azizb\OneDrive - SUPCOM\Bureau\projet_c_v\Recording 2025-11-23 004023.mp4" # <--- METTRE LE NOM DE TA VIDÉO ICI
OUTPUT_PATH = "resultat_chantier.avi"

# Optimisation Vidéo
PROCESS_EVERY_N_FRAMES = 5  # On ne détecte que toutes les 5 images (sinon trop lent)
RESIZE_WIDTH = 500          # On réduit la largeur pour aller plus vite

# Paramètres Détection (Identiques à detect_fusion.py)
PATCH_SIZE = (64, 128)
SCALE_FACTOR = 1.3
STEP_SIZE = 16 
CONFIDENCE_THRESHOLD = 0.90
CLASSES = {0: "Casque", 1: "Gilet", 2: "Fond"}
COLORS = {0: (0, 255, 0), 1: (0, 165, 255)} 

# --- FONCTIONS UTILITAIRES ---

def check_color_strict(patch):
    """Filtre couleur rapide"""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lower_yellow = np.array([20, 140, 100]); upper_yellow = np.array([35, 255, 255])
    lower_orange = np.array([5, 140, 100]); upper_orange = np.array([20, 255, 255])
    lower_white = np.array([0, 0, 220]); upper_white = np.array([180, 50, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow) + \
           cv2.inRange(hsv, lower_orange, upper_orange) + \
           cv2.inRange(hsv, lower_white, upper_white)
    ratio = cv2.countNonZero(mask) / (patch.shape[0] * patch.shape[1])
    return ratio > 0.12

def non_max_suppression(boxes, overlapThresh):
    if len(boxes) == 0: return []
    boxes = np.array(boxes)
    pick = []
    x1, y1, x2, y2, score = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3], boxes[:,4]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(score)
    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / area[idxs[:last]]
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))
    return boxes[pick]

def detect_on_frame(img, clf):
    """Exécute la détection sur une seule image"""
    detections = []
    img_scaled = img.copy()
    scale = 0
    
    # On limite à 3 échelles max pour la vidéo (Vitesse)
    while img_scaled.shape[0] >= PATCH_SIZE[1] and img_scaled.shape[1] >= PATCH_SIZE[0]:
        for y in range(0, img_scaled.shape[0] - PATCH_SIZE[1], STEP_SIZE):
            for x in range(0, img_scaled.shape[1] - PATCH_SIZE[0], STEP_SIZE):
                
                patch = img_scaled[y:y+PATCH_SIZE[1], x:x+PATCH_SIZE[0]]
                
                if not check_color_strict(patch): continue 
                
                features = extract_combined_features(patch).reshape(1, -1)
                probs = clf.predict_proba(features)[0]
                best_class = np.argmax(probs)
                confidence = probs[best_class]
                
                if best_class == 2: continue
                
                if confidence > CONFIDENCE_THRESHOLD:
                    curr_scale = SCALE_FACTOR ** scale
                    real_x = int(x * curr_scale)
                    real_y = int(y * curr_scale)
                    real_w = int(PATCH_SIZE[0] * curr_scale)
                    real_h = int(PATCH_SIZE[1] * curr_scale)
                    detections.append([real_x, real_y, real_x + real_w, real_y + real_h, confidence, best_class])

        img_scaled = cv2.resize(img_scaled, (int(img_scaled.shape[1] / SCALE_FACTOR), int(img_scaled.shape[0] / SCALE_FACTOR)))
        scale += 1
        if scale > 3: break # Limite échelle pour vitesse
        
    # Nettoyage
    final_detections = []
    if len(detections) > 0:
        det_array = np.array(detections)
        for cls_id in [0, 1]: 
            mask = det_array[:, 5] == cls_id
            cls_dets = det_array[mask]
            if len(cls_dets) > 0:
                kept_boxes = non_max_suppression(cls_dets[:, :5], 0.15)
                for box in kept_boxes:
                    final_detections.append(np.append(box, cls_id))
                    
    return final_detections

def main():
    print("Chargement du modèle...")
    if not os.path.exists(MODEL_PATH):
        print("Modèle introuvable.")
        return
    clf = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Erreur: Impossible d'ouvrir la vidéo {VIDEO_PATH}")
        return

    # Configuration de l'enregistrement vidéo
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    
    # On calcule la nouvelle taille après redimensionnement
    ratio = RESIZE_WIDTH / frame_width
    new_height = int(frame_height * ratio)
    
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc('M','J','P','G'), 10, (RESIZE_WIDTH, new_height))

    frame_count = 0
    last_detections = [] # Pour stocker les rectangles entre les frames
    
    print(f"Début du traitement vidéo. Sortie: {OUTPUT_PATH}")
    print("Appuyez sur 'q' pour arrêter.")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Redimensionnement (Obligatoire pour vitesse)
        frame = cv2.resize(frame, (RESIZE_WIDTH, new_height))
        display_frame = frame.copy()
        
        frame_count += 1
        
        # LOGIQUE DE DÉTECTION (Seulement toutes les N images)
        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            print(f"Traitement frame {frame_count}...")
            last_detections = detect_on_frame(frame, clf)
        
        # DESSIN (On dessine toujours les dernières détections connues)
        for det in last_detections:
            x1, y1, x2, y2, score, cls_id = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cls_id = int(cls_id)
            label = f"{CLASSES[cls_id]}"
            color = COLORS.get(cls_id, (255, 255, 255))
            
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Affichage et Enregistrement
        out.write(display_frame)
        cv2.imshow('Detection Video (HOG+LBP)', display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Traitement terminé.")

if __name__ == "__main__":
    main()