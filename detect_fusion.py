import cv2
import joblib
import numpy as np
import os
import sys

# Vérification de sécurité pour l'import
try:
    from features_utils import extract_combined_features
except ImportError:
    print("ERREUR CRITIQUE : Le fichier 'features_utils.py' est introuvable.")
    print("Veuillez vérifier qu'il est dans le même dossier que ce script.")
    sys.exit(1)

# --- CONFIGURATION ---
MODEL_PATH = "modele_fusion.pkl" # Le modèle que tu viens d'entraîner
TEST_IMAGE_PATH = "Unified_EPI_output/images/test" 
IMAGE_NAME = None # Mets un nom de fichier précis si tu veux (ex: "image_01.jpg"), sinon None

# Paramètres de détection
# IMPORTANT : Doit être identique à FIXED_SIZE dans features_utils.py
PATCH_SIZE = (64, 128) 

SCALE_FACTOR = 1.25    # Échelle (plus grand = plus rapide)
STEP_SIZE = 16         # Pas de la fenêtre

# Seuil de confiance SVM
# On met 0.90 car le LBP aide à être plus sûr, mais on garde une marge de sécurité
CONFIDENCE_THRESHOLD = 0.90 

CLASSES = {0: "Casque", 1: "Gilet", 2: "Fond"}
COLORS = {0: (0, 255, 0), 1: (0, 165, 255)} 

# --- FONCTION FILTRE COULEUR (STRICTE) ---
def check_color_strict(patch):
    """
    Vérifie si le patch contient du Jaune/Orange/Blanc AVANT d'envoyer au SVM.
    Cela économise énormément de temps de calcul et supprime les murs gris.
    """
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    
    # Jaune Fluo (Casques/Gilets)
    lower_yellow = np.array([20, 140, 100])
    upper_yellow = np.array([35, 255, 255])
    
    # Orange Vif (Gilets)
    lower_orange = np.array([5, 140, 100])
    upper_orange = np.array([20, 255, 255])
    
    # Blanc Brillant (Casques)
    lower_white = np.array([0, 0, 220])
    upper_white = np.array([180, 50, 255])
    
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow) + \
           cv2.inRange(hsv, lower_orange, upper_orange) + \
           cv2.inRange(hsv, lower_white, upper_white)
           
    # On demande 12% de pixels colorés minimum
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

def main():
    print(f"Chargement du modèle {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        print("Erreur : Modèle introuvable.")
        return
    clf = joblib.load(MODEL_PATH)
    
    # Chargement image
    if IMAGE_NAME:
        img_path = os.path.join(TEST_IMAGE_PATH, IMAGE_NAME)
    else:
        files = os.listdir(TEST_IMAGE_PATH)
        img_files = [f for f in files if f.endswith(('.jpg', '.png'))]
        if not img_files:
            print("Erreur : Aucune image dans le dossier test.")
            return
        img_path = os.path.join(TEST_IMAGE_PATH, img_files[0])
    
    original_img = cv2.imread(img_path)
    if original_img is None:
        print("Erreur : Impossible de lire l'image.")
        return

    # Redimensionner pour l'affichage et la vitesse (max 800px)
    h, w = original_img.shape[:2]
    if w > 800:
        original_img = cv2.resize(original_img, (800, int(h * 800 / w)))
    
    print(f"Analyse de l'image : {img_path}")
    detections = [] 

    img_scaled = original_img.copy()
    scale = 0
    
    # --- Boucle Multi-Echelles ---
    while img_scaled.shape[0] >= PATCH_SIZE[1] and img_scaled.shape[1] >= PATCH_SIZE[0]:
        
        # Fenêtre Glissante
        for y in range(0, img_scaled.shape[0] - PATCH_SIZE[1], STEP_SIZE):
            for x in range(0, img_scaled.shape[1] - PATCH_SIZE[0], STEP_SIZE):
                
                # Extraction du patch
                patch = img_scaled[y:y+PATCH_SIZE[1], x:x+PATCH_SIZE[0]]
                
                # 1. FILTRE COULEUR (Rapide)
                if not check_color_strict(patch):
                    continue 
                
                # 2. EXTRACTION FUSIONNÉE (HOG + LBP) via features_utils
                # .reshape(1, -1) est nécessaire car sklearn attend une liste de vecteurs
                features = extract_combined_features(patch).reshape(1, -1)
                
                # 3. CLASSIFICATION SVM
                probs = clf.predict_proba(features)[0]
                best_class = np.argmax(probs)
                confidence = probs[best_class]
                
                # 4. FILTRAGE
                if best_class == 2: continue # On ignore le fond
                
                if confidence > CONFIDENCE_THRESHOLD:
                    # Remise à l'échelle des coordonnées
                    curr_scale = SCALE_FACTOR ** scale
                    real_x = int(x * curr_scale)
                    real_y = int(y * curr_scale)
                    real_w = int(PATCH_SIZE[0] * curr_scale)
                    real_h = int(PATCH_SIZE[1] * curr_scale)
                    detections.append([real_x, real_y, real_x + real_w, real_y + real_h, confidence, best_class])

        # Réduction de l'image pour l'échelle suivante
        img_scaled = cv2.resize(img_scaled, (int(img_scaled.shape[1] / SCALE_FACTOR), int(img_scaled.shape[0] / SCALE_FACTOR)))
        scale += 1
        print(f"Échelle {scale} terminée...")
        if scale > 5: break 

    # --- NETTOYAGE (NMS) ---
    print(f"{len(detections)} candidats avant nettoyage.")
    final_detections = []
    if len(detections) > 0:
        det_array = np.array(detections)
        for cls_id in [0, 1]: 
            mask = det_array[:, 5] == cls_id
            cls_dets = det_array[mask]
            if len(cls_dets) > 0:
                # 0.15 = Si deux boîtes se chevauchent à 15%, on supprime la moins bonne
                kept_boxes = non_max_suppression(cls_dets[:, :5], 0.15)
                for box in kept_boxes:
                    final_detections.append(np.append(box, cls_id))

    # --- AFFICHAGE ---
    result_img = original_img.copy()
    for det in final_detections:
        x1, y1, x2, y2, score, cls_id = det
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cls_id = int(cls_id)
        label = f"{CLASSES[cls_id]}: {score:.2f}"
        color = COLORS.get(cls_id, (255, 255, 255))
        
        cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
        # Petit fond pour le texte pour qu'il soit lisible
        cv2.rectangle(result_img, (x1, y1-20), (x1+110, y1), color, -1)
        cv2.putText(result_img, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow("Detection Fusion (HOG + LBP)", result_img)
    print("Appuie sur une touche pour fermer.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # Sauvegarde automatique pour ton rapport
    cv2.imwrite("resultat_fusion_finale.jpg", result_img)

if __name__ == "__main__":
    main()