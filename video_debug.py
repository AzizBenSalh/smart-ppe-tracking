import cv2
import joblib
import numpy as np
import os
from features_utils import extract_combined_features
from joblib import Parallel, delayed
import multiprocessing

# --- CONFIGURATION ---
MODEL_PATH = "modele_fusion.pkl"
VIDEO_PATH = r"C:\Users\azizb\OneDrive - SUPCOM\Bureau\projet_c_v\Recording 2025-11-23 004023.mp4"
OUTPUT_PATH = "resultat_gpu_optimized.avi"

# Parametres
RESIZE_WIDTH = 800
PROCESS_EVERY_N_FRAMES = 3
CONFIDENCE_THRESHOLD = 0.85
CLASS_THRESHOLDS = {0: 0.80, 1: 0.85}  # 0: casque, 1: gilet
MIN_MASK_COVERAGE = 0.10  # Part minimale du masque couleur pour traiter un patch
MAX_SCALES = 5  # Profondeur max de la pyramide (casques petits)

# Parametres Detection
PATCH_SIZE = (64, 128)
SCALE_FACTOR = 1.2
STEP_SIZE = 16
CLASSES = {0: "Casque", 1: "Gilet", 2: "Fond"}
COLORS = {0: (0, 255, 0), 1: (0, 165, 255)}
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Nombre de coeurs CPU pour la partie SVM
NUM_CORES = max(1, multiprocessing.cpu_count() - 1)


def get_color_mask_gpu(umat_img):
    """
    Version GPU (OpenCL) du filtre couleur.
    L'entree est un objet cv2.UMat (sur la carte graphique).
    """
    # Conversion couleur sur GPU
    hsv_umat = cv2.cvtColor(umat_img, cv2.COLOR_BGR2HSV)

    # Definition des seuils (numpy array standard)
    lower_yellow = np.array([15, 60, 80]); upper_yellow = np.array([40, 255, 255])   # gilet jaune vif
    lower_yellow_dull = np.array([20, 40, 60]); upper_yellow_dull = np.array([40, 200, 200])  # gilet terni/salien
    lower_orange = np.array([5, 80, 80]); upper_orange = np.array([20, 255, 255])    # gilet orange
    lower_white = np.array([0, 0, 200]); upper_white = np.array([180, 60, 255])      # casque clair
    lower_blue = np.array([90, 60, 60]); upper_blue = np.array([130, 255, 255])      # casque bleu

    # Le masque est calcule sur GPU
    mask1 = cv2.inRange(hsv_umat, lower_yellow, upper_yellow)
    mask1b = cv2.inRange(hsv_umat, lower_yellow_dull, upper_yellow_dull)
    mask2 = cv2.inRange(hsv_umat, lower_orange, upper_orange)
    mask3 = cv2.inRange(hsv_umat, lower_white, upper_white)
    mask4 = cv2.inRange(hsv_umat, lower_blue, upper_blue)

    # Addition et nettoyage sur GPU
    mask = cv2.add(mask1, mask2)
    mask = cv2.add(mask, mask3)
    mask = cv2.add(mask, mask1b)
    mask = cv2.add(mask, mask4)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL)

    # On renvoie le resultat en CPU (numpy) car on doit le decouper apres
    return mask.get()


# --- Fonction CPU (Impossible a mettre sur GPU sans tout changer) ---
def process_row(y, img_numpy, full_mask, clf, scale_pow):
    local_detections = []
    width = img_numpy.shape[1]

    for x in range(0, width - PATCH_SIZE[0], STEP_SIZE):

        # Verification rapide sur le masque (optimisation)
        mask_patch = full_mask[y:y+PATCH_SIZE[1], x:x+PATCH_SIZE[0]]
        if cv2.countNonZero(mask_patch) / (PATCH_SIZE[0]*PATCH_SIZE[1]) < MIN_MASK_COVERAGE:
            continue

        patch = img_numpy[y:y+PATCH_SIZE[1], x:x+PATCH_SIZE[0]]

        # SVM et HOG sont obligatoirement CPU avec sklearn/skimage
        features = extract_combined_features(patch).reshape(1, -1)
        probs = clf.predict_proba(features)[0]
        best_class = np.argmax(probs)
        confidence = probs[best_class]

        if best_class == 2:
            continue

        class_threshold = CLASS_THRESHOLDS.get(int(best_class), CONFIDENCE_THRESHOLD)
        if confidence > class_threshold:
            curr_scale = SCALE_FACTOR ** scale_pow
            rx = int(x * curr_scale)
            ry = int(y * curr_scale)
            rw = int(PATCH_SIZE[0] * curr_scale)
            rh = int(PATCH_SIZE[1] * curr_scale)
            local_detections.append([rx, ry, rx+rw, ry+rh, confidence, best_class])

    return local_detections


def non_max_suppression(boxes, overlapThresh):
    if len(boxes) == 0:
        return []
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


def detect_hybrid(img, clf):
    all_detections = []

    # 1. Transfert de l'image vers le GPU (UMat)
    umat_img = cv2.UMat(img)
    img_h, img_w = img.shape[:2]

    scale = 0
    current_h, current_w = img_h, img_w

    # Boucle multi-echelle
    while current_h >= PATCH_SIZE[1] and current_w >= PATCH_SIZE[0]:

        # --- OPERATIONS GPU ---
        # Calcul du masque couleur sur GPU
        # Note : On doit faire un resize de l'image GPU a chaque tour
        if scale > 0:
            # Resize sur GPU
            umat_resized = cv2.resize(umat_img, (current_w, current_h))
        else:
            umat_resized = umat_img

        # Filtre couleur GPU
        # .get() ramene le masque sur CPU pour le decoupage
        full_mask_cpu = get_color_mask_gpu(umat_resized)

        # On doit aussi ramener l'image resized sur CPU pour HOG
        img_scaled_cpu = umat_resized.get()

        # --- OPERATIONS CPU (Parallelisees) ---
        y_positions = range(0, current_h - PATCH_SIZE[1], STEP_SIZE)

        results = Parallel(n_jobs=NUM_CORES, backend="threading")(
            delayed(process_row)(y, img_scaled_cpu, full_mask_cpu, clf, scale) for y in y_positions
        )

        for res in results:
            all_detections.extend(res)

        # Preparation echelle suivante
        current_w = int(current_w / SCALE_FACTOR)
        current_h = int(current_h / SCALE_FACTOR)
        scale += 1
        if scale >= MAX_SCALES:
            break

    # Nettoyage NMS
    final_detections = []
    if len(all_detections) > 0:
        det_array = np.array(all_detections)
        for cls_id in [0, 1]:
            mask = det_array[:, 5] == cls_id
            cls_dets = det_array[mask]
            if len(cls_dets) > 0:
                kept_boxes = non_max_suppression(cls_dets[:, :5], 0.15)
                for box in kept_boxes:
                    final_detections.append(np.append(box, cls_id))
    return final_detections


def main():
    # Active l'optimisation OpenCL (GPU) dans OpenCV
    cv2.ocl.setUseOpenCL(True)
    print(f"OpenCV OpenCL active: {cv2.ocl.useOpenCL()}")
    print(f"Utilisation de {NUM_CORES} coeurs CPU pour le SVM.")

    if not os.path.exists(MODEL_PATH):
        print("Erreur : Modele introuvable.")
        return
    clf = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Erreur video {VIDEO_PATH}")
        return

    fw = int(cap.get(3))
    fh = int(cap.get(4))
    ratio = RESIZE_WIDTH / fw
    new_h = int(fh * ratio)
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc('M','J','P','G'), 10, (RESIZE_WIDTH, new_h))

    frame_count = 0
    last_detections = []

    print("Traitement Hybride (GPU pour image / CPU pour SVM)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (RESIZE_WIDTH, new_h))
        display_frame = frame.copy()

        # Debug mask (calcule sur GPU)
        u_frame = cv2.UMat(frame)
        debug_mask = get_color_mask_gpu(u_frame)
        cv2.imshow('DEBUG MASK (GPU)', debug_mask)

        frame_count += 1

        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            last_detections = detect_hybrid(frame, clf)

        for det in last_detections:
            x1, y1, x2, y2, score, cls_id = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cls_id = int(cls_id)
            label = f"{CLASSES[cls_id]}"
            color = COLORS.get(cls_id, (255, 255, 255))
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        out.write(display_frame)
        cv2.imshow('Resultat Detection', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
