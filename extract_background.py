import cv2
import os
import glob
import random
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_IMAGES_DIR = "Unified_EPI_output/images/train"
INPUT_LABELS_DIR = "Unified_EPI_output/labels/train"
OUTPUT_DIR = "dataset_patches/background" # Nouveau dossier
PATCH_SIZE = (64, 128)
NUM_PATCHES_PER_IMAGE = 2 # On prend 2 bouts de fond par image (environ 6000 total)

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def get_boxes(label_path, w_img, h_img):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            # Conversion YOLO vers Pixels
            x_c, y_c, w, h = map(float, parts[1:5])
            x1 = int((x_c - w/2) * w_img)
            y1 = int((y_c - h/2) * h_img)
            x2 = int((x_c + w/2) * w_img)
            y2 = int((y_c + h/2) * h_img)
            boxes.append([x1, y1, x2, y2])
    return boxes

def check_overlap(new_box, existing_boxes):
    # Vérifie si le nouveau patch touche un objet (casque/gilet)
    nx1, ny1, nx2, ny2 = new_box
    for (ex1, ey1, ex2, ey2) in existing_boxes:
        # Si les rectangles ne se touchent pas, continue
        if nx2 < ex1 or nx1 > ex2 or ny2 < ey1 or ny1 > ey2:
            continue
        else:
            return True # Il y a chevauchement
    return False

def main():
    create_dir(OUTPUT_DIR)
    image_paths = glob.glob(os.path.join(INPUT_IMAGES_DIR, "*.jpg")) + \
                  glob.glob(os.path.join(INPUT_IMAGES_DIR, "*.png"))
    
    print("Extraction des patchs de BACKGROUND (Fond)...")
    count = 0
    
    for img_path in tqdm(image_paths):
        img = cv2.imread(img_path)
        if img is None: continue
        h_img, w_img, _ = img.shape
        
        # Récupérer les zones interdites (où il y a des EPI)
        basename = os.path.basename(img_path)
        label_name = os.path.splitext(basename)[0] + ".txt"
        gt_boxes = get_boxes(os.path.join(INPUT_LABELS_DIR, label_name), w_img, h_img)
        
        attempts = 0
        patches_saved = 0
        
        while patches_saved < NUM_PATCHES_PER_IMAGE and attempts < 20:
            attempts += 1
            # Choisir un point au hasard
            x = random.randint(0, w_img - PATCH_SIZE[0])
            y = random.randint(0, h_img - PATCH_SIZE[1])
            
            # Définir le patch candidat
            patch_box = [x, y, x + PATCH_SIZE[0], y + PATCH_SIZE[1]]
            
            # Si ça ne touche aucun casque ni gilet
            if not check_overlap(patch_box, gt_boxes):
                patch = img[y:y+PATCH_SIZE[1], x:x+PATCH_SIZE[0]]
                save_name = f"bg_{count}.jpg"
                cv2.imwrite(os.path.join(OUTPUT_DIR, save_name), patch)
                count += 1
                patches_saved += 1
                
    print(f"Terminé ! {count} images de fond ajoutées.")

if __name__ == "__main__":
    main()