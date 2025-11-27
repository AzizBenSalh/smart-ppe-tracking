import cv2
import os
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
# Chemins basés sur ta structure
INPUT_IMAGES_DIR = "Unified_EPI_output/images/train" # On entraîne généralement sur le train set
INPUT_LABELS_DIR = "Unified_EPI_output/labels/train"
OUTPUT_DIR = "dataset_patches"

# Taille fixe pour HOG (HOG a besoin que toutes les images aient la même taille)
# 64x128 est un standard classique pour la détection de personnes/objets en HOG
PATCH_SIZE = (64, 128) # (Largeur, Hauteur)

# Mapping de tes classes (basé sur ton Slide 7)
CLASSES = {
    0: "helmet",
    1: "vest"
}

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def yolo_to_pixel(x_center, y_center, w, h, img_w, img_h):
    """Convertit les coordonnées normalisées YOLO en pixels absolus"""
    x_center *= img_w
    y_center *= img_h
    w *= img_w
    h *= img_h
    
    x1 = int(x_center - (w / 2))
    y1 = int(y_center - (h / 2))
    x2 = int(x_center + (w / 2))
    y2 = int(y_center + (h / 2))
    
    # S'assurer qu'on ne sort pas de l'image
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)
    
    return x1, y1, x2, y2

def main():
    # Création des dossiers de sortie
    for class_name in CLASSES.values():
        create_dir(os.path.join(OUTPUT_DIR, class_name))
    
    # Récupérer toutes les images
    image_paths = glob.glob(os.path.join(INPUT_IMAGES_DIR, "*.jpg")) + \
                  glob.glob(os.path.join(INPUT_IMAGES_DIR, "*.png"))
    
    print(f"Début de l'extraction des patchs depuis {len(image_paths)} images...")
    
    count_extracts = {name: 0 for name in CLASSES.values()}

    for img_path in tqdm(image_paths):
        # Charger l'image
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        h_img, w_img, _ = img.shape
        
        # Trouver le fichier label correspondant
        basename = os.path.basename(img_path)
        label_name = os.path.splitext(basename)[0] + ".txt"
        label_path = os.path.join(INPUT_LABELS_DIR, label_name)
        
        if not os.path.exists(label_path):
            continue
            
        # Lire les labels
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        for i, line in enumerate(lines):
            parts = line.strip().split()
            class_id = int(parts[0])
            
            # On ne traite que les classes qui nous intéressent (0 et 1)
            if class_id not in CLASSES:
                continue
                
            class_name = CLASSES[class_id]
            
            # Coordonnées YOLO
            x_c, y_c, w, h = map(float, parts[1:5])
            
            # Conversion en pixels pour découper
            x1, y1, x2, y2 = yolo_to_pixel(x_c, y_c, w, h, w_img, h_img)
            
            # Vérifier que le patch est valide (pas vide)
            if x2 - x1 < 5 or y2 - y1 < 5:
                continue
                
            # DÉCOUPAGE (CROP)
            patch = img[y1:y2, x1:x2]
            
            try:
                # REDIMENSIONNEMENT OBLIGATOIRE POUR HOG
                patch_resized = cv2.resize(patch, PATCH_SIZE)
                
                # Sauvegarde
                save_name = f"{os.path.splitext(basename)[0]}_{i}.jpg"
                save_path = os.path.join(OUTPUT_DIR, class_name, save_name)
                cv2.imwrite(save_path, patch_resized)
                
                count_extracts[class_name] += 1
            except Exception as e:
                pass

    print("\nExtraction terminée !")
    print(f"Patchs générés dans le dossier '{OUTPUT_DIR}' :")
    for name, count in count_extracts.items():
        print(f"- {name}: {count} images")

if __name__ == "__main__":
    main()