import os
import glob
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib
import time

# --- CONFIGURATION ---
DATASET_DIR = "dataset_patches" # Le dossier créé à l'étape précédente
MODEL_FILENAME = "modele_svm_epi.pkl" # Le fichier où on sauvera le modèle

# Paramètres HOG (Doivent être identiques lors de la détection future)
HOG_PARAMS = {
    'orientations': 9,
    'pixels_per_cell': (8, 8),
    'cells_per_block': (2, 2),
    'visualize': False,
    'channel_axis': None # None car on convertit en niveau de gris manuellement
}

# Classes (Doivent correspondre à tes dossiers)
CLASSES = {"helmet": 0, "vest": 1}

def load_data_and_extract_features():
    X = [] # Les caractéristiques (Features)
    y = [] # Les étiquettes (Labels : 0 ou 1)

    print("Début de l'extraction des caractéristiques HOG...")
    start_time = time.time()

    for class_name, label_id in CLASSES.items():
        folder_path = os.path.join(DATASET_DIR, class_name)
        image_paths = glob.glob(os.path.join(folder_path, "*.jpg"))
        
        print(f"Traitement de la classe '{class_name}' ({len(image_paths)} images)...")
        
        for img_path in image_paths:
            img = cv2.imread(img_path)
            if img is None:
                continue

            # 1. Conversion en niveaux de gris (HOG travaille mieux en gris pour la forme)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 2. Redimensionnement de sécurité (normalement déjà fait, mais on s'assure)
            # La taille doit être fixe, ex: 64x128
            gray = cv2.resize(gray, (64, 128)) 

            # 3. Calcul du HOG
            # Cela transforme l'image en un vecteur (ex: une liste de 3780 nombres)
            features = hog(gray, **HOG_PARAMS)
            
            X.append(features)
            y.append(label_id)

    print(f"Extraction terminée en {time.time() - start_time:.2f} secondes.")
    return np.array(X), np.array(y)

def main():
    # 1. Préparation des données
    X, y = load_data_and_extract_features()
    
    if len(X) == 0:
        print("Erreur : Aucune donnée trouvée. Vérifiez le dossier 'dataset_patches'.")
        return

    print(f"\nDonnées prêtes. Taille du vecteur de caractéristiques : {X.shape[1]}")
    print(f"Nombre total d'échantillons : {len(X)}")

    # 2. Séparation Entraînement / Test (80% train, 20% test)
    print("Séparation des données (Train/Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Entraînement du SVM
    print("Entraînement du classifieur SVM (cela peut prendre du temps)...")
    # Kernel 'linear' est souvent meilleur et plus rapide pour HOG que 'rbf'
    clf = SVC(kernel='linear', probability=True) 
    
    t0 = time.time()
    clf.fit(X_train, y_train)
    print(f"Entraînement terminé en {time.time() - t0:.2f} secondes.")

    # 4. Évaluation
    print("\n--- Évaluation du Modèle ---")
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Précision (Accuracy) : {accuracy * 100:.2f}%")
    print("\nRapport détaillé :")
    print(classification_report(y_test, y_pred, target_names=CLASSES.keys()))

    # 5. Sauvegarde du modèle
    print(f"Sauvegarde du modèle dans '{MODEL_FILENAME}'...")
    joblib.dump(clf, MODEL_FILENAME)
    print("Succès ! Le modèle est prêt à être utilisé.")

if __name__ == "__main__":
    main()