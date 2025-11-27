import os
import glob
import cv2
import numpy as np
import joblib
import time
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# On importe notre nouvelle fonction de features
from features_utils import extract_combined_features

# --- CONFIGURATION ---
DATASET_DIR = "dataset_patches" # Ton dossier contenant helmet/vest/background
MODEL_FILENAME = "modele_fusion.pkl"

# Mapping des classes
CLASSES = {"helmet": 0, "vest": 1, "background": 2}

def main():
    print("--- DÉBUT DE L'ENTRAÎNEMENT (HOG + LBP) ---")
    X = []
    y = []
    
    start_global = time.time()

    # 1. Chargement des données
    for class_name, label_id in CLASSES.items():
        folder_path = os.path.join(DATASET_DIR, class_name)
        image_paths = glob.glob(os.path.join(folder_path, "*.jpg"))
        
        print(f"Traitement de la classe '{class_name}' ({len(image_paths)} images)...")
        
        for img_path in image_paths:
            img = cv2.imread(img_path)
            if img is None: continue
            
            try:
                # Extraction fusionnée
                features = extract_combined_features(img)
                X.append(features)
                y.append(label_id)
            except Exception as e:
                print(f"Erreur sur {img_path}: {e}")

    X = np.array(X)
    y = np.array(y)
    
    print(f"\nDonnées chargées. Taille du vecteur caractéristiques : {X.shape[1]}")
    # Tu devrais voir une taille plus grande qu'avant (ex: 3780 + 26 = 3806)

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Entraînement SVM
    print("Entraînement du SVM en cours (Patientez)...")
    clf = SVC(kernel='linear', probability=True)
    clf.fit(X_train, y_train)

    # 4. Évaluation
    print("\n--- RÉSULTATS ---")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Précision (Accuracy) : {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=CLASSES.keys()))

    # 5. Sauvegarde
    joblib.dump(clf, MODEL_FILENAME)
    print(f"Modèle sauvegardé sous : {MODEL_FILENAME}")
    print(f"Temps total : {time.time() - start_global:.1f} secondes")

if __name__ == "__main__":
    main()