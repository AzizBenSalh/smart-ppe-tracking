import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

# --- PARAMÈTRES GLOBAUX ---
FIXED_SIZE = (64, 128) 

# Paramètres HOG (Forme)
HOG_PARAMS = {
    'orientations': 9,
    'pixels_per_cell': (8, 8),
    'cells_per_block': (2, 2),
    'visualize': False,
    'channel_axis': None 
}

# Paramètres LBP (Texture)
LBP_P = 24 
LBP_R = 3

def extract_combined_features(image_bgr):
    """
    Entrée : Image (patch) en couleur BGR.
    Sortie : Un vecteur unique contenant [HOG + LBP] de taille FIXE.
    """
    # 1. Prétraitement
    img_resized = cv2.resize(image_bgr, FIXED_SIZE)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # 2. Extraction HOG
    hog_features = hog(gray, **HOG_PARAMS)

    # 3. Extraction LBP
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    
    # CORRECTION CRITIQUE ICI :
    # On ne calcule plus n_bins basé sur l'image (lbp.max), 
    # mais on le fixe mathématiquement à P + 2.
    # Cela garantit que le vecteur a TOUJOURS la même taille.
    fixed_n_bins = LBP_P + 2
    
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=fixed_n_bins, range=(0, fixed_n_bins), density=True)

    # 4. FUSION
    combined_features = np.hstack([hog_features, lbp_hist])
    
    return combined_features