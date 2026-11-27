"""Réglages du projet (les paramètres).
On change les valeurs ici seulement, les autres fichiers les utilisent."""

# --- Audio ---
SAMPLE_RATE = 16000     # fréquence d'échantillonnage : 16000 points par seconde
FRAME_MS = 25           # durée d'une trame (petit morceau de voix) en millisecondes
HOP_MS = 10             # décalage entre deux trames en millisecondes
PREEMPH = 0.97          # pré-emphase : on renforce les aigus

# --- MFCC ---
N_FFT = 512             # taille de la FFT (transformation vers les fréquences)
N_MELS = 26             # nombre de filtres Mel
N_MFCC = 20             # nombre de coefficients MFCC gardés

# --- Fichiers ---
DATA_DIR = "data"               # dossier des enregistrements (un sous-dossier par personne)
MODEL_PATH = "modele.joblib"    # fichier du modèle entraîné

# --- Règles ---
MIN_ENREGISTREMENTS = 6   # minimum de fichiers par personne pour entraîner
DUREE_MIN_S = 2.0         # durée minimum d'un enregistrement (secondes)
SEUIL_CONFIANCE = 0.50    # si la confiance est plus petite -> "Inconnu"
