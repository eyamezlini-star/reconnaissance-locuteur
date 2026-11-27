"""Étape 6 (partie 1) : reconnaître qui parle dans un fichier audio.

Utilisation :  python predict.py fichier.wav [fichier_modele]
"""
import os
import sys

import joblib
import numpy as np

import config
from features import empreinte_fichier


def charger_modele(chemin=config.MODEL_PATH):
    if not os.path.exists(chemin):
        raise FileNotFoundError("Modèle introuvable. Lance d'abord : python train.py")
    return joblib.load(chemin)


def predire(modele, source):
    """source = chemin d'un fichier WAV ou bytes.
    Rend (nom, confiance, probabilités de chaque personne)."""
    x = empreinte_fichier(source).reshape(1, -1)
    probas = modele.predict_proba(x)[0]
    classes = modele.classes_
    i = int(np.argmax(probas))
    nom, confiance = str(classes[i]), float(probas[i])
    if confiance < config.SEUIL_CONFIANCE:
        nom = "Inconnu"   # le modèle n'est pas assez sûr
    return nom, confiance, {str(c): float(p) for c, p in zip(classes, probas)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Utilisation : python predict.py fichier.wav [fichier_modele]")
        sys.exit(1)
    chemin_modele = sys.argv[2] if len(sys.argv) > 2 else config.MODEL_PATH
    modele = charger_modele(chemin_modele)
    nom, confiance, probas = predire(modele, sys.argv[1])
    print("Résultat : %s (confiance %.0f %%)" % (nom, confiance * 100))
    for personne, p in sorted(probas.items(), key=lambda t: -t[1]):
        print("  %-20s %5.1f %%" % (personne, p * 100))
