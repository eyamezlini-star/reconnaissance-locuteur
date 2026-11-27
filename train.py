"""Étape 4 + 5 : entraîner le modèle et mesurer la précision.

Utilisation :  python train.py [dossier_data] [fichier_modele]
"""
import os
import sys

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from features import empreinte_fichier


def lister_personnes(dossier=config.DATA_DIR):
    """Rend un dictionnaire {nom: [fichiers .wav]} à partir des sous-dossiers."""
    resultat = {}
    if not os.path.isdir(dossier):
        return resultat
    for nom in sorted(os.listdir(dossier)):
        sous_dossier = os.path.join(dossier, nom)
        if os.path.isdir(sous_dossier):
            fichiers = sorted(
                os.path.join(sous_dossier, f)
                for f in os.listdir(sous_dossier)
                if f.lower().endswith(".wav")
            )
            if fichiers:
                resultat[nom] = fichiers
    return resultat


def _nouveau_modele():
    """StandardScaler : met tous les nombres à la même échelle.
    SVC : le modèle qui apprend à séparer les voix.
    CalibratedClassifierCV : transforme la décision du SVC en pourcentages (probabilités)."""
    return make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(
            SVC(kernel="rbf", C=10, gamma="scale"),
            method="sigmoid",
            cv=3,
            ensemble=False,
        ),
    )


def entrainer(dossier=config.DATA_DIR, chemin_modele=config.MODEL_PATH):
    """Lit les enregistrements, entraîne le modèle, le sauvegarde.
    Rend un dictionnaire avec la précision et les détails."""
    personnes = lister_personnes(dossier)
    if len(personnes) < 2:
        raise ValueError(
            "Il faut au moins 2 personnes (2 sous-dossiers) dans le dossier '%s'." % dossier
        )

    # 1) Calculer l'empreinte vocale de chaque fichier
    X, y, ignores = [], [], []
    for nom, fichiers in personnes.items():
        for chemin in fichiers:
            try:
                X.append(empreinte_fichier(chemin))
                y.append(nom)
            except Exception as erreur:
                ignores.append("%s (%s)" % (os.path.basename(chemin), erreur))
    X, y = np.array(X), np.array(y)

    # 2) Vérifier qu'il y a assez de fichiers pour chaque personne
    noms, nombres = np.unique(y, return_counts=True)
    comptes = dict(zip(noms.tolist(), nombres.tolist()))
    if len(comptes) < 2:
        raise ValueError("Pas assez de fichiers valides : il faut au moins 2 personnes.")
    trop_peu = [n for n, c in comptes.items() if c < config.MIN_ENREGISTREMENTS]
    if trop_peu:
        raise ValueError(
            "Il faut au moins %d enregistrements par personne. Pas assez pour : %s"
            % (config.MIN_ENREGISTREMENTS, ", ".join(trop_peu))
        )

    # 3) Test : 75 % pour apprendre, 25 % pour vérifier avec des voix jamais vues
    classes = sorted(comptes)
    precision, matrice, n_test = None, None, 0
    try:
        X_app, X_test, y_app, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        modele_test = _nouveau_modele().fit(X_app, y_app)
        predictions = modele_test.predict(X_test)
        precision = float(accuracy_score(y_test, predictions))
        matrice = confusion_matrix(y_test, predictions, labels=classes)
        n_test = len(y_test)
    except ValueError:
        pass  # pas assez de données pour séparer test/apprentissage

    # 4) Modèle final : on apprend avec TOUTES les données et on sauvegarde
    modele = _nouveau_modele().fit(X, y)
    joblib.dump(modele, chemin_modele)

    return {
        "comptes": comptes,
        "classes": classes,
        "precision": precision,
        "matrice": matrice,
        "n_test": n_test,
        "ignores": ignores,
    }


if __name__ == "__main__":
    dossier = sys.argv[1] if len(sys.argv) > 1 else config.DATA_DIR
    chemin = sys.argv[2] if len(sys.argv) > 2 else config.MODEL_PATH
    try:
        res = entrainer(dossier, chemin)
    except ValueError as e:
        print("Erreur :", e)
        sys.exit(1)
    print("Personnes et nombre d'enregistrements :", res["comptes"])
    if res["precision"] is not None:
        print("Précision sur %d fichiers de test : %.0f %%" % (res["n_test"], res["precision"] * 100))
        print("Matrice de confusion (lignes = vraie personne) :", res["classes"])
        print(res["matrice"])
    if res["ignores"]:
        print("Fichiers ignorés :", res["ignores"])
    print("Modèle sauvegardé dans :", chemin)
