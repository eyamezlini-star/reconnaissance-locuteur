"""Transforme LibriSpeech (voix de vraies personnes) en dossier data/<speaker>/*.wav

Utilisation :
    py -3.14 prepare_librispeech.py CHEMIN_VERS_dev-clean [nb_personnes] [nb_fichiers_par_personne]

Exemple :
    py -3.14 prepare_librispeech.py LibriSpeech\\dev-clean 10 20

Il faut : py -3.14 -m pip install soundfile   (pour lire les fichiers .flac)
"""
import os
import sys

import numpy as np
from scipy.io import wavfile

import config

DUREE_MIN = 3.0    # on ignore les enregistrements plus courts (secondes)
DUREE_MAX = 10.0   # on coupe les enregistrements plus longs


def lire(chemin):
    """Lit un .flac ou .wav -> (signal float, sample_rate)."""
    if chemin.lower().endswith(".wav"):
        sr, x = wavfile.read(chemin)
        x = x.astype(np.float32) / 32768.0
    else:
        import soundfile as sf   # lit le format FLAC
        x, sr = sf.read(chemin, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def fichiers_audio(dossier):
    """Rend tous les .flac/.wav d'un dossier (sous-dossiers inclus), triés."""
    res = []
    for racine, _, noms in os.walk(dossier):
        for n in noms:
            if n.lower().endswith((".flac", ".wav")):
                res.append(os.path.join(racine, n))
    return sorted(res)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    source = sys.argv[1]
    nb_personnes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    nb_fichiers = int(sys.argv[3]) if len(sys.argv) > 3 else 20

    if not os.path.isdir(source):
        print("Dossier introuvable :", source)
        sys.exit(1)

    # Dans LibriSpeech : <source>/<id_personne>/<chapitre>/<fichier>.flac
    personnes = sorted(d for d in os.listdir(source) if os.path.isdir(os.path.join(source, d)))
    if not personnes:
        print("Aucun sous-dossier de personne trouvé dans :", source)
        sys.exit(1)

    crees = 0
    for pid in personnes:
        if crees >= nb_personnes:
            break
        n = 0
        sortie = os.path.join(config.DATA_DIR, "spk_" + pid)
        for chemin in fichiers_audio(os.path.join(source, pid)):
            if n >= nb_fichiers:
                break
            try:
                x, sr = lire(chemin)
            except Exception as e:
                print("Ignoré (illisible) :", os.path.basename(chemin), e)
                continue
            if sr != config.SAMPLE_RATE or len(x) / sr < DUREE_MIN:
                continue
            x = x[: int(DUREE_MAX * sr)]
            os.makedirs(sortie, exist_ok=True)
            wavfile.write(
                os.path.join(sortie, "spk_%s_%02d.wav" % (pid, n + 1)),
                sr,
                (np.clip(x, -1, 1) * 32767).astype(np.int16),
            )
            n += 1
        if n >= config.MIN_ENREGISTREMENTS:
            print("spk_%s : %d fichiers" % (pid, n))
            crees += 1
        elif n > 0:
            print("spk_%s : seulement %d fichiers, ignoré" % (pid, n))

    print("\nTerminé : %d personnes dans le dossier '%s'." % (crees, config.DATA_DIR))
    print("Maintenant : py -3.14 train.py   (ou onglet Entraîner dans l'application)")


if __name__ == "__main__":
    main()
