"""Crée de FAUSSES voix (voix de robot) pour tester le projet sans enregistrer.
Ce ne sont pas de vraies voix : c'est seulement pour vérifier que le code marche.

Utilisation :  python make_demo_data.py [dossier_sortie]
"""
import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

SR = 16000

# f0 = hauteur de la voix (Hz). formants = (fréquence, largeur) : la "couleur" de la voix.
VOIX = {
    "voix_grave":   {"f0": 110, "formants": [(700, 110), (1220, 120), (2600, 160)]},
    "voix_moyenne": {"f0": 170, "formants": [(500, 90), (1700, 110), (2500, 140)]},
    "voix_aigue":   {"f0": 250, "formants": [(350, 80), (2200, 100), (3000, 150)]},
}


def synthese(f0, formants, duree, rng):
    """Fabrique une voix : des impulsions (cordes vocales) passées dans des résonateurs."""
    n = int(SR * duree)
    f0 = f0 * rng.uniform(0.93, 1.07)               # la hauteur change un peu à chaque fois

    source = np.zeros(n)
    t = 0.0
    while t < n:
        source[int(t)] = 1.0
        t += SR / (f0 * (1 + 0.02 * rng.standard_normal()))
    sortie = lfilter([1.0], [1.0, -0.97], source)

    for freq, largeur in formants:
        freq = freq * rng.uniform(0.97, 1.03)
        r = np.exp(-np.pi * largeur / SR)
        theta = 2 * np.pi * freq / SR
        sortie = lfilter([1 - r], [1, -2 * r * np.cos(theta), r * r], sortie)

    sortie = sortie / np.max(np.abs(sortie))
    sortie = sortie + 0.01 * rng.standard_normal(n)             # petit bruit

    # un peu de silence au début et à la fin
    silence_debut = 0.01 * rng.standard_normal(int(SR * rng.uniform(0.3, 0.6)))
    silence_fin = 0.01 * rng.standard_normal(int(SR * rng.uniform(0.3, 0.6)))
    signal = np.concatenate([silence_debut, sortie, silence_fin])
    return signal * rng.uniform(0.3, 0.9)


def ecrire_wav(chemin, signal):
    wavfile.write(chemin, SR, (np.clip(signal, -1, 1) * 32767).astype(np.int16))


if __name__ == "__main__":
    dossier = sys.argv[1] if len(sys.argv) > 1 else "data_demo"
    rng = np.random.default_rng(0)
    for nom, params in VOIX.items():
        os.makedirs(os.path.join(dossier, nom), exist_ok=True)
        for i in range(10):
            signal = synthese(params["f0"], params["formants"], rng.uniform(3, 4), rng)
            ecrire_wav(os.path.join(dossier, nom, "%s_%02d.wav" % (nom, i + 1)), signal)
    print("30 fichiers créés dans :", dossier)
