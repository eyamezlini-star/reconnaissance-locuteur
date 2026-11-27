"""Étape 2 + 3 : lire l'audio, le nettoyer, et calculer l'empreinte vocale (MFCC).

On n'utilise PAS librosa : tout est fait avec numpy et scipy.
"""
import io
from math import gcd

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly

import config


# ---------------------------------------------------------------
# 1) Lire un fichier audio
# ---------------------------------------------------------------
def lire_audio(source):
    """Lit un fichier WAV (chemin ou bytes).
    Résultat : un tableau numpy mono, 16000 Hz, valeurs entre -1 et 1."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    sr, data = wavfile.read(source)

    # Convertir en nombres décimaux entre -1 et 1
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float32) - 128.0) / 128.0
    else:
        x = data.astype(np.float32)

    # Stéréo -> mono (moyenne des deux canaux)
    if x.ndim > 1:
        x = x.mean(axis=1)

    # Changer la fréquence d'échantillonnage si besoin (ex: 44100 -> 16000)
    if int(sr) != config.SAMPLE_RATE:
        g = gcd(int(sr), config.SAMPLE_RATE)
        x = resample_poly(x, config.SAMPLE_RATE // g, int(sr) // g).astype(np.float32)

    # Normaliser le volume (le plus fort devient 1)
    pic = np.max(np.abs(x)) if len(x) else 0
    if pic > 0:
        x = x / pic
    return x


# ---------------------------------------------------------------
# 2) Outils pour les MFCC
# ---------------------------------------------------------------
def _hz_vers_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_vers_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _banque_filtres_mel(sr, n_fft, n_mels):
    """Crée n_mels filtres triangulaires, espacés selon l'échelle Mel
    (l'échelle de l'oreille humaine : on distingue mieux les graves)."""
    mels = np.linspace(_hz_vers_mel(0.0), _hz_vers_mel(sr / 2.0), n_mels + 2)
    hz = _mel_vers_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    banque = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        gauche, centre, droite = bins[i - 1], bins[i], bins[i + 1]
        for k in range(gauche, centre):
            banque[i - 1, k] = (k - gauche) / max(centre - gauche, 1)
        for k in range(centre, droite):
            banque[i - 1, k] = (droite - k) / max(droite - centre, 1)
    return banque


BANQUE_MEL = _banque_filtres_mel(config.SAMPLE_RATE, config.N_FFT, config.N_MELS)


def _decouper_en_trames(signal, longueur, pas):
    """Coupe le signal en petits morceaux qui se chevauchent."""
    if len(signal) < longueur:
        signal = np.pad(signal, (0, longueur - len(signal)))
    n = 1 + (len(signal) - longueur) // pas
    index = np.arange(longueur)[None, :] + pas * np.arange(n)[:, None]
    return signal[index]


def _garder_voix(trames, marge_db=35.0):
    """Enlève les trames de silence : on garde celles qui ne sont pas
    plus faibles que (le plus fort - 35 dB)."""
    energie_db = 10.0 * np.log10(np.sum(trames ** 2, axis=1) + 1e-10)
    masque = energie_db > (energie_db.max() - marge_db)
    if masque.sum() < 10:      # trop peu de trames : on garde tout
        return trames
    return trames[masque]


# ---------------------------------------------------------------
# 3) MFCC et empreinte vocale
# ---------------------------------------------------------------
def mfcc(signal):
    """Calcule les MFCC : un tableau (nombre de trames x N_MFCC)."""
    # a) Pré-emphase : on renforce les aigus
    signal = np.append(signal[0], signal[1:] - config.PREEMPH * signal[:-1])

    # b) Découpage en trames de 25 ms, tous les 10 ms
    longueur = int(config.SAMPLE_RATE * config.FRAME_MS / 1000)
    pas = int(config.SAMPLE_RATE * config.HOP_MS / 1000)
    trames = _decouper_en_trames(signal, longueur, pas)

    # c) On enlève les silences
    trames = _garder_voix(trames)

    # d) Fenêtre de Hamming (adoucit les bords de chaque trame)
    trames = trames * np.hamming(longueur)

    # e) FFT : on passe du temps aux fréquences, puis on prend la puissance
    spectre = np.abs(np.fft.rfft(trames, n=config.N_FFT, axis=1)) ** 2 / config.N_FFT

    # f) Filtres Mel puis logarithme
    mel = np.log(spectre @ BANQUE_MEL.T + 1e-10)

    # g) DCT : on garde les coefficients 1..N_MFCC (on enlève le 0 : il dépend du volume)
    return dct(mel, type=2, axis=1, norm="ortho")[:, 1:config.N_MFCC + 1]


def empreinte_vocale(signal):
    """Résume tout l'audio en UN vecteur de 2 x N_MFCC nombres :
    la moyenne et l'écart-type de chaque coefficient MFCC."""
    if len(signal) < config.SAMPLE_RATE * 0.5:
        raise ValueError("Audio trop court (moins de 0,5 seconde).")
    c = mfcc(signal)
    return np.concatenate([c.mean(axis=0), c.std(axis=0)])


def empreinte_fichier(source):
    """Raccourci : fichier (ou bytes) -> empreinte vocale."""
    return empreinte_vocale(lire_audio(source))
