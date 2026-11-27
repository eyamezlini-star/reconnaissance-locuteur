"""Petites fonctions pour l'interface (sans Streamlit, donc faciles à tester).

Elles fabriquent du HTML (barres, tableau coloré) et des images
(forme d'onde, carte des MFCC) avec numpy seulement.
"""
import html
import os

import numpy as np
import pandas as pd

import config
from features import mfcc

ROSE = (194, 71, 122)      # rose foncé
ROSE_PALE = (255, 240, 245)
PRUNE = (74, 32, 56)       # prune très foncé


class FichierLocal:
    """Un fichier du dossier data/ qui se comporte comme un fichier envoyé."""

    def __init__(self, chemin):
        self.chemin = chemin
        self.name = os.path.basename(chemin)

    def getvalue(self):
        with open(self.chemin, "rb") as f:
            return f.read()


def barres_html(elements):
    """elements = [(nom, probabilité 0..1), ...] déjà triés. Rend des barres roses avec médailles."""
    medailles = ["🥇", "🥈", "🥉"]
    lignes = []
    for i, (nom, p) in enumerate(elements):
        p = min(max(float(p), 0.0), 1.0)
        marque = medailles[i] if i < len(medailles) else "&nbsp;&nbsp;&nbsp;"
        lignes.append(
            '<div class="rk"><div class="rk-n">%s %s</div>'
            '<div class="rk-b"><div style="width:%.1f%%"></div></div>'
            '<div class="rk-p">%.0f %%</div></div>' % (marque, html.escape(str(nom)), p * 100, p * 100)
        )
    return "".join(lignes)


def barre_confiance(p):
    """Grande barre pour la carte de résultat."""
    p = min(max(float(p), 0.0), 1.0)
    return '<div class="rk-b" style="height:14px;margin-top:14px"><div style="width:%.1f%%"></div></div>' % (p * 100)


def matrice_html(matrice, classes):
    """Matrice de confusion colorée : rose sur la diagonale, orange pour les erreurs."""
    m = np.asarray(matrice)
    vmax = max(int(m.max()), 1)
    noms = [html.escape(str(c)) for c in classes]
    out = ['<div style="overflow-x:auto"><table class="mat"><tr><th></th>']
    out += ["<th>%s</th>" % n for n in noms]
    out.append("</tr>")
    for i, nom in enumerate(noms):
        out.append('<tr><th style="text-align:right">%s</th>' % nom)
        for j in range(len(noms)):
            v = int(m[i, j])
            if v == 0:
                fond, texte = "#FFFFFF", "#B79AA8"
            elif i == j:
                a = 0.15 + 0.85 * v / vmax
                fond = "rgba(%d,%d,%d,%.2f)" % (ROSE + (a,))
                texte = "#FFFFFF" if a > 0.55 else "#4A2038"
            else:
                fond, texte = "rgba(217,130,43,0.75)", "#FFFFFF"
            out.append('<td style="background:%s;color:%s">%d</td>' % (fond, texte, v))
        out.append("</tr>")
    out.append("</table></div>")
    return "".join(out)


def courbe_signal(signal, points=1500):
    """Forme d'onde réduite à ~1500 points (pour un graphique léger)."""
    pas = max(1, len(signal) // points)
    t = np.arange(0, len(signal), pas) / config.SAMPLE_RATE
    return pd.DataFrame({"Amplitude": np.asarray(signal)[::pas]}, index=pd.Index(t, name="Temps (s)"))


def _couleurs(x):
    """x entre 0 et 1 -> niveau de gris (blanc = faible, noir = fort)."""
    x = np.clip(x, 0.0, 1.0)[..., None]
    gris = 255.0 * (1.0 - x)
    return np.repeat(gris, 3, axis=-1)


def image_mfcc(signal, zoom_y=10, largeur_max=900):
    """Carte des MFCC (lignes = coefficients, colonnes = temps) en image noir et blanc."""
    c = mfcc(signal).T                         # (20, nombre de trames)
    bas, haut = np.percentile(c, 2), np.percentile(c, 98)
    x = (c - bas) / max(haut - bas, 1e-9)
    img = _couleurs(x).astype(np.uint8)
    img = np.repeat(img, zoom_y, axis=0)
    zoom_x = max(1, largeur_max // max(img.shape[1], 1))
    return np.repeat(img, zoom_x, axis=1)
