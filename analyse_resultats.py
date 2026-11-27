"""Analyse des résultats pour le rapport (confiances, IC 95 %, figures, annexes).

Utilisation (sur ton PC, dans le dossier du projet) :
    py -3.14 -m pip install matplotlib
    py -3.14 analyse_resultats.py --exclure EYA --inconnus data\\EYA

--exclure : dossier(s) de data/ à ne PAS utiliser pour apprendre (ici ta voix).
--inconnus : dossier de .wav d'une voix NON enrôlée, pour mesurer la confiance sur l'inconnu.
Tout est écrit dans le dossier resultats/ (images .png à 200 dpi + fichiers .csv/.txt).
Le découpage 75/25 (random_state=42) est le même que dans train.py.
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

import config
from features import empreinte_fichier, lire_audio, mfcc, _decouper_en_trames
from train import _nouveau_modele, lister_personnes

BLEU, ORANGE, GRIS = "#1F5F8B", "#B45309", "#6B7280"   # pas de rouge/vert (daltonisme)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=config.DATA_DIR)
    ap.add_argument("--exclure", nargs="*", default=[])
    ap.add_argument("--inconnus", default=None)
    ap.add_argument("--sortie", default="resultats")
    a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)

    # 1) Données (mêmes règles que train.py)
    personnes = {n: f for n, f in lister_personnes(a.data).items() if n not in a.exclure}
    chemins, X, y = [], [], []
    t0 = time.perf_counter()
    for nom, fichiers in personnes.items():
        for ch in fichiers:
            X.append(empreinte_fichier(ch)); y.append(nom); chemins.append(ch)
    ms_extraction = 1000 * (time.perf_counter() - t0) / len(X)
    X, y, chemins = np.array(X), np.array(y), np.array(chemins)
    print("Personnes : %d | enregistrements : %d" % (len(personnes), len(y)))

    X_app, X_test, y_app, y_test, c_app, c_test = train_test_split(
        X, y, chemins, test_size=0.25, stratify=y, random_state=42)
    clf = _nouveau_modele().fit(X_app, y_app)
    classes = list(clf.classes_)
    print("Apprentissage : %d | Test : %d" % (len(y_app), len(y_test)))

    # 2) Précision, IC exact, F1, confiances, marges, temps
    proba = clf.predict_proba(X_test)
    y_pred = clf.classes_[proba.argmax(axis=1)]
    ok = int((y_pred == y_test).sum()); n = len(y_test)
    ci = stats.binomtest(ok, n).proportion_ci(0.95, method="exact")
    print("\nPrécision top-1 : %d/%d = %.1f %%" % (ok, n, 100 * ok / n))
    print("IC 95 %% exact (Clopper-Pearson) : [%.1f %% ; %.1f %%]" % (100 * ci.low, 100 * ci.high))
    print("Macro-F1 : %.3f | hasard : %.1f %%" % (f1_score(y_test, y_pred, average="macro"), 100 / len(classes)))
    conf = proba.max(axis=1)
    bons = conf[y_pred == y_test]
    srt = np.sort(proba, axis=1); marge = srt[:, -1] - srt[:, -2]
    print("Confiance des prédictions correctes (%d) : moy %.1f %% | min %.1f %% | max %.1f %%"
          % (len(bons), 100 * bons.mean(), 100 * bons.min(), 100 * bons.max()))
    print("Marge top1-top2 (tous les tests) : moy %.1f points | min %.1f points"
          % (100 * marge.mean(), 100 * marge.min()))
    t0 = time.perf_counter()
    for ch in c_test[:10]:
        clf.predict_proba(empreinte_fichier(ch)[None, :])
    print("Temps moyen extraction + décision : %.0f ms par fichier" % (1000 * (time.perf_counter() - t0) / min(10, len(c_test))))

    rapport = classification_report(y_test, y_pred, digits=2, zero_division=0)
    print("\n" + rapport)
    open(os.path.join(a.sortie, "A1_rapport_par_locuteur.txt"), "w", encoding="utf-8").write(rapport)
    with open(os.path.join(a.sortie, "A2_fichiers_de_test.csv"), "w", encoding="utf-8") as f:
        f.write("fichier;vrai;predit;confiance\n")
        for ch, v, p, c in zip(c_test, y_test, y_pred, conf):
            f.write("%s;%s;%s;%.3f\n" % (os.path.basename(ch), v, p, c))

    # 3) Voix inconnues (non enrôlées)
    conf_inc = []
    if a.inconnus:
        print("\nVoix non enrôlée (%s) :" % a.inconnus)
        for nom in sorted(os.listdir(a.inconnus)):
            if nom.lower().endswith(".wav"):
                p = clf.predict_proba(empreinte_fichier(os.path.join(a.inconnus, nom))[None, :])[0]
                conf_inc.append(p.max())
                print("  %s -> %s (%.0f %%)%s" % (nom, clf.classes_[p.argmax()], 100 * p.max(),
                      "  [rejeté]" if p.max() < config.SEUIL_CONFIANCE else ""))
        if conf_inc:
            acc = sum(c >= config.SEUIL_CONFIANCE for c in conf_inc)
            print("Acceptées à tort (confiance >= %.0f %%) : %d/%d | confiance de %.0f %% à %.0f %%"
                  % (100 * config.SEUIL_CONFIANCE, acc, len(conf_inc), 100 * min(conf_inc), 100 * max(conf_inc)))
            print("Rappel : confiance minimale des voix connues bien classées = %.0f %%" % (100 * bons.min()))

    # 4) Figures
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Personne prédite"); ax.set_ylabel("Vraie personne")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else GRIS)
    fig.colorbar(im, label="Nombre de fichiers"); fig.tight_layout()
    fig.savefig(os.path.join(a.sortie, "fig4_matrice.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(conf, bins=10, range=(0, 1), color=BLEU, alpha=0.85, label="Voix connues (%d fichiers de test)" % n)
    for k, c in enumerate(conf_inc):
        ax.axvline(c, color=ORANGE, lw=2, label="Voix non enrôlée" if k == 0 else None)
    ax.axvline(config.SEUIL_CONFIANCE, ls="--", color=GRIS, label="Seuil de rejet (50 %)")
    ax.set_xlabel("Confiance du modèle"); ax.set_ylabel("Nombre de fichiers"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.sortie, "fig5_confiances.png"), dpi=200); plt.close(fig)

    sc = clf[0]                                   # le StandardScaler du modèle (PCA sur données normalisées)
    p = PCA(2).fit(sc.transform(X_app)); Z = p.transform(sc.transform(X_test))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cmap = plt.get_cmap("tab10")
    for k, c in enumerate(classes):
        m = y_test == c; ax.scatter(Z[m, 0], Z[m, 1], s=40, color=cmap(k % 10), label=c)
    ax.set_xlabel("Composante 1 (%.0f %% de la variance)" % (100 * p.explained_variance_ratio_[0]))
    ax.set_ylabel("Composante 2 (%.0f %% de la variance)" % (100 * p.explained_variance_ratio_[1]))
    ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(os.path.join(a.sortie, "fig6_pca.png"), dpi=200); plt.close(fig)

    # Fig. 3 : forme d'onde + carte des MFCC d'un fichier de test
    sig = lire_audio(c_test[0]); c = mfcc(sig).T
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5))
    a1.plot(np.arange(len(sig)) / config.SAMPLE_RATE, sig, color="black", lw=0.5)
    a1.set_xlabel("Temps (s)"); a1.set_ylabel("Amplitude")
    a2.imshow(c, aspect="auto", cmap="Greys", origin="lower")
    a2.set_xlabel("Trames (10 ms)"); a2.set_ylabel("Coefficient MFCC")
    fig.tight_layout(); fig.savefig(os.path.join(a.sortie, "fig3_mfcc.png"), dpi=200); plt.close(fig)

    # Fig. 7 : l'empreinte (40 nombres) de deux locuteurs
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for k, (nom, col) in enumerate(zip(classes[:2], [BLEU, ORANGE])):
        v = X[y == nom].mean(axis=0)
        ax.bar(np.arange(40) + 0.4 * k - 0.2, v, width=0.4, color=col, label=nom)
    ax.set_xlabel("Indice (1-20 : moyennes ; 21-40 : écarts-types)"); ax.set_ylabel("Valeur"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.sortie, "fig7_empreinte.png"), dpi=200); plt.close(fig)

    # Fig. 8 : suppression des silences (-35 dB)
    sig = lire_audio(c_test[0]); longueur = int(config.SAMPLE_RATE * config.FRAME_MS / 1000)
    pas = int(config.SAMPLE_RATE * config.HOP_MS / 1000)
    tr = _decouper_en_trames(sig, longueur, pas)
    e = 10 * np.log10(np.sum(tr ** 2, axis=1) + 1e-10); garde = e > e.max() - 35
    t = np.arange(len(e)) * config.HOP_MS / 1000
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(t, e, color=GRIS, lw=1, label="Énergie par trame")
    ax.scatter(t[~garde], e[~garde], s=8, color=ORANGE, label="Trames supprimées")
    ax.axhline(e.max() - 35, ls="--", color=BLEU, label="Seuil (maximum - 35 dB)")
    ax.set_xlabel("Temps (s)"); ax.set_ylabel("Énergie (dB)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.sortie, "fig8_silences.png"), dpi=200); plt.close(fig)
    print("\nFichiers créés dans le dossier :", a.sortie)


if __name__ == "__main__":
    main()
