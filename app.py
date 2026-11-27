"""Étape 6 (partie 2) : l'interface (application web avec Streamlit).

Lancer avec :  lancer_application.bat   (double-clic)
ou :           voir la commande dans le fichier lancer_application.bat
(il faut être dans le dossier du projet)
"""
import html
import os
import re
import shutil
import time

import pandas as pd
import streamlit as st

import config
from features import lire_audio
from predict import charger_modele, predire
from train import entrainer, lister_personnes
from ui_helpers import (FichierLocal, barre_confiance, barres_html, courbe_signal,
                        image_mfcc, matrice_html)

st.set_page_config(page_title="Reconnaissance du locuteur", page_icon="🎙️", layout="wide")

# ----------------------------------------------------------------------
# Style : rose bébé, doux et professionnel
# (couleurs fixes : le texte reste lisible en thème clair ou sombre)
# ----------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {max-width: 1250px; padding-top: 2.2rem;}
[data-testid="stAppDeployButton"] {display: none;}
footer {visibility: hidden;}

.hero {background: linear-gradient(135deg, #F9C9DC 0%, #FBE1EC 55%, #FFF0F5 100%);
       padding: 30px 36px; border-radius: 22px; margin-bottom: 20px;
       border: 1px solid #F3C9D8; box-shadow: 0 4px 16px rgba(194, 71, 122, 0.12);}
.hero-t {font-size: 2.1rem; font-weight: 700; color: #4A2038; line-height: 1.2;}
.hero-s {font-size: 1.05rem; color: #7A3F5C; margin-top: 6px;}
.chip {display: inline-block; background: rgba(255, 255, 255, 0.75); color: #7A2B52;
       border: 1px solid #F3C9D8; border-radius: 999px; padding: 3px 14px;
       font-size: 0.85rem; font-weight: 600; margin: 12px 8px 0 0;}

.res {border-radius: 22px; padding: 24px 30px; margin: 12px 0 18px 0;}
.res-ok {background: #FDEAF1; border: 2px solid #C2477A;}
.res-no {background: #FFF1D6; border: 2px solid #D9822B;}
.res-l {font-size: 0.95rem; color: #7A3F5C;}
.res-n {font-size: 2.6rem; font-weight: 700; color: #4A2038; line-height: 1.2;}
.res-c {font-size: 1.15rem; color: #4A2038;}

.note {background: #FDEAF1; border-left: 5px solid #C2477A; border-radius: 12px;
       padding: 14px 18px; color: #4A2038; margin: 8px 0;}
.pill {display: inline-block; border-radius: 999px; padding: 6px 16px; font-weight: 600; font-size: 0.9rem;}
.pill-ok {background: #E3F4EA; color: #17613A;}
.pill-no {background: #FFF1D6; color: #8A4B0A;}
.foot {text-align: center; color: #8A5A72; font-size: 0.85rem; margin-top: 36px;}

.rk {display: flex; align-items: center; gap: 12px; margin: 9px 0;}
.rk-n {width: 170px; font-weight: 600; color: #4A2038; white-space: nowrap;}
.rk-b {flex: 1; background: #F9C9DC; border-radius: 999px; height: 12px; overflow: hidden;}
.rk-b div {height: 100%; background: #C2477A; border-radius: 999px;}
.rk-p {width: 58px; text-align: right; color: #4A2038; font-weight: 600;}

.mat {border-collapse: separate; border-spacing: 3px; font-size: 0.85rem; color: #4A2038;}
.mat th {font-weight: 600; padding: 4px 8px; color: #7A3F5C; white-space: nowrap;}
.mat td {text-align: center; padding: 7px 10px; border-radius: 8px; min-width: 34px;}

[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #F3C9D8; border-radius: 16px;
       padding: 12px 18px; box-shadow: 0 2px 8px rgba(194, 71, 122, 0.08);}
.stButton button {border-radius: 12px; font-weight: 600;}
button[data-baseweb="tab"] p {font-size: 1.05rem; font-weight: 600;}
button[data-baseweb="tab"][aria-selected="true"] {background: #FDE0EA; border-radius: 12px 12px 0 0;}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><div class="hero-t">🎙️ Reconnaissance du locuteur</div>'
    '<div class="hero-s">Qui parle ? L\'application écoute une voix et trouve la personne.</div>'
    '<span class="chip">MFCC</span><span class="chip">SVM</span>'
    '<span class="chip">Python</span><span class="chip">Streamlit</span></div>',
    unsafe_allow_html=True,
)

# st.session_state = la mémoire de la page (elle garde les valeurs entre deux clics)
if "compteur" not in st.session_state:
    st.session_state.compteur = 0      # sert à vider les boutons d'enregistrement après sauvegarde
if "message" not in st.session_state:
    st.session_state.message = None


def note(texte):
    """Petit message d'information rose."""
    st.markdown('<div class="note">%s</div>' % html.escape(texte), unsafe_allow_html=True)


def nom_propre(nom):
    """Garde seulement lettres, chiffres, _ et - (pour un nom de dossier sûr)."""
    return re.sub(r"[^\w-]", "", nom.strip().replace(" ", "_"))


def sauvegarder(nom_brut, octets):
    """Vérifie l'audio puis le range dans data/<nom>/. Rend (ok, message)."""
    nom = nom_propre(nom_brut)
    if not nom:
        return False, "Écris d'abord le nom de la personne."
    try:
        signal = lire_audio(octets)
    except Exception:
        return False, "Fichier audio illisible (utilise un fichier WAV)."
    duree = len(signal) / config.SAMPLE_RATE
    if duree < config.DUREE_MIN_S:
        return False, "Enregistrement trop court (%.1f s). Minimum : %.0f s." % (duree, config.DUREE_MIN_S)
    dossier = os.path.join(config.DATA_DIR, nom)
    os.makedirs(dossier, exist_ok=True)
    chemin = os.path.join(dossier, "%s_%d.wav" % (nom, time.time_ns()))
    with open(chemin, "wb") as f:
        f.write(octets)
    return True, "Enregistrement sauvegardé pour %s (%.1f s)." % (nom, duree)


DEMO_MODE = os.environ.get("DEMO_MODE", "0") == "1"   # DEMO_MODE=1 : cache le bouton « Supprimer »

personnes = lister_personnes()

# Premier lancement (ex : Streamlit Cloud) : pas de modele.joblib -> on l'entraîne tout seul
if not os.path.exists(config.MODEL_PATH) and len(personnes) >= 2:
    with st.spinner("Premier lancement : entraînement du modèle…"):
        try:
            entrainer()
        except ValueError as e:
            st.error(str(e))

modele_pret = os.path.exists(config.MODEL_PATH)

# ----------------------------------------------------------------------
# Barre latérale : résumé du projet
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Le projet")
    st.write(
        "**1.** Ajouter des voix  \n"
        "**2.** Entraîner le modèle  \n"
        "**3.** Reconnaître une voix"
    )
    st.divider()
    st.metric("Personnes", len(personnes))
    st.metric("Enregistrements", sum(len(v) for v in personnes.values()))
    if modele_pret:
        st.markdown('<span class="pill pill-ok">Modèle prêt ✅</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill pill-no">Pas encore de modèle</span>', unsafe_allow_html=True)
    st.caption("Méthode : MFCC (empreinte vocale de 40 nombres) + SVM.")

onglet1, onglet2, onglet3 = st.tabs(["1️⃣ Ajouter des voix", "2️⃣ Entraîner", "3️⃣ Reconnaître"])

# =====================  Onglet 1 : collecter les données  =====================
with onglet1:
    st.write(
        "Écris le nom, puis ajoute la voix. Fais **10 à 20 enregistrements** "
        "de **5 à 10 secondes** pour chaque personne (parle normalement, phrases différentes)."
    )
    gauche, droite = st.columns(2, gap="large")

    with gauche:
        st.subheader("Nouvel enregistrement")
        nom = st.text_input("Nom de la personne", key="nom_personne", placeholder="ex : eya")

        if st.session_state.message:
            st.success(st.session_state.message)
            st.session_state.message = None

        source_ajout = st.radio("Comment ajouter la voix ?", ["🎙️ Micro", "📁 Fichiers .wav"],
                                horizontal=True, key="source_ajout")
        if source_ajout == "🎙️ Micro":
            audio = st.audio_input("Enregistrer avec le micro", key="rec_%d" % st.session_state.compteur)
            if audio is not None:
                st.audio(audio.getvalue(), format="audio/wav")
                if st.button("💾 Sauvegarder cet enregistrement", type="primary"):
                    ok, msg = sauvegarder(nom, audio.getvalue())
                    if ok:
                        st.session_state.message = msg
                        st.session_state.compteur += 1
                        st.rerun()
                    else:
                        st.error(msg)
        else:
            fichiers = st.file_uploader(
                "Choisis un ou plusieurs fichiers .wav",
                type=["wav"],
                accept_multiple_files=True,
                key="up_%d" % st.session_state.compteur,
            )
            if fichiers and st.button("💾 Sauvegarder %d fichier(s)" % len(fichiers), type="primary"):
                sauves, erreurs = 0, []
                for f in fichiers:
                    ok, msg = sauvegarder(nom, f.getvalue())
                    if ok:
                        sauves += 1
                    else:
                        erreurs.append("%s : %s" % (f.name, msg))
                for e in erreurs:
                    st.error(e)
                if sauves:
                    st.session_state.message = "%d fichier(s) sauvegardé(s)." % sauves
                    st.session_state.compteur += 1
                    st.rerun()

    with droite:
        st.subheader("Données actuelles")
        if personnes:
            c1, c2 = st.columns(2)
            c1.metric("Personnes", len(personnes))
            c2.metric("Enregistrements", sum(len(v) for v in personnes.values()))
            for nom_p, fichiers_p in personnes.items():
                n = len(fichiers_p)
                etat = "✅" if n >= config.MIN_ENREGISTREMENTS else "⚠️"
                st.progress(min(n / 20.0, 1.0), text="%s %s : %d enregistrement(s)" % (etat, nom_p, n))
            st.caption("⚠️ = pas assez (minimum %d). Objectif : 20 par personne." % config.MIN_ENREGISTREMENTS)

            if not DEMO_MODE:
                with st.expander("🗑️ Gérer les données"):
                    cible = st.selectbox("Supprimer une personne", list(personnes.keys()))
                    confirme = st.checkbox("Je confirme : supprimer tous ses enregistrements")
                    if st.button("Supprimer"):
                        if confirme:
                            shutil.rmtree(os.path.join(config.DATA_DIR, cible), ignore_errors=True)
                            st.session_state.message = "« %s » supprimée. Pense à ré-entraîner le modèle." % cible
                            st.rerun()
                        else:
                            st.warning("Coche d'abord la case de confirmation.")
        else:
            note("Aucune donnée pour le moment.")

# =====================  Onglet 2 : entraîner  =====================
with onglet2:
    st.write(
        "Quand il y a **au moins 2 personnes** avec **%d enregistrements ou plus** chacune, "
        "clique sur le bouton. Le modèle apprend les voix, puis on mesure sa **précision** "
        "avec des enregistrements qu'il n'a jamais vus." % config.MIN_ENREGISTREMENTS
    )
    if st.button("🧠 Entraîner le modèle", type="primary"):
        with st.spinner("Entraînement en cours…"):
            try:
                res = entrainer()
            except ValueError as e:
                st.error(str(e))
            else:
                st.success("Modèle entraîné et sauvegardé ✅")
                m1, m2, m3 = st.columns(3)
                m1.metric("Personnes", len(res["classes"]))
                m2.metric("Enregistrements", sum(res["comptes"].values()))
                if res["precision"] is not None:
                    m3.metric("Précision (%d fichiers de test)" % res["n_test"],
                              "%.0f %%" % (res["precision"] * 100))
                    st.subheader("Matrice de confusion")
                    st.caption("Lignes = vraie personne, colonnes = personne prédite. "
                               "Rose = bonne réponse, orange = erreur.")
                    st.markdown(matrice_html(res["matrice"], res["classes"]), unsafe_allow_html=True)
                else:
                    note("Pas assez de données pour calculer la précision.")
                for ignore in res["ignores"]:
                    st.warning("Fichier ignoré : " + ignore)

# =====================  Onglet 3 : reconnaître  =====================
with onglet3:
    if not os.path.exists(config.MODEL_PATH):
        note("Il n'y a pas encore de modèle. Va à l'onglet « Entraîner » d'abord.")
    else:
        modele = charger_modele()
        gauche, droite = st.columns(2, gap="large")
        source = None

        with gauche:
            st.subheader("Audio à analyser")
            # On choisit UNE seule source, pour ne pas mélanger micro, fichier et exemple
            mode = st.radio("Source de l'audio :", ["🎙️ Micro", "📁 Fichier .wav", "📂 Exemple du corpus"],
                            horizontal=True)
            if mode == "🎙️ Micro":
                st.caption("Parle dans le micro (3 à 5 secondes).")
                source = st.audio_input("Dis quelque chose", key="test_audio")
            elif mode == "📁 Fichier .wav":
                source = st.file_uploader("Choisis un fichier .wav", type=["wav"], key="test_upload")
            else:
                if personnes:
                    choix = st.selectbox("Personne", list(personnes.keys()), key="ex_personne")
                    chemins = {os.path.basename(c): c for c in personnes[choix]}
                    nom_fichier = st.selectbox("Enregistrement", list(chemins.keys()), key="ex_fichier")
                    source = FichierLocal(chemins[nom_fichier])
                    st.caption("Ce fichier fait partie des données d'entraînement : c'est un exemple, "
                               "pas un test de précision.")
                else:
                    note("Il n'y a pas encore de données.")

            octets = None
            if source is not None:
                octets = source.getvalue()
                st.caption("Audio analysé : %s" % (getattr(source, "name", None) or "enregistrement du micro"))
                st.audio(octets, format="audio/wav")

        with droite:
            st.subheader("Résultat")
            if octets is None:
                note("Ajoute un audio pour voir le résultat ici.")
            else:
                try:
                    nom_trouve, confiance, probas = predire(modele, octets)
                except Exception as e:
                    st.error("Impossible d'analyser cet audio : %s" % e)
                else:
                    if nom_trouve == "Inconnu":
                        st.markdown(
                            '<div class="res res-no"><div class="res-l">Résultat</div>'
                            '<div class="res-n">🤔 Voix inconnue</div>'
                            '<div class="res-c">Confiance trop faible : %.0f %%</div></div>' % (confiance * 100),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<div class="res res-ok"><div class="res-l">C\'est probablement</div>'
                            '<div class="res-n">%s</div>'
                            '<div class="res-c">Confiance : %.0f %%</div>%s</div>'
                            % (html.escape(nom_trouve), confiance * 100, barre_confiance(confiance)),
                            unsafe_allow_html=True,
                        )
                    st.write("**Les 5 personnes les plus probables :**")
                    meilleurs = sorted(probas.items(), key=lambda t: -t[1])[:5]
                    st.markdown(barres_html(meilleurs), unsafe_allow_html=True)

        if octets is not None:
            with st.expander("🔬 Voir l'analyse du signal (forme d'onde et MFCC)"):
                try:
                    signal = lire_audio(octets)
                    st.write("**Forme d'onde** : le son dans le temps.")
                    st.line_chart(courbe_signal(signal), color="#000000", height=200)
                    st.write("**Carte des MFCC** : 20 coefficients (lignes) au cours du temps (colonnes). "
                             "C'est l'empreinte vocale calculée à partir de cet audio.")
                    st.image(image_mfcc(signal))
                except Exception as e:
                    st.error("Impossible d'afficher l'analyse : %s" % e)

st.markdown('<div class="foot">Projet de reconnaissance du locuteur · MFCC + SVM · Master M2 ARTI2</div>',
            unsafe_allow_html=True)
