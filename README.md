# Reconnaissance du locuteur (Python + Streamlit)

Application qui reconnaît **qui parle** à partir de la voix.
Explication détaillée en arabe : voir `EXPLICATION.md`.

## Installation

```
pip install -r requirements.txt
```

## Test rapide (fausses voix, sans micro)

```
python make_demo_data.py
python train.py data_demo modele_demo.joblib
python predict.py data_demo/voix_grave/voix_grave_01.wav modele_demo.joblib
```

## Application complète

```
streamlit run app.py
```

1. **Ajouter des voix** : 10 à 20 enregistrements de 5 à 10 s par personne (minimum 2 personnes, 6 enregistrements chacune).
2. **Entraîner** : clique sur le bouton, regarde la précision.
3. **Reconnaître** : parle dans le micro ou envoie un fichier .wav.

## Fichiers

- `config.py` : réglages
- `features.py` : lecture audio + MFCC (empreinte vocale)
- `train.py` : entraînement (SVC) + précision
- `predict.py` : reconnaissance
- `app.py` : interface Streamlit
- `make_demo_data.py` : fausses voix pour tester

## Remarques

- Les enregistrements sont rangés dans `data/<nom>/`, le modèle dans `modele.joblib`.
- Demande toujours le consentement des personnes enregistrées.
- Le système reconnaît seulement les personnes connues : une voix inconnue sera souvent associée à la personne la plus proche.
