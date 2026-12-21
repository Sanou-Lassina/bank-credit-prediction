# Mise à jour et déploiement — Thera Bank

## Correctif de compatibilité du modèle

Le modèle `modele_thera_bank.pkl` a été chargé et testé avec succès avec :

- Python 3.13.5
- scikit-learn 1.8.0
- NumPy 2.3.5
- SciPy 1.17.0
- joblib 1.5.3

Les versions des bibliothèques qui interviennent directement dans la sérialisation et le calcul du modèle sont donc fixées dans `requirements.txt` afin d'éviter qu'un déploiement installe automatiquement des versions incompatibles.

## Fichiers indispensables à conserver à la racine du dépôt

- `app.py`
- `analyse_marketing.py`
- `modele_thera_bank.pkl`
- `seuils_revenu.pkl`
- `seuils_age.pkl`
- `seuils_pret_hypothecaire.pkl`
- `metrics.json`
- `style.css`
- `thera_bank.xlsx`
- `requirements.txt`
- `.python-version`

## Mise à jour du dépôt GitHub

Depuis le dossier du projet, ouvrir un terminal puis exécuter :

```bash
git add app.py analyse_marketing.py requirements.txt .python-version README_DEPLOIEMENT.md
git commit -m "Fix: stabilisation des dependances du modele"
git push origin main
```

Si la branche principale du dépôt est `master`, remplacer `main` par `master`.

Après le push, ouvrir les paramètres de l'application sur Streamlit Community Cloud et lancer **Reboot app** si le redéploiement automatique ne démarre pas. En cas de cache persistant, utiliser **Clear cache** puis redémarrer l'application.

## Vérification après déploiement

Tester au minimum :

1. Le chargement initial de l'application.
2. Une prédiction individuelle.
3. Une prédiction en lot avec un CSV.
4. La page des performances et l'explication SHAP.

Ne pas supprimer les fichiers `.pkl` ni les données Excel pendant cette mise à jour.
