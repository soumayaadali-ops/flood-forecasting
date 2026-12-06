# Prévision de crues : Isère à Grenoble (station W141001001)

Projet Deep Learning multimodal : série temporelle hydrométrique + imagerie satellite (Sentinel) + météo.
Ce dépôt contient le pipeline de données (Tâche 3, partie A) ; l'étude de la fusion (partie B) est dans le rapport PDF.

## Installation

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Récupération des données

Les données ne sont pas dans Git (dossiers `data/raw`, `data/interim`, `data/processed`). Deux options :

1. **Reconstruire depuis les sources** : `python src/pipeline.py` (environ 40 minutes, quotas Open-Meteo).
   HydroBASINS et HydroRIVERS (Europe) se téléchargent à la main sur https://www.hydrosheds.org
   et se placent dans `data/raw/hydrosheds/`.
2. **Restaurer depuis une sauvegarde** : copier le dossier de sauvegarde (voir `pipeline.sauvegarde`
   dans `config/config.yaml`), puis `python src/pipeline.py --restaurer`.

## Exécution du pipeline (commande unique)

```powershell
python src/pipeline.py
```

Étapes : `collecte_hydro` -> `collecte_geo` -> `collecte_meteo` -> `collecte_satellite` -> `dataset` -> `validation`.
Une étape dont les entrées, paramètres et code n'ont pas changé est ignorée (empreintes SHA-256).
Si la validation échoue, le pipeline s'arrête avec un code d'erreur.

Autres options : `--force <étape>`, `--adopt` (enregistre l'état actuel sans rien exécuter),
`--sauvegarde`, `--restaurer`.

## Tests

```powershell
python -m pytest tests -q
```

Tests de schéma, de doublons et de continuité, de valeurs manquantes et aberrantes, de cohérence entre
modalités (masque et âge des images, causalité), et d'absence de fuite entre train, validation et test.

## Organisation

| Dossier | Contenu |
|---|---|
| `config/config.yaml` | Tous les chemins, seuils et paramètres |
| `src/` | Une étape = un script (`collecte_*.py`, `fusion.py` pour l'alignement, `pipeline.py` pour l'orchestration) |
| `tests/` | Tests unitaires et tests de données |
| `data/metadata/` | Journal de collecte, catalogue Sentinel, statistiques, manifeste |
| `data/sample/` | Petit échantillon utilisé par la CI |

## Choix d'outils et limites

- **Pas de DVC** : une politique de sécurité Windows (Application Control) bloque `dvc.exe`
  puis une de ses bibliothèques. L'orchestration est un script Python. Le manifeste
  (`data/metadata/manifest.json`) donne l'empreinte des fichiers clés, mais il n'y a ni historique
  par commit, ni stockage distant versionné. Les fichiers de plus de 50 Mo sont comparés par leur taille.
- La CI exécute les tests sur l'échantillon, sans relancer la collecte.
- La hauteur d'eau n'est disponible que sur 30 jours (API temps réel) ; la cible est le débit à +1, +2 et +3 jours.
- Voir `DATA_CARD.md` pour les sources, les volumes et les biais.

## Tâche 4 : modèles multimodaux (débit + météo)

### Installation supplémentaire

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install pandas numpy pyyaml pytest ruff mlflow matplotlib
```

Placer `dataset_jour.csv` dans `data/processed/` (non versionné).

### Lancement

| Commande | Rôle |
|---|---|
| `python src\train.py --fumee` | Vérification rapide (1 époque) |
| `python src\train.py` | Entraînement complet (4 modèles x 3 graines) |
| `python src\evaluate.py` | Évaluation sur le test et tableau comparatif |
| `python src\plots.py` | Courbes d'apprentissage et crue de 2023 |
| `python src\pipeline.py` | Pipeline complet (inclut entraînement et évaluation) |

### Suivi des expériences (MLflow)

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Ouvrir http://127.0.0.1:5000 : paramètres, commit Git, empreinte des données, métriques par époque.

### Résultats

- `reports/metrics.json` : métriques par modèle, graine et horizon
- `reports/results_table.md` : tableau comparatif (moyenne ± écart-type sur 3 graines)
- `reports/plots/` : figures du rapport

### Tests

```powershell
python -m pytest tests -q
```