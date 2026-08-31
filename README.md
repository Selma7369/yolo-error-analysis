# Analyse des erreurs sémantiques des modèles légers de détection d'objets

Comparaison de YOLOv5s et YOLOv8n sur Pascal VOC 2007, avec une analyse fine des erreurs de détection plutôt qu'une simple comparaison de mAP.

Projet réalisé dans le cadre du TER (Travail d'Étude et de Recherche) du Master 1 Ingénierie de l'Intelligence Artificielle, Université Paris 8, sous la direction de M. Boubchir Larbi.

**Auteure :** Selma Lalou

---

## Le projet en résumé

L'objectif n'est pas seulement de dire "quel modèle est meilleur", mais de comprendre **comment et pourquoi** les deux modèles se trompent. Le pipeline distingue plusieurs types d'erreurs (faux positif sans correspondance, faux positif de localisation, confusion entre classes, faux négatif) plutôt que de tout regrouper sous un score global, et une partie des erreurs a été examinée manuellement pour identifier des causes probables (occlusion, petit objet, arrière-plan complexe...).

Le projet comprend :
- un pipeline complet d'inférence, de matching et de calcul de métriques pour YOLOv5s et YOLOv8n ;
- une catégorisation manuelle d'un échantillon d'erreurs ;
- une interface Streamlit pour visualiser les détections, les erreurs et les comparaisons entre modèles ;
- une exploration de YOLO-World (détecteur open-vocabulary) sur un échantillon d'erreurs de confusion, en ouverture vers les approches combinant vision et langage.

## Dataset

Pascal VOC 2007, restreint à six classes : `person`, `bicycle`, `car`, `bus`, `cat`, `dog`.

Deux jeux d'images distincts, jamais mélangés :
- **dev** (20 images, tirées du split *trainval*) : sert uniquement à construire et déboguer le pipeline.
- **test** (500 images, tirées du split *test* officiel via une sélection stratifiée) : sert à l'évaluation finale.

## Protocole expérimental

Les deux modèles sont évalués dans des conditions strictement identiques :

| Paramètre | Valeur |
|---|---|
| Résolution d'entrée | 640×640 |
| Seuil de confiance | 0,25 |
| IoU du NMS interne | valeur par défaut Ultralytics (~0,45) |
| IoU de matching | 0,50 |
| Fine-tuning | aucun (modèles pré-entraînés COCO) |

Le matching applique une règle un-à-un (chaque objet réel n'est associé qu'à une seule prédiction, prédictions triées par confiance décroissante) et classe chaque événement en TP, FP_NO_MATCH, FP_LOCALIZATION, CONFUSION ou FN.

Détails complets dans [`reports/protocole_experimental.md`](reports/protocole_experimental.md).

## Résultats (jeu de test, 500 images)

| Modèle | Precision | Recall | F1 | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|---|
| YOLOv5s | 73,16 % | 84,03 % | 78,22 % | 76,77 % | 54,72 % |
| YOLOv8n | 80,05 % | 82,45 % | 81,23 % | 75,82 % | 56,38 % |

YOLOv8n produit moins de fausses détections (meilleure Precision) mais rate un peu plus d'objets réels que YOLOv5s (Recall légèrement inférieur). Le détail par classe et l'analyse des causes d'erreurs sont dans le rapport.

## Structure du projet

```
src/
  inference/      inference YOLOv5s / YOLOv8n
  evaluation/      matching, calcul des metriques et du mAP
  analysis/        analyse par classe, echantillonnage et
                    categorisation des erreurs
  visualization/   generation des visualisations d'erreurs
  dataset/         preparation et validation des splits dev/test
  exploration/     exploration YOLO-World

app/               interface Streamlit
data/              dataset Pascal VOC (non versionne)
splits/            fichiers de repartition dev (20 images) / test (500 images)
results/           resultats produits par le pipeline (CSV, figures)
outputs/           visualisations d'erreurs generees (images)
reports/           protocole experimental et notes de suivi
external/          depot YOLOv5 clone (necessaire a torch.hub), non developpe ici
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Les poids des modèles (`yolov5s.pt`, `yolov8n.pt`, `yolov8s-worldv2.pt`) se téléchargent automatiquement au premier lancement via `ultralytics` / `torch.hub`.

Le dataset Pascal VOC 2007 (train/val + test) doit être placé dans `data/VOC2007/` (non inclus dans le dépôt, trop volumineux).

## Utilisation

Le pipeline se lance étape par étape, pour chaque modèle et chaque split :

```bash
# Préparation des jeux d'images (une seule fois)
python src\dataset\create_trainval_dev.py
python src\dataset\select_test_subset.py

# Inférence
python src\inference\run_yolov5.py --split dev
python src\inference\run_yolov5.py --split test
python src\inference\run_yolov8.py --split dev
python src\inference\run_yolov8.py --split test

# Matching + métriques (pour chaque modèle et chaque split)
python src\evaluation\match_predictions.py --model yolov5 --split test
python src\evaluation\calculate_metrics.py --model yolov5 --split test
python src\evaluation\calculate_map.py --model yolov5 --split test
```

(remplacer `yolov5`/`test` selon le modèle et le split voulus)

Pour l'interface graphique :

```bash
streamlit run app/streamlit_app.py
```

Trois onglets : détection en direct sur une image fournie, visualisation détaillée des erreurs (Ground Truth vs prédictions), et comparaison chiffrée entre les deux modèles.

## Exploration YOLO-World

Un détecteur open-vocabulary (YOLO-World) a été testé sur un échantillon de sept images correspondant à des erreurs de confusion identifiées chez YOLOv5s/YOLOv8n, pour observer si un modèle combinant vision et texte corrige ce type d'erreur. Résultats et discussion dans le rapport, section *Ouverture sur des perspectives futures*.

```bash
python src\exploration\explore_yolo_world.py
```

## Rapport et dépôt

Le rapport complet (LaTeX) détaille la méthodologie, les résultats et l'analyse critique du projet.

Lien du dépôt GitHub : https://github.com/Selma7369/TER-YOLO