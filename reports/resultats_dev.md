# Résultats préliminaires — Évaluation DEV YOLOv5s vs YOLOv8n

## 1. Objectif

Cette évaluation DEV constitue la phase de validation du pipeline expérimental avant son application au jeu de test final de 500 images.

Les deux modèles sont évalués sur exactement les mêmes 20 images du sous-ensemble de développement `trainval_dev_20.txt`, avec le protocole expérimental commun défini dans `protocole_experimental.md`.

L'objectif est de vérifier que l'inférence, le matching, l'audit et le calcul des métriques fonctionnent de manière reproductible pour les deux modèles.

## 2. Configuration expérimentale

| Élément | Configuration |
|---|---|
| Dataset | Pascal VOC 2007 |
| Sous-ensemble DEV | 20 images |
| Modèle 1 | YOLOv5s pré-entraîné |
| Modèle 2 | YOLOv8n pré-entraîné |
| Fine-tuning | Aucun |
| Résolution | 640 × 640 |
| Seuil de confiance | 0.25 |
| IoU NMS | 0.45 |
| IoU de matching | 0.50 |
| Classes étudiées | person, bicycle, car, bus, cat, dog |

Le même protocole de matching est appliqué aux deux modèles.

## 3. Résultats du matching

### YOLOv5s

- TP : **30**
- FP_NO_MATCH : **7**
- FP_LOCALIZATION : **7**
- CONFUSION : **0**
- FP total : **14**
- FN : **7**
- Événements : **51**

### YOLOv8n

- TP : **30**
- FP_NO_MATCH : **6**
- FP_LOCALIZATION : **3**
- CONFUSION : **0**
- FP total : **9**
- FN : **7**
- Événements : **46**

Sur ces 20 images, les deux modèles obtiennent le même nombre de TP et de FN. YOLOv8n produit moins de faux positifs selon la convention de matching utilisée.

## 4. Precision, Recall et F1-score

| Métrique | YOLOv5s | YOLOv8n |
|---|---:|---:|
| Precision | 68,18 % | **76,92 %** |
| Recall | 81,08 % | **81,08 %** |
| F1-score | 74,07 % | **78,95 %** |

Sur ces 20 images, YOLOv8n présente une meilleure précision et un meilleur F1-score, tandis que le recall est identique. Ces observations restent préliminaires et ne constituent pas la conclusion finale.

## 5. mAP

### Résultats par classe

| Classe | YOLOv5s AP@0.50 | YOLOv5s AP@0.50:0.95 | YOLOv8n AP@0.50 | YOLOv8n AP@0.50:0.95 |
|---|---:|---:|---:|---:|
| bicycle | Aucun GT | Aucun GT | Aucun GT | Aucun GT |
| bus | 0,3366 | 0,2356 | **0,6634** | **0,4980** |
| car | 0,8020 | 0,7178 | 0,8020 | **0,7624** |
| cat | 1,0000 | 0,7505 | 1,0000 | **0,9505** |
| dog | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| person | **0,8566** | **0,5078** | 0,7637 | 0,4751 |

### Résultats globaux

| Métrique | YOLOv5s | YOLOv8n |
|---|---:|---:|
| mAP@0.50 | 59,90 % | **64,58 %** |
| mAP@0.50:0.95 | 44,23 % | **53,72 %** |

Sur le sous-ensemble DEV, YOLOv8n obtient un mAP@0.50 et un mAP@0.50:0.95 supérieurs à ceux de YOLOv5s. YOLOv5s obtient toutefois de meilleurs AP pour `person`. `bicycle` ne possède aucun GT étudié sur cet échantillon et `dog` obtient un AP nul pour les deux modèles.

## 6. Analyse qualitative des erreurs

Une visualisation des images contenant au moins une erreur a été réalisée pour les deux modèles à partir des fichiers `errors.csv`.

Une image est sélectionnée dès qu'elle contient au moins un événement autre qu'un TP. Les TP présents dans ces images sont conservés afin de visualiser le contexte complet de la scène.

Les événements enregistrés contiennent notamment le type d'erreur, les classes, la confiance, l'IoU et les coordonnées des boîtes du ground truth et des prédictions. Cette structure permet de relier chaque événement à sa localisation dans l'image.

## 7. Vérification du pipeline

Le fichier de matching des deux modèles a été soumis à un audit. Pour YOLOv5s et YOLOv8n :

- les types d'événements respectent les règles définies ;
- la cohérence par image est respectée ;
- aucun doublon exact n'a été détecté ;
- le matching est cohérent avec les règles actuelles.

## 8. Conclusion de la phase DEV

Le pipeline complet fonctionne pour YOLOv5s et YOLOv8n sur les mêmes 20 images :

**inférence → filtrage des classes → matching → audit → analyse des erreurs → métriques → mAP.**

Les résultats DEV donnent un avantage préliminaire à YOLOv8n sur la précision, le F1-score et les deux mesures de mAP, tandis que le recall est identique sur cet échantillon.

Ces résultats ne constituent pas les résultats finaux du projet. L'évaluation définitive sera réalisée sur le sous-ensemble de **500 images de test**, non utilisé pour les décisions méthodologiques de développement.

À l'issue de cette documentation, le protocole expérimental doit être considéré comme **figé**. Toute modification ultérieure devra être limitée à la correction d'une erreur méthodologique avérée et devra être documentée.

## 9. Fichiers de résultats

```text
results/
├── yolov5/
│   ├── predictions/
│   ├── evaluation/
│   │   ├── matching_results.csv
│   │   ├── metrics_dev.csv
│   │   └── map_dev.csv
│   └── errors.csv
│
└── yolov8/
    ├── predictions/
    ├── evaluation/
    │   ├── matching_results.csv
    │   ├── metrics_dev.csv
    │   └── map_dev.csv
    └── errors.csv
```
