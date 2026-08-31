# Protocole expérimental --- Comparaison YOLOv5 vs YOLOv8

## 1. Objet du protocole

Ce protocole définit les conditions expérimentales retenues pour la
comparaison de deux modèles de détection d'objets, **YOLOv5s** et
**YOLOv8n**, sur le dataset **Pascal VOC 2007**.

L'objectif est de garantir une comparaison contrôlée et reproductible.
Les deux modèles sont donc évalués avec **exactement le même dataset,
les mêmes classes, les mêmes paramètres d'inférence, les mêmes règles de
matching et les mêmes métriques**.

Le protocole est d'abord validé sur un sous-ensemble de développement de
20 images, puis appliqué sans modification au jeu de test final de 500
images.

------------------------------------------------------------------------

# 2. Dataset

## 2.1 Dataset principal

Le dataset utilisé est **Pascal VOC 2007**.

Les annotations de vérité terrain (Ground Truth) sont constituées des
bounding boxes et des classes associées aux objets présents dans les
images.

## 2.2 Classes étudiées

L'étude porte exclusivement sur les six classes suivantes :

-   `person`
-   `bicycle`
-   `car`
-   `bus`
-   `cat`
-   `dog`

Toute prédiction ou annotation appartenant à une classe extérieure à cet
ensemble est ignorée avant l'évaluation.

## 2.3 Sous-ensemble de développement

Un sous-ensemble de **20 images** est utilisé pour le développement et
la validation du pipeline expérimental.

Fichier :

``` text
splits/trainval_dev_20.txt
```

Ces images servent notamment à :

-   vérifier le fonctionnement de l'inférence ;
-   valider le matching entre prédictions et Ground Truth ;
-   vérifier les règles de classification des erreurs ;
-   tester les scripts de calcul des métriques ;
-   effectuer la visualisation des erreurs ;
-   valider la cohérence du protocole sur YOLOv5 et YOLOv8.

## 2.4 Jeu de test final

Le jeu de test final contient **500 images**.

Fichier :

``` text
splits/test_subset_500.txt
```

Ces images sont réservées à l'évaluation finale.

Elles ne doivent pas être utilisées pour modifier ou ajuster le
protocole, les paramètres ou les choix méthodologiques.

------------------------------------------------------------------------

# 3. Modèles

Deux modèles pré-entraînés sont comparés :

-   **YOLOv5s**
-   **YOLOv8n**

Les deux modèles utilisent leurs **poids officiels pré-entraînés sur
COCO**.

Aucun entraînement supplémentaire n'est réalisé dans le cadre de cette
comparaison :

-   pas de fine-tuning ;
-   pas d'entraînement sur Pascal VOC 2007 ;
-   pas d'adaptation des poids ;
-   pas d'optimisation supplémentaire des modèles.

L'objectif est donc de comparer les comportements des deux modèles
pré-entraînés dans des conditions d'évaluation identiques.

------------------------------------------------------------------------

# 4. Paramètres d'inférence

Les paramètres d'inférence sont identiques pour YOLOv5 et YOLOv8.

  Paramètre                     Valeur
  ----------------------------- -----------------------------------------------
  Résolution d'entrée           `640 × 640`
  Seuil de confiance            `0.25`
  IoU du NMS interne            valeur par défaut Ultralytics, environ `0.45`
  Fine-tuning                   Aucun
  Entraînement supplémentaire   Aucun

## 4.1 Résolution d'entrée

Les deux modèles reçoivent les images avec une résolution d'entrée fixée
à **640 × 640 pixels**.

Cette valeur est maintenue identique pour les deux modèles afin d'éviter
qu'une différence de résolution d'inférence influence la comparaison.

## 4.2 Seuil de confiance

Le seuil de confiance est fixé à :

``` text
conf = 0.25
```

Ce seuil est identique pour YOLOv5 et YOLOv8.

## 4.3 NMS

Le seuil IoU utilisé par le Non-Maximum Suppression (NMS) interne reste
à la **valeur par défaut d'Ultralytics, environ 0.45**.

Ce paramètre n'est pas modifié expérimentalement.

------------------------------------------------------------------------

# 5. Protocole de matching

Le matching établit la correspondance entre les prédictions d'un modèle
et les bounding boxes de vérité terrain.

Le seuil IoU utilisé pour décider qu'une prédiction peut correspondre à
un objet Ground Truth est :

``` text
IoU = 0.50
```

## 5.1 Ordre des prédictions

Pour chaque image, les prédictions sont triées par **confiance
décroissante**.

La correspondance est ensuite effectuée selon un principe **one-to-one**
:

> une bounding box Ground Truth ne peut être associée qu'à une seule
> prédiction.

De même, une prédiction est associée au plus à un seul Ground Truth dans
la phase de matching.

## 5.2 Recherche du meilleur Ground Truth

Pour chaque prédiction, le Ground Truth disponible présentant le
**meilleur IoU** est recherché.

La classification dépend ensuite du seuil IoU de `0.50` et de la classe
prédite par rapport à la classe réelle.

## 5.3 Convention de classification

### True Positive --- TP

Une prédiction est classée **TP** lorsque :

``` text
IoU ≥ 0.50
ET
classe prédite = classe réelle
```

### Confusion

Une prédiction est classée **CONFUSION** lorsque :

``` text
IoU ≥ 0.50
ET
classe prédite ≠ classe réelle
```

Cette catégorie correspond à une détection spatialement suffisamment
proche d'un objet réel, mais avec une classe incorrecte.

### Faux positif de localisation --- FP_LOCALIZATION

Une prédiction est classée **FP_LOCALIZATION** lorsque :

``` text
IoU < 0.50
ET
classe prédite = classe réelle
```

Dans ce cas, le modèle a prédit la bonne classe mais la localisation est
insuffisante.

### Faux positif sans correspondance --- FP_NO_MATCH

Une prédiction est classée **FP_NO_MATCH** lorsque :

``` text
IoU < 0.50
ET
classe prédite ≠ classe réelle
```

ou lorsqu'**aucun Ground Truth n'est trouvé** pour la prédiction.

### False Negative --- FN

Un Ground Truth est classé **FN** lorsqu'il n'a été associé à aucune
prédiction après le processus de matching.

Il correspond donc à un objet réel manqué par le modèle.

------------------------------------------------------------------------

# 6. Filtrage des classes

Avant l'évaluation, seules les six classes étudiées sont conservées :

``` text
person
bicycle
car
bus
cat
dog
```

Les prédictions appartenant à d'autres classes ainsi que les Ground
Truth correspondants à des classes non étudiées sont ignorés.

Cette règle est appliquée de manière identique à YOLOv5 et YOLOv8.

------------------------------------------------------------------------

# 7. Métriques d'évaluation

Les métriques calculées sont :

-   Precision ;
-   Recall ;
-   F1-score ;
-   AP par classe ;
-   mAP@0.50 ;
-   mAP@0.50:0.95.

Les métriques sont calculées à partir des résultats complets du matching
et des prédictions associées.

## 7.1 Precision

La précision est définie par :

\[ Precision = `\frac{TP}{TP + FP}`{=tex} \]

où :

``` text
FP = FP_NO_MATCH + FP_LOCALIZATION + CONFUSION
```

Elle mesure la proportion des prédictions positives qui sont correctes.

## 7.2 Recall

Le rappel est défini par :

\[ Recall = `\frac{TP}{TP + FN}`{=tex} \]

Il mesure la proportion des objets Ground Truth correctement détectés.

## 7.3 F1-score

Le F1-score est la moyenne harmonique de la Precision et du Recall :

\[ F1 = 2 `\times `{=tex}`\frac{Precision \times Recall}`{=tex}
{Precision + Recall} \]

Il fournit une mesure combinée de la précision et du rappel.

------------------------------------------------------------------------

# 8. AP et mAP

## 8.1 AP par classe

Pour chaque classe étudiée, l'Average Precision (AP) est calculée à
partir de la courbe **Precision-Recall**.

L'intégration utilise une interpolation à **101 points**, conformément à
la convention utilisée dans l'évaluation de type COCO/Ultralytics.

L'AP est calculée séparément pour chaque classe disposant d'au moins un
Ground Truth dans le jeu évalué.

Une classe ne possédant aucun Ground Truth dans le sous-ensemble
considéré n'est pas incluse dans la moyenne globale.

## 8.2 mAP@0.50

Le `mAP@0.50` correspond à la moyenne des AP obtenues avec un seuil IoU
de `0.50`.

La moyenne est effectuée uniquement sur les classes possédant au moins
un Ground Truth dans le jeu évalué.

## 8.3 mAP@0.50:0.95

Le `mAP@0.50:0.95` correspond à la moyenne des AP calculées sur les dix
seuils IoU suivants :

``` text
0.50
0.55
0.60
0.65
0.70
0.75
0.80
0.85
0.90
0.95
```

Soit un pas de :

``` text
0.05
```

La moyenne finale est ensuite calculée sur ces dix seuils.

------------------------------------------------------------------------

# 9. Organisation expérimentale

L'expérimentation est organisée en deux niveaux.

## 9.1 Phase de développement et validation

Les **20 images de développement** sont utilisées pour construire et
valider le pipeline complet :

``` text
Images
   ↓
Inférence YOLOv5 / YOLOv8
   ↓
Prédictions
   ↓
Matching avec le Ground Truth
   ↓
Classification TP / FP / CONFUSION / FN
   ↓
Métriques
   ↓
Analyse et visualisation des erreurs
```

Cette phase permet notamment de vérifier que les scripts produisent des
résultats cohérents avant l'évaluation finale.

La comparaison YOLOv5/YOLOv8 sur ces 20 images permet également de
vérifier que le protocole est applicable de manière identique aux deux
modèles.

## 9.2 Phase d'évaluation finale

Une fois le protocole validé et figé, il est appliqué au jeu de **500
images de test**.

Les 500 images ne sont utilisées qu'à cette étape finale.

Elles servent à produire les résultats finaux de l'étude, notamment :

-   Precision ;
-   Recall ;
-   F1-score ;
-   AP par classe ;
-   mAP@0.50 ;
-   mAP@0.50:0.95 ;
-   statistiques d'erreurs ;
-   comparaison finale YOLOv5 / YOLOv8.

------------------------------------------------------------------------

# 10. Principe de reproductibilité

Les conditions suivantes doivent rester identiques entre YOLOv5 et
YOLOv8 :

1.  même dataset ;
2.  mêmes sous-ensembles d'images ;
3.  mêmes six classes étudiées ;
4.  même résolution d'entrée (`640 × 640`) ;
5.  même seuil de confiance (`0.25`) ;
6.  même règle de NMS par défaut ;
7.  même seuil IoU de matching (`0.50`) ;
8.  même stratégie de matching one-to-one ;
9.  même convention TP / FP / CONFUSION / FN ;
10. mêmes métriques ;
11. même méthode de calcul de l'AP et du mAP.

L'objectif est que toute différence observée entre les deux modèles
puisse être attribuée aux modèles eux-mêmes et non à une différence de
protocole.

------------------------------------------------------------------------

# 11. Gel du protocole expérimental

Le protocole est considéré comme **figé après validation sur le
sous-ensemble de développement de 20 images**.

Une fois cette validation effectuée, les paramètres et règles définis
dans ce document ne doivent plus être modifiés pour l'évaluation finale
sur les 500 images.

Toute modification du protocole après son gel n'est autorisée qu'en cas
de **découverte d'une erreur méthodologique avérée**.

Dans ce cas, la modification doit être documentée et le protocole
corrigé doit être réappliqué de manière cohérente aux évaluations
concernées.

Il est notamment interdit de modifier les paramètres uniquement pour
améliorer les résultats d'un modèle sur le jeu de test final.

------------------------------------------------------------------------

# 12. Résumé du protocole

  Élément                 Protocole retenu
  ----------------------- ---------------------------------------------
  Dataset                 Pascal VOC 2007
  Classes                 person, bicycle, car, bus, cat, dog
  Développement           20 images
  Fichier développement   `splits/trainval_dev_20.txt`
  Test final              500 images
  Fichier test            `splits/test_subset_500.txt`
  Modèle 1                YOLOv5s pré-entraîné
  Modèle 2                YOLOv8n pré-entraîné
  Fine-tuning             Aucun
  Résolution              640 × 640
  Confidence threshold    0.25
  NMS IoU                 valeur par défaut Ultralytics (\~0.45)
  Matching IoU            0.50
  Matching                confiance décroissante, one-to-one
  TP                      IoU ≥ 0.50 + même classe
  CONFUSION               IoU ≥ 0.50 + classe différente
  FP_LOCALIZATION         IoU \< 0.50 + même classe
  FP_NO_MATCH             IoU \< 0.50 + classe différente ou aucun GT
  FN                      GT non associé
  Precision               TP / (TP + FP)
  Recall                  TP / (TP + FN)
  F1                      moyenne harmonique Precision / Recall
  AP                      interpolation à 101 points
  mAP@0.50                moyenne des AP à IoU 0.50
  mAP@0.50:0.95           moyenne des AP à IoU 0.50--0.95, pas 0.05
  Évaluation finale       500 images, une seule fois
