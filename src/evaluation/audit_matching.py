from pathlib import Path
import csv
from collections import Counter, defaultdict
import argparse

# ============================================================
# CONFIGURATION
# ============================================================

MATCHING_RESULTS_FILE = None

IOU_THRESHOLD = 0.50

EVENT_TYPES = {
    "TP",
    "FP_NO_MATCH",
    "FP_LOCALIZATION",
    "CONFUSION",
    "FN",
}


# ============================================================
# CHARGEMENT
# ============================================================

def load_events():

    if not MATCHING_RESULTS_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : "
            f"{MATCHING_RESULTS_FILE}"
        )

    with open(
        MATCHING_RESULTS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        events = list(reader)

    return events


# ============================================================
# CONVERSION
# ============================================================

def float_value(value):

    if value is None or value == "":
        return 0.0

    return float(value)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Auditer les résultats du matching YOLOv5 ou YOLOv8."
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=["yolov5", "yolov8"],
        help="Modèle à auditer : yolov5 ou yolov8"
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=["dev", "test"],
        help="Sous-ensemble à auditer"
    )

    return parser.parse_args()

# ============================================================
# AUDIT DES RÈGLES
# ============================================================

def audit_event(event, line_number):

    errors = []

    event_type = event["type_erreur"]

    real_class = event["classe_reelle"]
    predicted_class = event["classe_predite"]

    iou = float_value(event["IoU"])
    confidence = float_value(event["confiance"])

    # --------------------------------------------------------
    # Type inconnu
    # --------------------------------------------------------

    if event_type not in EVENT_TYPES:

        errors.append(
            f"Ligne {line_number}: "
            f"type inconnu = {event_type}"
        )

        return errors

    # --------------------------------------------------------
    # TP
    # --------------------------------------------------------

    if event_type == "TP":

        if real_class != predicted_class:

            errors.append(
                f"Ligne {line_number}: "
                f"TP avec classes différentes "
                f"({real_class} != {predicted_class})"
            )

        if iou < IOU_THRESHOLD:

            errors.append(
                f"Ligne {line_number}: "
                f"TP avec IoU < {IOU_THRESHOLD} "
                f"(IoU={iou:.4f})"
            )

    # --------------------------------------------------------
    # CONFUSION
    # --------------------------------------------------------

    elif event_type == "CONFUSION":

        if real_class == predicted_class:

            errors.append(
                f"Ligne {line_number}: "
                f"CONFUSION avec même classe "
                f"({real_class})"
            )

        if iou < IOU_THRESHOLD:

            errors.append(
                f"Ligne {line_number}: "
                f"CONFUSION avec IoU < "
                f"{IOU_THRESHOLD} "
                f"(IoU={iou:.4f})"
            )

    # --------------------------------------------------------
    # FP LOCALIZATION
    # --------------------------------------------------------

    elif event_type == "FP_LOCALIZATION":

        if real_class != predicted_class:

            errors.append(
                f"Ligne {line_number}: "
                f"FP_LOCALIZATION avec classes "
                f"différentes "
                f"({real_class} != {predicted_class})"
            )

        if iou >= IOU_THRESHOLD:

            errors.append(
                f"Ligne {line_number}: "
                f"FP_LOCALIZATION avec IoU >= "
                f"{IOU_THRESHOLD} "
                f"(IoU={iou:.4f})"
            )

    # --------------------------------------------------------
    # FN
    # --------------------------------------------------------

    elif event_type == "FN":

        if not real_class:

            errors.append(
                f"Ligne {line_number}: "
                f"FN sans classe réelle"
            )

        if predicted_class:

            errors.append(
                f"Ligne {line_number}: "
                f"FN avec classe prédite = "
                f"{predicted_class}"
            )

        if iou != 0:

            errors.append(
                f"Ligne {line_number}: "
                f"FN avec IoU != 0 "
                f"(IoU={iou})"
            )

        if confidence != 0:

            errors.append(
                f"Ligne {line_number}: "
                f"FN avec confiance != 0 "
                f"(confidence={confidence})"
            )

    # --------------------------------------------------------
    # FP_NO_MATCH
    # --------------------------------------------------------

    elif event_type == "FP_NO_MATCH":

        if not predicted_class:

            errors.append(
                f"Ligne {line_number}: "
                f"FP_NO_MATCH sans classe prédite"
            )

    return errors


# ============================================================
# COHÉRENCE PAR IMAGE
# ============================================================

def audit_per_image(events):

    by_image = defaultdict(list)

    for event in events:

        by_image[
            event["image_id"]
        ].append(event)

    errors = []

    for image_id, image_events in sorted(
        by_image.items()
    ):

        tp = 0
        fp = 0
        fn = 0

        for event in image_events:

            event_type = event["type_erreur"]

            if event_type == "TP":
                tp += 1

            elif event_type in {
                "FP_NO_MATCH",
                "FP_LOCALIZATION",
                "CONFUSION",
            }:
                fp += 1

            elif event_type == "FN":
                fn += 1

        # ----------------------------------------------------
        # Nombre de prédictions représentées
        # ----------------------------------------------------

        prediction_events = (
            tp + fp
        )

        # ----------------------------------------------------
        # Nombre de GT représentés
        # ----------------------------------------------------

        gt_events = (
            tp + fn
        )

        # ----------------------------------------------------
        # Une image sans événement est impossible ici puisqu'elle n'est pas présente dans le CSV.
        # ----------------------------------------------------

        if (
            prediction_events == 0
            and gt_events == 0
        ):

            errors.append(
                f"{image_id}: aucun événement"
            )

    return errors


# ============================================================
# DOUBLONS
# ============================================================

def audit_duplicates(events):

    keys = Counter()

    for event in events:

        key = (
            event["image_id"],
            event["type_erreur"],
            event["classe_reelle"],
            event["classe_predite"],
            event["confiance"],
            event["IoU"],

            # Bounding box Ground Truth
            event["gt_xmin"],
            event["gt_ymin"],
            event["gt_xmax"],
            event["gt_ymax"],

            # Bounding box Prediction
            event["pred_xmin"],
            event["pred_ymin"],
            event["pred_xmax"],
            event["pred_ymax"],
        )

        keys[key] += 1

    duplicates = [
        (key, count)
        for key, count in keys.items()
        if count > 1
    ]

    return duplicates


# ============================================================
# RAPPORT
# ============================================================

def main():

    global MATCHING_RESULTS_FILE

    args = parse_arguments()

    model_name = args.model
    split_name = args.split

    MATCHING_RESULTS_FILE = Path(
        f"results/{model_name}/{split_name}/"
        "evaluation/matching_results.csv"
    )

    print("=" * 70)
    print(
        f"AUDIT DU MATCHING {model_name} — "
        f"{split_name.upper()}"
    )
    print("=" * 70)

    print(
        f"\nModèle : {model_name}"
    )

    print(
        f"Split : {split_name}"
    )

    print(
        f"Fichier analysé : "
        f"{MATCHING_RESULTS_FILE}"
    )
    events = load_events()

    print(
        f"Nombre total d'événements : "
        f"{len(events)}"
    )

    # ========================================================
    # 1. TYPES
    # ========================================================

    counter = Counter(
        event["type_erreur"]
        for event in events
    )

    print("\n" + "-" * 70)
    print("1. RÉPARTITION DES ÉVÉNEMENTS")
    print("-" * 70)

    for event_type in [
        "TP",
        "FP_NO_MATCH",
        "FP_LOCALIZATION",
        "CONFUSION",
        "FN",
    ]:

        print(
            f"{event_type:<20} : "
            f"{counter[event_type]}"
        )

    # ========================================================
    # 2. IMAGES
    # ========================================================

    image_ids = sorted(
        {
            event["image_id"]
            for event in events
        }
    )

    print("\n" + "-" * 70)
    print("2. IMAGES")
    print("-" * 70)

    print(
        f"Images présentes dans matching_results.csv : "
        f"{len(image_ids)}"
    )

    print(
        "Images : "
        + ", ".join(image_ids)
    )

    # ========================================================
    # 3. VALIDATION DES RÈGLES
    # ========================================================

    print("\n" + "-" * 70)
    print("3. VALIDATION DES RÈGLES DE MATCHING")
    print("-" * 70)

    rule_errors = []

    for index, event in enumerate(
        events,
        start=2
    ):

        rule_errors.extend(
            audit_event(
                event,
                index
            )
        )

    if not rule_errors:

        print(
            "✓ Toutes les lignes respectent "
            "les règles de classification."
        )

    else:

        print(
            f"✗ {len(rule_errors)} problème(s) trouvé(s)."
        )

        for error in rule_errors:

            print(
                f"  - {error}"
            )

    # ========================================================
    # 4. COHÉRENCE PAR IMAGE
    # ========================================================

    print("\n" + "-" * 70)
    print("4. COHÉRENCE PAR IMAGE")
    print("-" * 70)

    per_image_errors = audit_per_image(
        events
    )

    if not per_image_errors:

        print(
            "✓ Toutes les images contiennent "
            "au moins un événement."
        )

    else:

        for error in per_image_errors:

            print(
                f"  - {error}"
            )

    # ========================================================
    # 5. DOUBLONS
    # ========================================================

    print("\n" + "-" * 70)
    print("5. DOUBLONS EXACTS")
    print("-" * 70)

    duplicates = audit_duplicates(
        events
    )

    if not duplicates:

        print(
            "✓ Aucun doublon exact détecté."
        )

    else:

        print(
            f"⚠ {len(duplicates)} doublon(s) détecté(s)."
        )

        for key, count in duplicates:

            print(
                f"  - {count}x : {key}"
            )

    # ========================================================
    # 6. RÉSUMÉ PAR IMAGE
    # ========================================================

    print("\n" + "-" * 70)
    print("6. RÉSUMÉ PAR IMAGE")
    print("-" * 70)

    by_image = defaultdict(Counter)

    for event in events:

        by_image[
            event["image_id"]
        ][
            event["type_erreur"]
        ] += 1

    for image_id in sorted(by_image):

        counts = by_image[
            image_id
        ]

        print(
            f"{image_id} : "
            f"TP={counts['TP']} | "
            f"FP={counts['FP_NO_MATCH']} | "
            f"FP_LOC={counts['FP_LOCALIZATION']} | "
            f"CONF={counts['CONFUSION']} | "
            f"FN={counts['FN']}"
        )

    # ========================================================
    # RÉSULTAT FINAL
    # ========================================================

    print("\n" + "=" * 70)
    print("CONCLUSION DE L'AUDIT")
    print("=" * 70)

    if not rule_errors and not per_image_errors:

        print(
            "\n✓ Le fichier matching_results.csv "
            "est cohérent avec les règles actuelles."
        )

    else:

        print(
            "\n⚠ Le fichier nécessite une vérification "
            "avant de calculer les métriques."
        )

    print()


if __name__ == "__main__":
    main()