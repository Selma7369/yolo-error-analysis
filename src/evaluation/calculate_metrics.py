from pathlib import Path
import csv
import argparse


# ============================================================
# ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Calcul des métriques YOLOv5 / YOLOv8"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=["yolov5", "yolov8"],
        help="Modèle à évaluer"
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=["dev", "test"],
        help="Sous-ensemble à évaluer"
    )

    return parser.parse_args()


ARGS = parse_arguments()

MODEL_NAME = ARGS.model
SPLIT_NAME = ARGS.split


# ============================================================
# CONFIGURATION
# ============================================================

MATCHING_RESULTS_FILE = Path(
    f"results/{MODEL_NAME}/{SPLIT_NAME}/evaluation/"
    f"matching_results.csv"
)

METRICS_FILE = Path(
    f"results/{MODEL_NAME}/{SPLIT_NAME}/evaluation/"
    f"metrics_{SPLIT_NAME}.csv"
)


# ============================================================
# TYPES D'ÉVÉNEMENTS ATTENDUS
# ============================================================

EXPECTED_EVENT_TYPES = {
    "TP",
    "FP_NO_MATCH",
    "FP_LOCALIZATION",
    "CONFUSION",
    "FN",
}


# ============================================================
# LECTURE DU FICHIER DE MATCHING
# ============================================================

def load_matching_results():

    if not MATCHING_RESULTS_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : "
            f"{MATCHING_RESULTS_FILE}"
        )

    events = []

    with open(
        MATCHING_RESULTS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "image_id",
            "type_erreur",
        }

        missing_columns = (
            required_columns
            - set(reader.fieldnames or [])
        )

        if missing_columns:

            raise ValueError(
                "Colonnes manquantes dans "
                f"{MATCHING_RESULTS_FILE} : "
                f"{sorted(missing_columns)}"
            )

        for row in reader:

            event_type = row[
                "type_erreur"
            ]

            if event_type not in EXPECTED_EVENT_TYPES:

                raise ValueError(
                    f"Type d'événement inconnu : "
                    f"{event_type}"
                )

            events.append(row)

    return events


# ============================================================
# CALCUL DES MÉTRIQUES
# ============================================================

def calculate_metrics(events):

    tp = sum(
        1
        for event in events
        if event["type_erreur"] == "TP"
    )

    fp_no_match = sum(
        1
        for event in events
        if event["type_erreur"] == "FP_NO_MATCH"
    )

    fp_localization = sum(
        1
        for event in events
        if event["type_erreur"] == "FP_LOCALIZATION"
    )

    confusion = sum(
        1
        for event in events
        if event["type_erreur"] == "CONFUSION"
    )

    fn = sum(
        1
        for event in events
        if event["type_erreur"] == "FN"
    )

    # --------------------------------------------------------
    # Tous les faux positifs
    # --------------------------------------------------------

    fp = (
        fp_no_match
        + fp_localization
        + confusion
    )

    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    precision_denominator = (
        tp + fp
    )

    if precision_denominator > 0:

        precision = (
            tp
            / precision_denominator
        )

    else:

        precision = 0.0

    # --------------------------------------------------------
    # Recall
    # --------------------------------------------------------

    recall_denominator = (
        tp + fn
    )

    if recall_denominator > 0:

        recall = (
            tp
            / recall_denominator
        )

    else:

        recall = 0.0

    # --------------------------------------------------------
    # F1-score
    # --------------------------------------------------------

    if (
        precision + recall
        > 0
    ):

        f1 = (
            2
            * precision
            * recall
            / (
                precision
                + recall
            )
        )

    else:

        f1 = 0.0

    return {
        "total_events": len(events),
        "TP": tp,
        "FP_NO_MATCH": fp_no_match,
        "FP_LOCALIZATION": fp_localization,
        "CONFUSION": confusion,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# SAUVEGARDE DES MÉTRIQUES
# ============================================================

def save_metrics(metrics):

    METRICS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "total_events",
        "TP",
        "FP_NO_MATCH",
        "FP_LOCALIZATION",
        "CONFUSION",
        "FP",
        "FN",
        "precision",
        "recall",
        "f1",
    ]

    with open(
        METRICS_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerow(metrics)


# ============================================================
# AFFICHAGE
# ============================================================

def print_metrics(metrics):

    print("\n" + "=" * 70)
    print(
        f"MÉTRIQUES {MODEL_NAME} — "
        f"{SPLIT_NAME.upper()}"
    )
    print("=" * 70)

    print(
        f"\nNombre total d'événements : "
        f"{metrics['total_events']}"
    )

    print(
        "\nÉVÉNEMENTS"
    )

    print(
        f"TP                   : "
        f"{metrics['TP']}"
    )

    print(
        f"FP_NO_MATCH          : "
        f"{metrics['FP_NO_MATCH']}"
    )

    print(
        f"FP_LOCALIZATION      : "
        f"{metrics['FP_LOCALIZATION']}"
    )

    print(
        f"CONFUSION            : "
        f"{metrics['CONFUSION']}"
    )

    print(
        f"FP total             : "
        f"{metrics['FP']}"
    )

    print(
        f"FN                   : "
        f"{metrics['FN']}"
    )

    print(
        "\nMÉTRIQUES"
    )

    print(
        f"Precision            : "
        f"{metrics['precision']:.4f} "
        f"({metrics['precision'] * 100:.2f} %)"
    )

    print(
        f"Recall               : "
        f"{metrics['recall']:.4f} "
        f"({metrics['recall'] * 100:.2f} %)"
    )

    print(
        f"F1-score             : "
        f"{metrics['f1']:.4f} "
        f"({metrics['f1'] * 100:.2f} %)"
    )

    print("\n" + "=" * 70)

    print(
        "\nRésultats sauvegardés dans :"
    )

    print(
        f"  {METRICS_FILE}"
    )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print(
        f"CALCUL DES MÉTRIQUES "
        f"{MODEL_NAME} — {SPLIT_NAME.upper()}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Informations du protocole
    # --------------------------------------------------------

    print(
        f"\nModèle : {MODEL_NAME}"
    )

    print(
        f"Split : {SPLIT_NAME}"
    )

    # --------------------------------------------------------
    # Chargement
    # --------------------------------------------------------

    events = load_matching_results()

    print(
        f"\nFichier analysé : "
        f"{MATCHING_RESULTS_FILE}"
    )

    print(
        f"Nombre d'événements chargés : "
        f"{len(events)}"
    )

    # --------------------------------------------------------
    # Calcul
    # --------------------------------------------------------

    metrics = calculate_metrics(
        events
    )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    save_metrics(
        metrics
    )

    # --------------------------------------------------------
    # Affichage
    # --------------------------------------------------------

    print_metrics(
        metrics
    )


if __name__ == "__main__":
    main()