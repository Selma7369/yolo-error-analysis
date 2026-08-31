from pathlib import Path
import csv


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(".")

SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "summary_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "analysis"
)

MODELS = [
    "yolov5",
    "yolov8",
]

TEST_SPLIT = "test"

EVENT_TYPES = [
    "TP",
    "FP_NO_MATCH",
    "FP_LOCALIZATION",
    "CONFUSION",
    "FN",
]


# ============================================================
# LECTURE CSV
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        rows = list(reader)

        if not rows:
            raise ValueError(
                f"Fichier CSV vide : {path}"
            )

        return rows


# ============================================================
# LECTURE DU RÉSUMÉ GLOBAL
# ============================================================

def load_summary():

    rows = load_csv(
        SUMMARY_FILE
    )

    required_columns = {
        "model",
        "split",
        "precision",
        "recall",
        "f1",
        "mAP@0.50",
        "mAP@0.50:0.95",
    }

    missing = (
        required_columns
        - set(rows[0].keys())
    )

    if missing:
        raise ValueError(
            "Colonnes manquantes dans "
            f"{SUMMARY_FILE} : {sorted(missing)}"
        )

    return rows


# ============================================================
# COMPARAISON DES MÉTRIQUES
# ============================================================

def build_model_comparison(summary_rows):

    dev = {}
    test = {}

    for row in summary_rows:

        model = row["model"]
        split = row["split"]

        data = {
            "precision": float(
                row["precision"]
            ),
            "recall": float(
                row["recall"]
            ),
            "f1": float(
                row["f1"]
            ),
            "mAP@0.50": float(
                row["mAP@0.50"]
            ),
            "mAP@0.50:0.95": float(
                row["mAP@0.50:0.95"]
            ),
        }

        if split == "dev":
            dev[model] = data

        elif split == "test":
            test[model] = data

    for model in MODELS:

        if model not in dev:
            raise ValueError(
                f"Résultats DEV absents pour {model}"
            )

        if model not in test:
            raise ValueError(
                f"Résultats TEST absents pour {model}"
            )

    rows = []

    metrics = [
        "precision",
        "recall",
        "f1",
        "mAP@0.50",
        "mAP@0.50:0.95",
    ]

    for split_name, data in [
        ("dev", dev),
        ("test", test),
    ]:

        for metric in metrics:

            yolov5_value = data["yolov5"][metric]
            yolov8_value = data["yolov8"][metric]

            difference = (
                yolov8_value
                - yolov5_value
            )

            rows.append(
                {
                    "split": split_name,
                    "metric": metric,
                    "yolov5": yolov5_value,
                    "yolov8": yolov8_value,
                    "difference_yolov8_minus_yolov5":
                        difference,
                    "difference_points":
                        difference * 100,
                }
            )

    return rows


# ============================================================
# LECTURE DES MATCHINGS TEST
# ============================================================

def load_test_matching(model):

    path = (
        PROJECT_ROOT
        / "results"
        / model
        / TEST_SPLIT
        / "evaluation"
        / "matching_results.csv"
    )

    return load_csv(path)


# ============================================================
# COMPARAISON DES ERREURS
# ============================================================

def count_events(rows):

    counts = {
        event_type: 0
        for event_type in EVENT_TYPES
    }

    for row in rows:

        event_type = row[
            "type_erreur"
        ]

        if event_type not in counts:

            raise ValueError(
                f"Type d'événement inconnu : "
                f"{event_type}"
            )

        counts[event_type] += 1

    return counts


def build_error_comparison():

    yolov5_rows = load_test_matching(
        "yolov5"
    )

    yolov8_rows = load_test_matching(
        "yolov8"
    )

    yolov5_counts = count_events(
        yolov5_rows
    )

    yolov8_counts = count_events(
        yolov8_rows
    )

    rows = []

    for event_type in EVENT_TYPES:

        v5 = yolov5_counts[event_type]
        v8 = yolov8_counts[event_type]

        rows.append(
            {
                "event_type": event_type,
                "yolov5": v5,
                "yolov8": v8,
                "difference_yolov8_minus_yolov5":
                    v8 - v5,
            }
        )

    return rows


# ============================================================
# SAUVEGARDE
# ============================================================

def save_csv(path, rows, fieldnames):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# AFFICHAGE DES MÉTRIQUES
# ============================================================

def print_model_comparison(rows):

    print("\n" + "=" * 90)
    print("COMPARAISON YOLOv5 / YOLOv8")
    print("=" * 90)

    for split in ["dev", "test"]:

        print(
            f"\n--- {split.upper()} ---"
        )

        split_rows = [
            row
            for row in rows
            if row["split"] == split
        ]

        for row in split_rows:

            difference = row[
                "difference_points"
            ]

            sign = "+" if difference > 0 else ""

            print(
                f"{row['metric']:<18}"
                f"YOLOv5 = "
                f"{row['yolov5'] * 100:7.2f}% | "
                f"YOLOv8 = "
                f"{row['yolov8'] * 100:7.2f}% | "
                f"Δ = "
                f"{sign}{difference:7.2f} points"
            )


# ============================================================
# AFFICHAGE DES ERREURS
# ============================================================

def print_error_comparison(rows):

    print("\n" + "=" * 90)
    print("COMPARAISON DES ERREURS — TEST")
    print("=" * 90)

    print()

    print(
        f"{'Type':<20}"
        f"{'YOLOv5':>12}"
        f"{'YOLOv8':>12}"
        f"{'Différence':>16}"
    )

    print("-" * 60)

    for row in rows:

        difference = row[
            "difference_yolov8_minus_yolov5"
        ]

        sign = "+" if difference > 0 else ""

        print(
            f"{row['event_type']:<20}"
            f"{row['yolov5']:>12}"
            f"{row['yolov8']:>12}"
            f"{sign}{difference:>15}"
        )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print(
        "ANALYSE COMPARATIVE YOLOv5 / YOLOv8"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Métriques globales
    # --------------------------------------------------------

    summary_rows = load_summary()

    model_comparison = (
        build_model_comparison(
            summary_rows
        )
    )

    # --------------------------------------------------------
    # Erreurs TEST
    # --------------------------------------------------------

    error_comparison = (
        build_error_comparison()
    )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    model_comparison_file = (
        OUTPUT_DIR
        / "model_comparison.csv"
    )

    error_comparison_file = (
        OUTPUT_DIR
        / "test_error_comparison.csv"
    )

    save_csv(
        model_comparison_file,
        model_comparison,
        [
            "split",
            "metric",
            "yolov5",
            "yolov8",
            "difference_yolov8_minus_yolov5",
            "difference_points",
        ],
    )

    save_csv(
        error_comparison_file,
        error_comparison,
        [
            "event_type",
            "yolov5",
            "yolov8",
            "difference_yolov8_minus_yolov5",
        ],
    )

    # --------------------------------------------------------
    # Affichage
    # --------------------------------------------------------

    print_model_comparison(
        model_comparison
    )

    print_error_comparison(
        error_comparison
    )

    print("\n" + "=" * 90)

    print(
        "\nRésultats sauvegardés dans :"
    )

    print(
        f"  {model_comparison_file}"
    )

    print(
        f"  {error_comparison_file}"
    )

    print(
        "\nAnalyse terminée."
    )


if __name__ == "__main__":
    main()