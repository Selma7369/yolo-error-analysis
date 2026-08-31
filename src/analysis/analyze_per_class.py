from pathlib import Path
import csv


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(".")

MODELS = [
    "yolov5",
    "yolov8",
]

SPLITS = [
    "dev",
    "test",
]

CLASSES = [
    "bicycle",
    "bus",
    "car",
    "cat",
    "dog",
    "person",
]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "analysis"
)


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
# CHARGEMENT DU mAP PAR CLASSE
# ============================================================

def load_map_results(model, split):

    path = (
        PROJECT_ROOT
        / "results"
        / model
        / split
        / "evaluation"
        / f"map_{split}.csv"
    )

    rows = load_csv(path)

    required_columns = {
        "class_name",
        "AP50",
        "AP50_95",
    }

    missing = (
        required_columns
        - set(rows[0].keys())
    )

    if missing:

        raise ValueError(
            f"Colonnes manquantes dans {path} : "
            f"{sorted(missing)}"
        )

    return rows


# ============================================================
# CONSTRUCTION DE LA COMPARAISON
# ============================================================

def build_comparison():

    results = []

    for split in SPLITS:

        data = {}

        for model in MODELS:

            rows = load_map_results(
                model,
                split
            )

            data[model] = {}

            for row in rows:

                class_name = row[
                    "class_name"
                ]

                if class_name == "mAP":
                    continue

                ap50 = (
                    float(row["AP50"])
                    if row["AP50"]
                    else None
                )

                ap50_95 = (
                    float(row["AP50_95"])
                    if row["AP50_95"]
                    else None
                )

                data[model][class_name] = {
                    "AP50": ap50,
                    "AP50_95": ap50_95,
                }

        for class_name in CLASSES:

            yolov5 = data[
                "yolov5"
            ].get(class_name, {})

            yolov8 = data[
                "yolov8"
            ].get(class_name, {})

            ap50_v5 = yolov5.get(
                "AP50"
            )

            ap50_v8 = yolov8.get(
                "AP50"
            )

            ap50_95_v5 = yolov5.get(
                "AP50_95"
            )

            ap50_95_v8 = yolov8.get(
                "AP50_95"
            )

            difference_ap50 = None
            difference_ap50_95 = None

            if (
                ap50_v5 is not None
                and ap50_v8 is not None
            ):

                difference_ap50 = (
                    ap50_v8
                    - ap50_v5
                )

            if (
                ap50_95_v5 is not None
                and ap50_95_v8 is not None
            ):

                difference_ap50_95 = (
                    ap50_95_v8
                    - ap50_95_v5
                )

            results.append(
                {
                    "split": split,
                    "class_name": class_name,
                    "yolov5_AP50": ap50_v5,
                    "yolov8_AP50": ap50_v8,
                    "difference_AP50":
                        difference_ap50,
                    "yolov5_AP50_95":
                        ap50_95_v5,
                    "yolov8_AP50_95":
                        ap50_95_v8,
                    "difference_AP50_95":
                        difference_ap50_95,
                }
            )

    return results


# ============================================================
# SAUVEGARDE
# ============================================================

def save_results(rows):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR
        / "per_class_comparison.csv"
    )

    fieldnames = [
        "split",
        "class_name",
        "yolov5_AP50",
        "yolov8_AP50",
        "difference_AP50",
        "yolov5_AP50_95",
        "yolov8_AP50_95",
        "difference_AP50_95",
    ]

    with open(
        output_file,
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

    return output_file


# ============================================================
# AFFICHAGE
# ============================================================

def format_score(value):

    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def format_difference(value):

    if value is None:
        return "N/A"

    return f"{value * 100:+.2f} pts"


def print_results(rows):

    for split in SPLITS:

        print("\n" + "=" * 95)

        print(
            f"ANALYSE PAR CLASSE — "
            f"{split.upper()}"
        )

        print("=" * 95)

        print(
            f"{'Classe':<12}"
            f"{'YOLOv5 AP50':>15}"
            f"{'YOLOv8 AP50':>15}"
            f"{'Δ AP50':>15}"
            f"{'YOLOv5 AP50:95':>18}"
            f"{'YOLOv8 AP50:95':>18}"
            f"{'Δ AP50:95':>15}"
        )

        print("-" * 108)

        split_rows = [
            row
            for row in rows
            if row["split"] == split
        ]

        for row in split_rows:

            print(
                f"{row['class_name']:<12}"
                f"{format_score(row['yolov5_AP50']):>15}"
                f"{format_score(row['yolov8_AP50']):>15}"
                f"{format_difference(row['difference_AP50']):>15}"
                f"{format_score(row['yolov5_AP50_95']):>18}"
                f"{format_score(row['yolov8_AP50_95']):>18}"
                f"{format_difference(row['difference_AP50_95']):>15}"
            )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)

    print(
        "ANALYSE DES PERFORMANCES PAR CLASSE"
    )

    print("=" * 70)

    results = build_comparison()

    output_file = save_results(
        results
    )

    print_results(
        results
    )

    print("\n" + "=" * 95)

    print(
        "\nRésultats sauvegardés dans :"
    )

    print(
        f"  {output_file}"
    )

    print(
        "\nAnalyse par classe terminée."
    )


if __name__ == "__main__":
    main()