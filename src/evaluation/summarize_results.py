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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "summary_results.csv"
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

        return rows[0]

def load_csv_rows(path):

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
# CONVERSION
# ============================================================

def to_float(value):

    return float(value)


def to_int(value):

    return int(value)


# ============================================================
# CONSTRUCTION DU RÉSUMÉ
# ============================================================

def build_summary():

    results = []

    for model in MODELS:

        for split in SPLITS:

            evaluation_dir = (
                PROJECT_ROOT
                / "results"
                / model
                / split
                / "evaluation"
            )

            metrics_file = (
                evaluation_dir
                / f"metrics_{split}.csv"
            )

            map_file = (
                evaluation_dir
                / f"map_{split}.csv"
            )

            # ------------------------------------------------
            # Chargement des métriques Precision / Recall / F1
            # ------------------------------------------------

            metrics = load_csv(
                metrics_file
            )

            # ------------------------------------------------
            # Chargement du fichier mAP
            # ------------------------------------------------

            map_results = load_csv_rows(
                map_file
            )

            # ------------------------------------------------
            # Recherche de la ligne globale "mAP"
            # ------------------------------------------------

            map_row = next(
                (
                    row
                    for row in map_results
                    if row["class_name"] == "mAP"
                ),
                None
            )

            if map_row is None:

                raise ValueError(
                    f"Ligne 'mAP' introuvable dans : "
                    f"{map_file}"
                )

            # ------------------------------------------------
            # Construction de la ligne de résumé
            # ------------------------------------------------

            results.append(
                {
                    "model": model,

                    "split": split,

                    "TP": to_int(
                        metrics["TP"]
                    ),

                    "FP_NO_MATCH": to_int(
                        metrics["FP_NO_MATCH"]
                    ),

                    "FP_LOCALIZATION": to_int(
                        metrics["FP_LOCALIZATION"]
                    ),

                    "CONFUSION": to_int(
                        metrics["CONFUSION"]
                    ),

                    "FP": to_int(
                        metrics["FP"]
                    ),

                    "FN": to_int(
                        metrics["FN"]
                    ),

                    "precision": to_float(
                        metrics["precision"]
                    ),

                    "recall": to_float(
                        metrics["recall"]
                    ),

                    "f1": to_float(
                        metrics["f1"]
                    ),

                    "mAP@0.50": to_float(
                        map_row["AP50"]
                    ),

                    "mAP@0.50:0.95": to_float(
                        map_row["AP50_95"]
                    ),
                }
            )

    return results


# ============================================================
# SAUVEGARDE
# ============================================================

def save_summary(results):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "model",
        "split",
        "TP",
        "FP_NO_MATCH",
        "FP_LOCALIZATION",
        "CONFUSION",
        "FP",
        "FN",
        "precision",
        "recall",
        "f1",
        "mAP@0.50",
        "mAP@0.50:0.95",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)


# ============================================================
# AFFICHAGE
# ============================================================

def print_summary(results):

    print("\n" + "=" * 100)
    print("RÉSUMÉ DES RÉSULTATS")
    print("=" * 100)

    print()

    header = (
        f"{'Modèle':<10}"
        f"{'Split':<8}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'mAP@0.50':>14}"
        f"{'mAP@0.50:0.95':>18}"
    )

    print(header)
    print("-" * len(header))

    for result in results:

        print(
            f"{result['model']:<10}"
            f"{result['split']:<8}"
            f"{result['precision'] * 100:>11.2f}%"
            f"{result['recall'] * 100:>11.2f}%"
            f"{result['f1'] * 100:>11.2f}%"
            f"{result['mAP@0.50'] * 100:>13.2f}%"
            f"{result['mAP@0.50:0.95'] * 100:>17.2f}%"
        )

    print("\n" + "=" * 100)

    print(
        "\nRésumé sauvegardé dans :"
    )

    print(
        f"  {OUTPUT_FILE}"
    )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print("SYNTHÈSE DES RÉSULTATS YOLOv5 / YOLOv8")
    print("=" * 70)

    results = build_summary()

    save_summary(
        results
    )

    print_summary(
        results
    )


if __name__ == "__main__":
    main()