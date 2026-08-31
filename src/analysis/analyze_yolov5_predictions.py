from pathlib import Path
import csv
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

PREDICTIONS_FILE = Path(
    "results/yolov5/predictions/predictions.csv"
)

STUDIED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}


# ============================================================
# LECTURE DES PRÉDICTIONS
# ============================================================

def load_predictions():

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {PREDICTIONS_FILE}"
        )

    with open(
        PREDICTIONS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        rows = list(reader)

    return rows


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print("ANALYSE DES PRÉDICTIONS YOLOv5")
    print("=" * 70)

    rows = load_predictions()

    print(
        f"\nNombre total de prédictions : "
        f"{len(rows)}"
    )

    # --------------------------------------------------------
    # Classes prédites
    # --------------------------------------------------------

    class_counter = Counter(
        row["class_name"]
        for row in rows
    )

    print(
        "\nClasses prédites :"
    )

    for class_name, count in sorted(
        class_counter.items()
    ):

        print(
            f"{class_name:<15} : {count:4d}"
        )

    # --------------------------------------------------------
    # Classes étudiées
    # --------------------------------------------------------

    studied_rows = [
        row
        for row in rows
        if row["class_name"]
        in STUDIED_CLASSES
    ]

    ignored_rows = [
        row
        for row in rows
        if row["class_name"]
        not in STUDIED_CLASSES
    ]

    print(
        "\n" + "=" * 70
    )

    print(
        "PÉRIMÈTRE DE L'ÉTUDE"
    )

    print(
        "=" * 70
    )

    print(
        f"\nPrédictions appartenant "
        f"aux 6 classes étudiées : "
        f"{len(studied_rows)}"
    )

    print(
        f"Prédictions hors étude : "
        f"{len(ignored_rows)}"
    )

    # --------------------------------------------------------
    # Distribution des 6 classes
    # --------------------------------------------------------

    studied_counter = Counter(
        row["class_name"]
        for row in studied_rows
    )

    print(
        "\nPrédictions des 6 classes étudiées :"
    )

    for class_name in sorted(
        STUDIED_CLASSES
    ):

        print(
            f"{class_name:<15} : "
            f"{studied_counter[class_name]:4d}"
        )

    # --------------------------------------------------------
    # Confiance
    # --------------------------------------------------------

    confidences = [
        float(row["confidence"])
        for row in studied_rows
    ]

    if confidences:

        print(
            "\nConfiance des prédictions "
            "des 6 classes :"
        )

        print(
            f"Minimum : {min(confidences):.4f}"
        )

        print(
            f"Maximum : {max(confidences):.4f}"
        )

        print(
            f"Moyenne : "
            f"{sum(confidences) / len(confidences):.4f}"
        )

    # --------------------------------------------------------
    # Vérification du seuil
    # --------------------------------------------------------

    below_threshold = [
        row
        for row in rows
        if float(row["confidence"]) < 0.25
    ]

    print(
        "\nVérification du seuil de confiance :"
    )

    print(
        f"Prédictions < 0.25 : "
        f"{len(below_threshold)}"
    )

    if not below_threshold:

        print(
            "[OK] Toutes les prédictions "
            "respectent le seuil de 0.25"
        )

    else:

        print(
            "[ATTENTION] Des prédictions "
            "sont sous le seuil"
        )

    # --------------------------------------------------------
    # Vérification des images
    # --------------------------------------------------------

    image_ids = {
        row["image_id"]
        for row in rows
    }

    print(
        "\nImages ayant au moins une prédiction : "
        f"{len(image_ids)}"
    )

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "RÉSUMÉ"
    )

    print(
        "=" * 70
    )

    print(
        f"\nImages traitées : 20"
    )

    print(
        f"Prédictions totales : {len(rows)}"
    )

    print(
        f"Prédictions étudiées : "
        f"{len(studied_rows)}"
    )

    print(
        f"Prédictions ignorées : "
        f"{len(ignored_rows)}"
    )

    print(
        "\nAnalyse terminée."
    )


if __name__ == "__main__":
    main()