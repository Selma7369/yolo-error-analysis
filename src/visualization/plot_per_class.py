from pathlib import Path
import csv

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(".")

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "analysis"
    / "per_class_comparison.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "analysis"
    / "figures"
)


# ============================================================
# LECTURE
# ============================================================

def load_results():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_FILE}"
        )

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    return [
        row
        for row in rows
        if row["split"] == "test"
    ]


# ============================================================
# GRAPHIQUE
# ============================================================

def create_plot(rows):

    classes = [
        row["class_name"]
        for row in rows
    ]

    yolov5 = [
        float(
            row["yolov5_AP50_95"]
        ) * 100
        for row in rows
    ]

    yolov8 = [
        float(
            row["yolov8_AP50_95"]
        ) * 100
        for row in rows
    ]

    x = range(
        len(classes)
    )

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.bar(
        [
            i - width / 2
            for i in x
        ],
        yolov5,
        width,
        label="YOLOv5s"
    )

    ax.bar(
        [
            i + width / 2
            for i in x
        ],
        yolov8,
        width,
        label="YOLOv8n"
    )

    ax.set_title(
        "AP@0.50:0.95 par classe — TEST"
    )

    ax.set_ylabel(
        "AP@0.50:0.95 (%)"
    )

    ax.set_xticks(
        list(x)
    )

    ax.set_xticklabels(
        classes
    )

    ax.set_ylim(
        0,
        100
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR
        / "test_per_class_map.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_file

def main():

    print("=" * 70)

    print(
        "GRAPHIQUE mAP PAR CLASSE — TEST"
    )

    print("=" * 70)

    rows = load_results()

    output_file = create_plot(
        rows
    )

    print(
        "\nFigure générée :"
    )

    print(
        f"  {output_file}"
    )

    print(
        "\nGénération terminée."
    )


if __name__ == "__main__":
    main()