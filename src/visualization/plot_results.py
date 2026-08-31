from pathlib import Path
import csv
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(".")
ANALYSIS_DIR = PROJECT_ROOT / "results" / "analysis"
FIGURES_DIR = ANALYSIS_DIR / "figures"

MODEL_COMPARISON_FILE = ANALYSIS_DIR / "model_comparison.csv"
ERROR_COMPARISON_FILE = ANALYSIS_DIR / "test_error_comparison.csv"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def make_metrics_plot(rows):
    test_rows = [r for r in rows if r["split"] == "test"]

    metrics = ["precision", "recall", "f1"]
    labels = ["Precision", "Recall", "F1-score"]

    yolov5 = [
        float(next(r for r in test_rows if r["metric"] == m)["yolov5"]) * 100
        for m in metrics
    ]
    yolov8 = [
        float(next(r for r in test_rows if r["metric"] == m)["yolov8"]) * 100
        for m in metrics
    ]

    x = range(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar([i - width / 2 for i in x], yolov5, width, label="YOLOv5s")
    ax.bar([i + width / 2 for i in x], yolov8, width, label="YOLOv8n")

    ax.set_title("Comparaison des métriques — TEST")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = FIGURES_DIR / "test_metrics_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return path


def make_map_plot(rows):
    test_rows = [r for r in rows if r["split"] == "test"]

    metrics = ["mAP@0.50", "mAP@0.50:0.95"]
    labels = ["mAP@0.50", "mAP@0.50:0.95"]

    yolov5 = [
        float(next(r for r in test_rows if r["metric"] == m)["yolov5"]) * 100
        for m in metrics
    ]
    yolov8 = [
        float(next(r for r in test_rows if r["metric"] == m)["yolov8"]) * 100
        for m in metrics
    ]

    x = range(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar([i - width / 2 for i in x], yolov5, width, label="YOLOv5s")
    ax.bar([i + width / 2 for i in x], yolov8, width, label="YOLOv8n")

    ax.set_title("Comparaison du mAP — TEST")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = FIGURES_DIR / "test_map_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return path


def make_errors_plot(rows):
    labels = [
        "FP_NO_MATCH",
        "FP_LOCALIZATION",
        "CONFUSION",
        "FN",
    ]

    yolov5 = [
        int(next(r for r in rows if r["event_type"] == label)["yolov5"])
        for label in labels
    ]
    yolov8 = [
        int(next(r for r in rows if r["event_type"] == label)["yolov8"])
        for label in labels
    ]

    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([i - width / 2 for i in x], yolov5, width, label="YOLOv5s")
    ax.bar([i + width / 2 for i in x], yolov8, width, label="YOLOv8n")

    ax.set_title("Comparaison des erreurs de matching — TEST")
    ax.set_ylabel("Nombre d'événements")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = FIGURES_DIR / "test_errors_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return path


def main():
    print("=" * 70)
    print("GÉNÉRATION DES FIGURES — YOLOv5 / YOLOv8")
    print("=" * 70)

    model_rows = load_csv(MODEL_COMPARISON_FILE)
    error_rows = load_csv(ERROR_COMPARISON_FILE)

    paths = [
        make_metrics_plot(model_rows),
        make_map_plot(model_rows),
        make_errors_plot(error_rows),
    ]

    print("\nFigures générées :")
    for path in paths:
        print(f"  {path}")

    print("\nGénération terminée.")


if __name__ == "__main__":
    main()
