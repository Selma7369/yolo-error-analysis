from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

INPUT_FILE = Path("results/error_categorization.csv")
OUTPUT_FILE = Path("results/analysis/figures/causes_erreurs_yolov5_vs_yolov8.png")

CAUSE_LABELS = {
    "occlusion": "Occlusion",
    "arriere_plan_complexe": "Arrière-plan complexe",
    "petit_objet": "Petit objet",
    "position_inhabituelle": "Position inhabituelle",
    "objets_similaires": "Objets similaires",
    "mauvaise_visibilite": "Mauvaise visibilité",
    "forte_densite": "Forte densité",
}

MODEL_LABELS = {"yolov5": "YOLOv5s", "yolov8": "YOLOv8n"}

df = pd.read_csv(INPUT_FILE)

counts = (
    df.groupby(["cause", "model"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["yolov5", "yolov8"], fill_value=0)
)

# Trier par nombre total d'erreurs décroissant, plus lisible
counts["total"] = counts["yolov5"] + counts["yolov8"]
counts = counts.sort_values("total", ascending=False).drop(columns="total")

labels = [CAUSE_LABELS.get(c, c) for c in counts.index]

fig, ax = plt.subplots(figsize=(9, 5.5))

x = range(len(labels))
width = 0.35

ax.bar([i - width / 2 for i in x], counts["yolov5"], width, label=MODEL_LABELS["yolov5"], color="#1f77b4")
ax.bar([i + width / 2 for i in x], counts["yolov8"], width, label=MODEL_LABELS["yolov8"], color="#ff7f0e")

ax.set_xticks(list(x))
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.set_ylabel("Nombre d'erreurs")
ax.set_title("Causes des erreurs — YOLOv5s vs YOLOv8n (échantillon de 40 erreurs, jeu de test)")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

fig.tight_layout()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_FILE, dpi=200)

print(f"Graphique sauvegardé : {OUTPUT_FILE}")