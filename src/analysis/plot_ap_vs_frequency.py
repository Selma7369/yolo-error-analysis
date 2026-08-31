from pathlib import Path
import matplotlib.pyplot as plt

OUTPUT_DIR = Path("results/analysis/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Données déjà établies dans le rapport (tableaux composition-test-set et map-par-classe)
CLASSES = ["person", "bicycle", "car", "bus", "cat", "dog"]
OBJECTS = [388, 145, 257, 165, 108, 134]
AP50_YOLOV5 = [81.10, 78.93, 79.43, 86.00, 62.78, 72.35]
AP50_YOLOV8 = [84.20, 79.89, 74.27, 83.30, 61.84, 71.44]

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(OBJECTS, AP50_YOLOV5, label="YOLOv5s", s=80)
ax.scatter(OBJECTS, AP50_YOLOV8, label="YOLOv8n", s=80, marker="^")

for i, cls in enumerate(CLASSES):
    ax.annotate(cls, (OBJECTS[i], AP50_YOLOV5[i]), textcoords="offset points", xytext=(6, 4))

ax.set_xlabel("Nombre d'objets annotés dans le jeu de test")
ax.set_ylabel("AP@0.50 (%)")
ax.set_title("AP@0.50 par classe en fonction du nombre d'objets annotés")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "ap_vs_frequency.png", dpi=300)
print("Figure sauvegardée.")