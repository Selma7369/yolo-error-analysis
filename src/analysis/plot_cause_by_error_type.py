from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

INPUT_FILE = Path("results/error_categorization.csv")
OUTPUT_DIR = Path("results/analysis/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)
pivot = df.groupby(["type_erreur", "cause"]).size().unstack(fill_value=0)

fig, ax = plt.subplots(figsize=(10, 6))
pivot.plot(kind="bar", stacked=True, ax=ax)
ax.set_xlabel("Type d'erreur")
ax.set_ylabel("Nombre de cas")
ax.set_title("Causes des erreurs par type (échantillon de 40 erreurs, tous modèles)")
ax.legend(title="Cause", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.xticks(rotation=15)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "cause_by_error_type.png", dpi=300)
print("Figure sauvegardée.")