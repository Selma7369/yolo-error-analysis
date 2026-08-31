from pathlib import Path
import pandas as pd

RESULTS_DIR = Path("results")
SPLIT = "test"
N_PER_TYPE = 5  # 5 erreurs x 4 types x 2 modèles = 40 lignes à examiner

ERROR_TYPES = ["FP_NO_MATCH", "FP_LOCALIZATION", "CONFUSION", "FN"]

rows = []

for model in ["yolov5", "yolov8"]:
    errors_path = RESULTS_DIR / model / SPLIT / "errors.csv"
    df = pd.read_csv(errors_path, dtype={"image_id": str})
    df = df[df["type_erreur"] != "TP"]

    for error_type in ERROR_TYPES:
        subset = df[df["type_erreur"] == error_type]
        n = min(N_PER_TYPE, len(subset))
        sample = subset.sample(n=n, random_state=42)

        for _, row in sample.iterrows():
            rows.append({
                "image_id": row["image_id"],
                "model": model,
                "split": SPLIT,
                "type_erreur": row["type_erreur"],
                "classe_reelle": row.get("classe_reelle", ""),
                "classe_predite": row.get("classe_predite", ""),
                "cause": "", 
            })

output = pd.DataFrame(rows)
output.to_csv("results/error_categorization.csv", index=False)

print(f"{len(output)} erreurs échantillonnées, réparties comme suit :")
print(output.groupby(["model", "type_erreur"]).size())
print("\nFichier prêt : results/error_categorization.csv")