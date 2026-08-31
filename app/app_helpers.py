"""
Fonctions utilitaires pour l'interface Streamlit du projet TER
(comparaison YOLOv5s / YOLOv8n en détection d'objets).
"""

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# CONFIGURATION 
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

DATA_ROOT = BASE_DIR / "data" / "VOC2007"
IMAGES_DIR = {
    "dev": DATA_ROOT / "trainval" / "JPEGImages",
    "test": DATA_ROOT / "test" / "JPEGImages",
}

STUDIED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}

ERROR_COLORS = {
    "TP": "#2ecc71",              
    "FP_NO_MATCH": "#e74c3c",      
    "FP_LOCALIZATION": "#e67e22",  
    "CONFUSION": "#9b59b6",        
    "FN": "#3498db",               
}

MODEL_LABELS = {
    "yolov5": "YOLOv5s",
    "yolov8": "YOLOv8n",
}


# ============================================================
# CHARGEMENT DES DONNÉES (CSV) — avec cache Streamlit
# ============================================================

import streamlit as st


@st.cache_data
def load_matching_results(model: str, split: str) -> pd.DataFrame:
    """Charge matching_results.csv (TOUS les événements, TP compris)."""
    path = RESULTS_DIR / model / split / "evaluation" / "matching_results.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"image_id": str})


@st.cache_data
def load_errors(model: str, split: str) -> pd.DataFrame:
    """Charge errors.csv (événements des images contenant au moins une erreur)."""
    path = RESULTS_DIR / model / split / "errors.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"image_id": str})


@st.cache_data
def load_summary_results() -> pd.DataFrame:
    """Charge le tableau récapitulatif Precision/Recall/F1/mAP des 4 configurations."""
    path = RESULTS_DIR / "summary_results.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_map_by_class(model: str, split: str) -> pd.DataFrame:
    """Charge map_dev.csv / map_test.csv (AP par classe)."""
    filename = f"map_{split}.csv"
    path = RESULTS_DIR / model / split / "evaluation" / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def get_error_type_counts(model: str, split: str) -> dict:
    """Compte les événements par type (TP/FP_NO_MATCH/FP_LOCALIZATION/CONFUSION/FN)."""
    df = load_matching_results(model, split)
    if df.empty:
        return {}
    return df["type_erreur"].value_counts().to_dict()


def get_error_image_ids(model: str, split: str) -> list:
    """Liste des image_id contenant au moins une erreur."""
    df = load_errors(model, split)
    if df.empty:
        return []
    return sorted(df["image_id"].unique().tolist())


# ============================================================
# CHARGEMENT & DESSIN D'IMAGES
# ============================================================

def load_source_image(image_id: str, split: str) -> Image.Image | None:
    """Charge l'image JPEG source à partir de son ID."""
    folder = IMAGES_DIR.get(split, IMAGES_DIR["dev"])
    path = folder / f"{image_id}.jpg"
    if not path.exists():
        return None
    return Image.open(path).convert("RGB")


def draw_box(draw: ImageDraw.ImageDraw, box, color, label=None):
    """Dessine une bounding box + label court (ex: GT01, P02) sur une image PIL."""
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    if label:
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle(
            [text_bbox[0], text_bbox[1] - 2, text_bbox[2] + 4, text_bbox[3] + 2],
            fill=color,
        )
        draw.text((x1 + 2, y1 - 2), label, fill="white", font=font)


def build_annotations(events_df: pd.DataFrame, image_id: str):
    """
    Construit deux listes (Ground Truth, Predictions) avec des IDs courts
    partagés (GT01, GT02... / P01, P02...) et les liens de correspondance
    entre les deux, pour un affichage cohérent image <-> listes.
    """
    rows = events_df[events_df["image_id"] == image_id]

    gt_items = []
    gt_box_to_id = {}

    # Passe 1 — Ground Truth réels (TP, CONFUSION, FN uniquement, on ignore les GT "les plus proches" mentionnés sur des lignes FP)
    for _, row in rows.iterrows():
        status = row["type_erreur"]
        if status in ("TP", "CONFUSION", "FN") and pd.notna(row.get("gt_xmin")):
            box = (row["gt_xmin"], row["gt_ymin"], row["gt_xmax"], row["gt_ymax"])
            if box not in gt_box_to_id:
                gt_id = f"GT{len(gt_items) + 1:02d}"
                gt_box_to_id[box] = gt_id
                gt_items.append(
                    {
                        "id": gt_id,
                        "class": row["classe_reelle"],
                        "status": status,
                        "box": box,
                        "matched_pred_id": None,
                        "iou": row.get("IoU"),
                    }
                )

    # Passe 2 — Predictions (une entrée par ligne ayant une boîte prédite), triées par confiance décroissante
    pred_items = []
    pred_box_to_id = {}
    pred_rows = rows[rows["pred_xmin"].notna()].sort_values(
        "confiance", ascending=False
    )
    for _, row in pred_rows.iterrows():
        box = (row["pred_xmin"], row["pred_ymin"], row["pred_xmax"], row["pred_ymax"])
        pred_id = f"P{len(pred_items) + 1:02d}"
        pred_box_to_id[box] = pred_id
        pred_items.append(
            {
                "id": pred_id,
                "class": row["classe_predite"],
                "status": row["type_erreur"],
                "box": box,
                "conf": row.get("confiance"),
                "iou": row.get("IoU"),
                "matched_gt_id": None,
            }
        )

    # Passe 3 — Lier GT <-> Prediction pour les TP / CONFUSION
    for _, row in rows.iterrows():
        if row["type_erreur"] in ("TP", "CONFUSION") and pd.notna(
            row.get("gt_xmin")
        ) and pd.notna(row.get("pred_xmin")):
            gt_box = (row["gt_xmin"], row["gt_ymin"], row["gt_xmax"], row["gt_ymax"])
            pred_box = (
                row["pred_xmin"],
                row["pred_ymin"],
                row["pred_xmax"],
                row["pred_ymax"],
            )
            gt_id = gt_box_to_id.get(gt_box)
            pred_id = pred_box_to_id.get(pred_box)
            if gt_id and pred_id:
                for item in gt_items:
                    if item["id"] == gt_id:
                        item["matched_pred_id"] = pred_id
                for item in pred_items:
                    if item["id"] == pred_id:
                        item["matched_gt_id"] = gt_id

    return gt_items, pred_items


def render_ground_truth_image(image_id: str, split: str, gt_items: list) -> Image.Image:
    """Dessine l'image Ground Truth avec des labels courts (GT01, GT02...)."""
    image = load_source_image(image_id, split)
    if image is None:
        image = Image.new("RGB", (640, 480), color="black")
    draw = ImageDraw.Draw(image)

    for item in gt_items:
        color = ERROR_COLORS.get(item["status"], "#ffffff")
        draw_box(draw, item["box"], color, item["id"])

    return image


def render_prediction_image(image_id: str, split: str, pred_items: list) -> Image.Image:
    """Dessine l'image Predictions avec des labels courts (P01, P02...)."""
    image = load_source_image(image_id, split)
    if image is None:
        image = Image.new("RGB", (640, 480), color="black")
    draw = ImageDraw.Draw(image)

    for item in pred_items:
        color = ERROR_COLORS.get(item["status"], "#ffffff")
        draw_box(draw, item["box"], color, item["id"])

    return image