from pathlib import Path
import csv
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np

from PIL import Image, ImageDraw, ImageFont, ImageFilter

import argparse

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT = Path("data/VOC2007")

# ============================================================
# MODÈLE
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Visualisation des erreurs YOLOv5 / YOLOv8"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=["yolov5", "yolov8"],
        help="Modèle à visualiser"
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=["dev", "test"],
        help="Sous-ensemble à visualiser"
    )

    return parser.parse_args()


# ============================================================
# CHEMINS DÉPENDANT DU MODÈLE
# ============================================================

ARGS = parse_arguments()

MODEL_NAME = ARGS.model
SPLIT = ARGS.split

if SPLIT == "dev":
    DATA_ROOT = DATASET_ROOT / "trainval"
else:
    DATA_ROOT = DATASET_ROOT / "test"

PREDICTIONS_FILE = Path(
    f"results/{MODEL_NAME}/{SPLIT}/predictions/predictions.csv"
)

ERRORS_FILE = Path(
    f"results/{MODEL_NAME}/{SPLIT}/errors.csv"
)

OUTPUT_DIR = Path(
    f"outputs/{MODEL_NAME}/{SPLIT}/error_visualization"
)

STUDIED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}

IOU_THRESHOLD = 0.50

COLORS = {
    "TP": (0, 190, 70),                 
    "FP_NO_MATCH": (230, 55, 55),      
    "FP_LOCALIZATION": (245, 145, 35), 
    "CONFUSION": (205, 60, 205),       
    "FN": (40, 125, 220),              
}

BG_COLOR = (15, 17, 21)
CARD_COLOR = (25, 28, 34)
CARD_COLOR_2 = (30, 33, 40)
HEADER_COLOR = (34, 38, 46)
BORDER_COLOR = (55, 60, 70)

TEXT_PRIMARY = (240, 243, 247)
TEXT_SECONDARY = (165, 172, 183)
TEXT_MUTED = (115, 122, 135)

def load_font(size, bold=False):

    possible_fonts = []

    if bold:
        possible_fonts = [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
    else:
        possible_fonts = [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]

    for font_path in possible_fonts:

        path = Path(font_path)

        if path.exists():

            return ImageFont.truetype(
                str(path),
                size
            )

    return ImageFont.load_default()


# ============================================================
# GROUND TRUTH
# ============================================================

def load_ground_truth(image_id):

    xml_path = (
        DATA_ROOT
        / "Annotations"
        / f"{image_id}.xml"
    )

    tree = ET.parse(xml_path)
    root = tree.getroot()

    objects = []

    for obj in root.findall("object"):

        name_element = obj.find("name")
        bbox_element = obj.find("bndbox")

        if (
            name_element is None
            or bbox_element is None
        ):
            continue

        class_name = name_element.text.strip()

        if class_name not in STUDIED_CLASSES:
            continue

        objects.append({
            "class_name": class_name,
            "xmin": float(
                bbox_element.find("xmin").text
            ),
            "ymin": float(
                bbox_element.find("ymin").text
            ),
            "xmax": float(
                bbox_element.find("xmax").text
            ),
            "ymax": float(
                bbox_element.find("ymax").text
            ),
        })

    return objects


# ============================================================
# PREDICTIONS
# ============================================================

def load_predictions():

    predictions = defaultdict(list)

    with open(
        PREDICTIONS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            class_name = row["class_name"]

            if class_name not in STUDIED_CLASSES:
                continue

            image_id = row["image_id"]

            predictions[image_id].append({
                "class_name": class_name,
                "confidence": float(
                    row["confidence"]
                ),
                "xmin": float(row["xmin"]),
                "ymin": float(row["ymin"]),
                "xmax": float(row["xmax"]),
                "ymax": float(row["ymax"]),
            })

    return predictions


# ============================================================
# IoU
# ============================================================

def calculate_iou(box_a, box_b):

    x1 = max(
        box_a["xmin"],
        box_b["xmin"]
    )

    y1 = max(
        box_a["ymin"],
        box_b["ymin"]
    )

    x2 = min(
        box_a["xmax"],
        box_b["xmax"]
    )

    y2 = min(
        box_a["ymax"],
        box_b["ymax"]
    )

    width = max(
        0.0,
        x2 - x1
    )

    height = max(
        0.0,
        y2 - y1
    )

    intersection = width * height

    area_a = (
        max(
            0.0,
            box_a["xmax"] - box_a["xmin"]
        )
        *
        max(
            0.0,
            box_a["ymax"] - box_a["ymin"]
        )
    )

    area_b = (
        max(
            0.0,
            box_b["xmax"] - box_b["xmin"]
        )
        *
        max(
            0.0,
            box_b["ymax"] - box_b["ymin"]
        )
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# MATCHING
# ============================================================

def classify_image(
    ground_truths,
    predictions
):

    available_gt = set(
        range(len(ground_truths))
    )

    prediction_status = {}
    gt_status = {}

    prediction_order = sorted(
        range(len(predictions)),
        key=lambda i:
        predictions[i]["confidence"],
        reverse=True
    )

    matched_predictions = set()

    # --------------------------------------------------------
    # PHASE 1 : IoU >= 0.5
    # --------------------------------------------------------

    for prediction_index in prediction_order:

        if not available_gt:
            break

        prediction = predictions[
            prediction_index
        ]

        best_gt_index = None
        best_iou = 0.0

        for gt_index in available_gt:

            gt = ground_truths[
                gt_index
            ]

            iou = calculate_iou(
                prediction,
                gt
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is None
            or best_iou < IOU_THRESHOLD
        ):
            continue

        gt = ground_truths[
            best_gt_index
        ]

        available_gt.remove(
            best_gt_index
        )

        matched_predictions.add(
            prediction_index
        )

        if (
            prediction["class_name"]
            == gt["class_name"]
        ):

            prediction_status[
                prediction_index
            ] = {
                "type": "TP",
                "iou": best_iou,
                "gt_index": best_gt_index,
            }

            gt_status[
                best_gt_index
            ] = {
                "type": "TP",
                "iou": best_iou,
                "prediction_index":
                    prediction_index,
            }

        else:

            prediction_status[
                prediction_index
            ] = {
                "type": "CONFUSION",
                "iou": best_iou,
                "gt_index": best_gt_index,
            }

            gt_status[
                best_gt_index
            ] = {
                "type": "CONFUSION",
                "iou": best_iou,
                "prediction_index":
                    prediction_index,
            }

    # --------------------------------------------------------
    # PHASE 2 : prédictions non matchées
    # --------------------------------------------------------

    for prediction_index in prediction_order:

        if prediction_index in matched_predictions:
            continue

        prediction = predictions[
            prediction_index
        ]

        best_gt_index = None
        best_iou = 0.0

        for gt_index, gt in enumerate(
            ground_truths
        ):

            iou = calculate_iou(
                prediction,
                gt
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index is None:

            prediction_status[
                prediction_index
            ] = {
                "type": "FP_NO_MATCH",
                "iou": 0.0,
                "gt_index": None,
            }

            continue

        best_gt = ground_truths[
            best_gt_index
        ]

        if (
            prediction["class_name"]
            == best_gt["class_name"]
            and best_iou < IOU_THRESHOLD
        ):

            error_type = "FP_LOCALIZATION"

        else:

            error_type = "FP_NO_MATCH"

        prediction_status[
            prediction_index
        ] = {
            "type": error_type,
            "iou": best_iou,
            "gt_index": best_gt_index,
        }

    # --------------------------------------------------------
    # PHASE 3 : GT non matchés
    # --------------------------------------------------------

    for gt_index in available_gt:

        gt_status[
            gt_index
        ] = {
            "type": "FN",
            "iou": 0.0,
            "prediction_index": None,
        }

    return prediction_status, gt_status


# ============================================================
# OUTILS GRAPHIQUES
# ============================================================

def rounded_rectangle(
    draw,
    xy,
    radius,
    fill,
    outline=None,
    width=1
):

    draw.rounded_rectangle(
        xy,
        radius=radius,
        fill=fill,
        outline=outline,
        width=width
    )


def add_shadow(
    base,
    xy,
    radius=18,
    shadow_color=(0, 0, 0, 100),
    offset=(0, 6)
):

    x1, y1, x2, y2 = xy

    shadow = Image.new(
        "RGBA",
        base.size,
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(
        shadow
    )

    draw.rounded_rectangle(
        (
            x1 + offset[0],
            y1 + offset[1],
            x2 + offset[0],
            y2 + offset[1],
        ),
        radius=radius,
        fill=shadow_color
    )

    shadow = shadow.filter(
        ImageFilter.GaussianBlur(8)
    )

    base.alpha_composite(
        shadow
    )


def fit_image_without_crop(
    image,
    max_width,
    max_height
):

    width, height = image.size

    scale = min(
        max_width / width,
        max_height / height
    )

    new_width = max(
        1,
        int(width * scale)
    )

    new_height = max(
        1,
        int(height * scale)
    )

    return image.resize(
        (
            new_width,
            new_height
        ),
        Image.Resampling.LANCZOS
    )


# ============================================================
# DESSIN DES BOUNDING BOXES
# ============================================================

def draw_numbered_box(
    draw,
    box,
    color,
    label,
    scale_x,
    scale_y,
    offset_x,
    offset_y
):

    x1 = int(
        box["xmin"] * scale_x
        + offset_x
    )

    y1 = int(
        box["ymin"] * scale_y
        + offset_y
    )

    x2 = int(
        box["xmax"] * scale_x
        + offset_x
    )

    y2 = int(
        box["ymax"] * scale_y
        + offset_y
    )

    line_width = max(
        2,
        int(2 * min(scale_x, scale_y))
    )

    draw.rectangle(
        (
            x1,
            y1,
            x2,
            y2
        ),
        outline=color,
        width=line_width
    )

    font_size = max(
        12,
        int(
            min(
                18,
                16 * min(
                    scale_x,
                    scale_y
                )
            )
        )
    )

    font = load_font(
        font_size,
        bold=True
    )

    bbox = draw.textbbox(
        (0, 0),
        label,
        font=font
    )

    text_width = (
        bbox[2] - bbox[0]
    )

    text_height = (
        bbox[3] - bbox[1]
    )

    label_height = (
        text_height + 6
    )

    label_x = max(
        0,
        x1
    )

    label_y = y1

    if label_y < label_height:

        label_y = y1

    draw.rounded_rectangle(
        (
            label_x,
            label_y,
            label_x
            + text_width
            + 8,
            label_y
            + label_height
        ),
        radius=4,
        fill=color
    )

    draw.text(
        (
            label_x + 4,
            label_y + 2
        ),
        label,
        fill=(255, 255, 255),
        font=font
    )


# ============================================================
# CREATION D'UNE CARTE IMAGE
# ============================================================

def create_image_card(
    original,
    objects,
    statuses,
    prefix,
    title,
    max_width,
    max_height
):

    card_padding = 16

    card = Image.new(
        "RGBA",
        (
            max_width,
            max_height
        ),
        CARD_COLOR + (255,)
    )

    draw = ImageDraw.Draw(
        card
    )

    # --------------------------------------------------------
    # Titre dans l'espace réservé
    # --------------------------------------------------------

    title_height = 44

    title_font = load_font(
        16,
        bold=True
    )

    draw.text(
        (
            card_padding,
            13
        ),
        title,
        fill=TEXT_PRIMARY,
        font=title_font
    )

    # --------------------------------------------------------
    # Zone image
    # --------------------------------------------------------

    image_area_x = card_padding

    image_area_y = title_height

    image_area_width = (
        max_width
        - 2 * card_padding
    )

    image_area_height = (
        max_height
        - title_height
        - card_padding
    )

    fitted = fit_image_without_crop(
        original,
        image_area_width,
        image_area_height
    )

    image_x = (
        image_area_x
        + (
            image_area_width
            - fitted.width
        ) // 2
    )

    image_y = (
        image_area_y
        + (
            image_area_height
            - fitted.height
        ) // 2
    )

    draw.rounded_rectangle(
        (
            image_area_x,
            image_area_y,
            image_area_x
            + image_area_width,
            image_area_y
            + image_area_height
        ),
        radius=10,
        fill=(10, 12, 15)
    )

    card.alpha_composite(
        fitted.convert("RGBA"),
        (
            image_x,
            image_y
        )
    )

    # --------------------------------------------------------
    # Bounding boxes
    # --------------------------------------------------------

    scale_x = (
        fitted.width
        / original.width
    )

    scale_y = (
        fitted.height
        / original.height
    )

    card_draw = ImageDraw.Draw(
        card
    )

    for index, obj in enumerate(
        objects
    ):

        status = statuses.get(
            index
        )

        if status is None:
            continue

        error_type = status["type"]

        draw_numbered_box(
            card_draw,
            obj,
            COLORS[error_type],
            f"{prefix}{index + 1:02d}",
            scale_x,
            scale_y,
            image_x,
            image_y
        )

    # --------------------------------------------------------
    # Bordure
    # --------------------------------------------------------

    draw.rounded_rectangle(
        (
            0,
            0,
            max_width - 1,
            max_height - 1
        ),
        radius=16,
        outline=BORDER_COLOR,
        width=1
    )

    return card


# ============================================================
# COMPTEURS
# ============================================================

def calculate_counts(
    prediction_status,
    gt_status
):

    counts = {
        "TP": 0,
        "FP_NO_MATCH": 0,
        "FP_LOCALIZATION": 0,
        "CONFUSION": 0,
        "FN": 0,
    }

    for status in prediction_status.values():

        error_type = status["type"]

        if error_type in counts:

            counts[error_type] += 1

    for status in gt_status.values():

        if status["type"] == "FN":

            counts["FN"] += 1

    return counts


# ============================================================
# BADGES DE STATISTIQUES
# ============================================================

def draw_stat_badges(
    draw,
    x,
    y,
    width,
    counts
):

    labels = [
        ("TP", "TP"),
        ("FP_NO_MATCH", "FP"),
        ("FP_LOCALIZATION", "FP LOC"),
        ("CONFUSION", "CONF"),
        ("FN", "FN"),
    ]

    gap = 8

    badge_width = (
        width
        - 2 * 20
        - 4 * gap
    ) // 5

    badge_height = 58

    for index, (
        key,
        display_name
    ) in enumerate(labels):

        bx = (
            x
            + 20
            + index
            * (
                badge_width
                + gap
            )
        )

        by = y

        color = COLORS[key]

        draw.rounded_rectangle(
            (
                bx,
                by,
                bx + badge_width,
                by + badge_height
            ),
            radius=12,
            fill=CARD_COLOR_2,
            outline=BORDER_COLOR,
            width=1
        )

        draw.rounded_rectangle(
            (
                bx + 10,
                by + 10,
                bx + 20,
                by + 20
            ),
            radius=5,
            fill=color
        )

        label_font = load_font(
            11,
            bold=True
        )

        value_font = load_font(
            22,
            bold=True
        )

        draw.text(
            (
                bx + 27,
                by + 7
            ),
            display_name,
            fill=TEXT_SECONDARY,
            font=label_font
        )

        draw.text(
            (
                bx + 10,
                by + 26
            ),
            str(counts[key]),
            fill=TEXT_PRIMARY,
            font=value_font
        )


# ============================================================
# LIGNE D'INFORMATION
# ============================================================

def draw_info_line(
    draw,
    x,
    y,
    text,
    color,
    font_size=13
):

    font = load_font(
        font_size
    )

    draw.rounded_rectangle(
        (
            x,
            y - 3,
            x + 10,
            y + 7
        ),
        radius=4,
        fill=color
    )

    draw.text(
        (
            x + 18,
            y - 7
        ),
        text,
        fill=TEXT_SECONDARY,
        font=font
    )


# ============================================================
# PANNEAU D'ANALYSE
# ============================================================

def create_analysis_panel(
    image_id,
    ground_truths,
    predictions,
    prediction_status,
    gt_status,
    width,
    height
):
    """
    Panneau d'analyse adaptatif.

    - Les compteurs restent en haut.
    - Ground Truth et Predictions sont affichés
      côte à côte.
    - La hauteur du panneau augmente automatiquement
      si le nombre de lignes est important.
    """

    # ========================================================
    # PARAMÈTRES
    # ========================================================

    horizontal_padding = 20
    column_gap = 16

    header_height = 150
    section_header_height = 42

    row_height = 24

    bottom_padding = 20

    max_rows = max(
        len(ground_truths),
        len(predictions)
    )

    list_height = (
        section_header_height
        + max_rows * row_height
        + bottom_padding
    )

    panel_height = max(
        height,
        header_height + list_height
    )

    # ========================================================
    # CRÉATION DU PANNEAU
    # ========================================================

    panel = Image.new(
        "RGBA",
        (
            width,
            panel_height
        ),
        CARD_COLOR + (255,)
    )

    draw = ImageDraw.Draw(
        panel
    )

    # ========================================================
    # TITRE
    # ========================================================

    title_font = load_font(
        22,
        bold=True
    )

    subtitle_font = load_font(
        12
    )

    draw.text(
        (
            20,
            18
        ),
        f"ANALYSE — {image_id}",
        fill=TEXT_PRIMARY,
        font=title_font
    )

    draw.text(
        (
            21,
            48
        ),
        f"Comparaison Ground Truth / "
        f"{MODEL_NAME} — {SPLIT.upper()}",
        fill=TEXT_MUTED,
        font=subtitle_font
    )

    # ========================================================
    # COMPTEURS
    # ========================================================

    counts = calculate_counts(
        prediction_status,
        gt_status
    )

    draw_stat_badges(
        draw,
        0,
        78,
        width,
        counts
    )

    # ========================================================
    # SÉPARATEUR
    # ========================================================

    separator_y = 150

    draw.line(
        (
            20,
            separator_y,
            width - 20,
            separator_y
        ),
        fill=BORDER_COLOR,
        width=1
    )

    # ========================================================
    # DIMENSIONS DES DEUX COLONNES
    # ========================================================

    column_width = (
        width
        - 2 * horizontal_padding
        - column_gap
    ) // 2

    left_x = horizontal_padding

    right_x = (
        horizontal_padding
        + column_width
        + column_gap
    )

    column_top = (
        separator_y
        + 12
    )

    # ========================================================
    # CARTES DES LISTES
    # ========================================================

    # Ground Truth
    draw.rounded_rectangle(
        (
            left_x,
            column_top,
            left_x + column_width,
            panel_height - 12
        ),
        radius=12,
        fill=CARD_COLOR_2,
        outline=BORDER_COLOR,
        width=1
    )

    # Predictions
    draw.rounded_rectangle(
        (
            right_x,
            column_top,
            right_x + column_width,
            panel_height - 12
        ),
        radius=12,
        fill=CARD_COLOR_2,
        outline=BORDER_COLOR,
        width=1
    )

    # ========================================================
    # TITRES DES COLONNES
    # ========================================================

    section_font = load_font(
        14,
        bold=True
    )

    draw.text(
        (
            left_x + 14,
            column_top + 12
        ),
        "GROUND TRUTH",
        fill=TEXT_PRIMARY,
        font=section_font
    )

    draw.text(
        (
            right_x + 14,
            column_top + 12
        ),
        "PREDICTIONS",
        fill=TEXT_PRIMARY,
        font=section_font
    )

    count_font = load_font(
        10
    )

    draw.text(
        (
            left_x
            + column_width
            - 45,
            column_top + 15
        ),
        str(len(ground_truths)),
        fill=TEXT_MUTED,
        font=count_font
    )

    draw.text(
        (
            right_x
            + column_width
            - 45,
            column_top + 15
        ),
        str(len(predictions)),
        fill=TEXT_MUTED,
        font=count_font
    )

    title_separator_y = (
        column_top
        + section_header_height
    )

    draw.line(
        (
            left_x + 12,
            title_separator_y,
            left_x + column_width - 12,
            title_separator_y
        ),
        fill=BORDER_COLOR,
        width=1
    )

    draw.line(
        (
            right_x + 12,
            title_separator_y,
            right_x + column_width - 12,
            title_separator_y
        ),
        fill=BORDER_COLOR,
        width=1
    )

    # ========================================================
    # POLICE DES LIGNES
    # ========================================================

    detail_font_size = 10

    detail_font = load_font(
        detail_font_size
    )

    # ========================================================
    # GROUND TRUTH
    # ========================================================

    y_gt = (
        title_separator_y
        + 12
    )

    for gt_index, gt in enumerate(
        ground_truths
    ):

        status = gt_status.get(
            gt_index,
            {
                "type": "FN",
                "iou": 0.0,
                "prediction_index": None,
            }
        )

        error_type = status["type"]

        prediction_index = status.get(
            "prediction_index"
        )

        # --------------------------------------------
        # Construction du texte
        # --------------------------------------------

        text = (
            f"GT{gt_index + 1:02d}  "
            f"{gt['class_name']}"
        )

        if error_type == "TP":

            text += (
                f"  → P"
                f"{prediction_index + 1:02d}"
                f"  IoU {status['iou']:.2f}"
            )

        elif error_type == "CONFUSION":

            predicted_class = predictions[
                prediction_index
            ]["class_name"]

            text += (
                f"  → P"
                f"{prediction_index + 1:02d}"
                f" ({predicted_class})"
                f"  IoU {status['iou']:.2f}"
            )

        else:

            text += "  FN"

        # --------------------------------------------
        # Pastille
        # --------------------------------------------

        draw.rounded_rectangle(
            (
                left_x + 14,
                y_gt + 3,
                left_x + 22,
                y_gt + 11
            ),
            radius=3,
            fill=COLORS[error_type]
        )

        # --------------------------------------------
        # Texte
        # --------------------------------------------

        draw.text(
            (
                left_x + 30,
                y_gt - 2
            ),
            text,
            fill=TEXT_SECONDARY,
            font=detail_font
        )

        y_gt += row_height

    # ========================================================
    # PREDICTIONS
    # ========================================================

    y_pred = (
        title_separator_y
        + 12
    )

    for prediction_index, prediction in enumerate(
        predictions
    ):

        status = prediction_status.get(
            prediction_index
        )

        if status is None:
            continue

        error_type = status["type"]

        gt_index = status.get(
            "gt_index"
        )

        # --------------------------------------------
        # Construction du texte
        # --------------------------------------------

        text = (
            f"P{prediction_index + 1:02d}  "
            f"{prediction['class_name']}"
        )

        if error_type == "TP":

            text += (
                f"  → GT"
                f"{gt_index + 1:02d}"
                f"  conf "
                f"{prediction['confidence']:.2f}"
                f"  IoU "
                f"{status['iou']:.2f}"
            )

        elif error_type == "FP_LOCALIZATION":

            text += (
                f"  → GT"
                f"{gt_index + 1:02d}"
                f"  FP LOC"
                f"  conf "
                f"{prediction['confidence']:.2f}"
                f"  IoU "
                f"{status['iou']:.2f}"
            )

        elif error_type == "CONFUSION":

            text += (
                f"  → GT"
                f"{gt_index + 1:02d}"
                f"  CONF"
                f"  conf "
                f"{prediction['confidence']:.2f}"
                f"  IoU "
                f"{status['iou']:.2f}"
            )

        else:

            text += (
                f"  FP"
                f"  conf "
                f"{prediction['confidence']:.2f}"
                f"  IoU "
                f"{status['iou']:.2f}"
            )

        # --------------------------------------------
        # Pastille
        # --------------------------------------------

        draw.rounded_rectangle(
            (
                right_x + 14,
                y_pred + 3,
                right_x + 22,
                y_pred + 11
            ),
            radius=3,
            fill=COLORS[error_type]
        )

        # --------------------------------------------
        # Texte
        # --------------------------------------------

        draw.text(
            (
                right_x + 30,
                y_pred - 2
            ),
            text,
            fill=TEXT_SECONDARY,
            font=detail_font
        )

        y_pred += row_height

    # ========================================================
    # BORDURE
    # ========================================================

    draw.rounded_rectangle(
        (
            0,
            0,
            width - 1,
            panel_height - 1
        ),
        radius=18,
        outline=BORDER_COLOR,
        width=1
    )

    return panel

# ============================================================
# LÉGENDE
# ============================================================

def create_legend(
    width,
    height=54
):

    legend = Image.new(
        "RGBA",
        (
            width,
            height
        ),
        HEADER_COLOR + (255,)
    )

    draw = ImageDraw.Draw(
        legend
    )

    font = load_font(
        11
    )

    items = [
        ("TP", "vrai positif"),
        ("FP_NO_MATCH", "faux positif"),
        (
            "FP_LOCALIZATION",
            "mauvaise localisation"
        ),
        (
            "CONFUSION",
            "mauvaise classe"
        ),
        (
            "FN",
            "objet manqué"
        ),
    ]

    x = 18

    for error_type, description in items:

        color = COLORS[
            error_type
        ]

        draw.rounded_rectangle(
            (
                x,
                19,
                x + 12,
                31
            ),
            radius=4,
            fill=color
        )

        text = (
            f"{error_type} · "
            f"{description}"
        )

        draw.text(
            (
                x + 18,
                16
            ),
            text,
            fill=TEXT_SECONDARY,
            font=font
        )

        text_width = draw.textbbox(
            (
                0,
                0
            ),
            text,
            font=font
        )[2]

        x += (
            18
            + text_width
            + 28
        )

        if x > width - 150:
            break

    return legend


# ============================================================
# VISUALISATION D'UNE IMAGE
# ============================================================

def visualize_image(
    image_id,
    ground_truths,
    predictions,
    prediction_status,
    gt_status
):

    image_path = (
        DATA_ROOT
        / "JPEGImages"
        / f"{image_id}.jpg"
    )
    
    # --------------------------------------------------------
    # Lecture de l'image
    # --------------------------------------------------------

    original_cv = cv2.imread(
        str(image_path)
    )

    if original_cv is None:

        print(
            f"[ERREUR] Impossible de lire : "
            f"{image_path}"
        )

        return

    original_rgb = cv2.cvtColor(
        original_cv,
        cv2.COLOR_BGR2RGB
    )

    original = Image.fromarray(
        original_rgb
    )

    original_width, original_height = (
        original.size
    )

    max_image_width = 720
    max_image_height = 500

    fitted = fit_image_without_crop(
        original,
        max_image_width,
        max_image_height
    )

    display_width = fitted.width
    display_height = fitted.height

    image_card_width = (
        display_width + 32
    )

    image_card_height = (
        display_height + 60
    )

    # --------------------------------------------------------
    # Ground Truth
    # --------------------------------------------------------

    gt_card = create_image_card(
        original,
        ground_truths,
        gt_status,
        "GT",
        "GROUND TRUTH",
        image_card_width,
        image_card_height
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    pred_card = create_image_card(
        original,
        predictions,
        prediction_status,
        "P",
        f"PREDICTIONS · {MODEL_NAME}",
        image_card_width,
        image_card_height
    )

    # --------------------------------------------------------
    # Panneau analyse
    # --------------------------------------------------------

    analysis_width = 720

    analysis_panel = create_analysis_panel(
        image_id,
        ground_truths,
        predictions,
        prediction_status,
        gt_status,
        analysis_width,
        image_card_height
    )

    # --------------------------------------------------------
    # Zone principale
    # --------------------------------------------------------

    gap = 18

    content_width = (
        image_card_width * 2
        + gap * 2
        + analysis_width
    )

    content_height = max(
        image_card_height,
        analysis_panel.height
    )

    canvas = Image.new(
        "RGBA",
        (
            content_width,
            content_height
            + 54
        ),
        BG_COLOR + (255,)
    )

    # --------------------------------------------------------
    # Ombres
    # --------------------------------------------------------

    add_shadow(
        canvas,
        (
            0,
            0,
            image_card_width,
            image_card_height
        )
    )

    add_shadow(
        canvas,
        (
            image_card_width + gap,
            0,
            image_card_width * 2 + gap,
            image_card_height
        )
    )

    add_shadow(
        canvas,
        (
            image_card_width * 2
            + gap * 2,
            0,
            content_width,
            image_card_height
        )
    )

    # --------------------------------------------------------
    # Placement des cartes
    # --------------------------------------------------------

    canvas.alpha_composite(
        gt_card,
        (
            0,
            0
        )
    )

    canvas.alpha_composite(
        pred_card,
        (
            image_card_width + gap,
            0
        )
    )

    canvas.alpha_composite(
        analysis_panel,
        (
            image_card_width * 2
            + gap * 2,
            0
        )
    )

    # --------------------------------------------------------
    # Légende
    # --------------------------------------------------------

    legend = create_legend(
        content_width
    )

    canvas.alpha_composite(
        legend,
        (
            0,
            content_height
        )
    )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR
        / f"{image_id}_errors.jpg"
    )

    final_image = canvas.convert(
        "RGB"
    )

    final_image.save(
        output_path,
        quality=95,
        subsampling=0
    )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print(
        f"Comparaison Ground Truth / "
        f"{MODEL_NAME} — {SPLIT.upper()}"
    )
    print("=" * 70)

    if not ERRORS_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : "
            f"{ERRORS_FILE}"
        )

    if not PREDICTIONS_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : "
            f"{PREDICTIONS_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Chargement des prédictions
    # --------------------------------------------------------

    predictions_by_image = (
        load_predictions()
    )

    # --------------------------------------------------------
    # Images contenant au moins une erreur
    # --------------------------------------------------------

    error_images = set()

    with open(
        ERRORS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(
            file
        )

        for row in reader:

            image_id = row.get(
                "image_id"
            )

            if not image_id:

                image_id = row.get(
                    "image"
                )

            if not image_id:
                continue

            if row.get(
                "type_erreur"
            ) != "TP":

                error_images.add(
                    image_id
                )

    print(
        f"\nImages contenant au moins "
        f"une erreur : "
        f"{len(error_images)}"
    )

    print(
        f"Dossier de sortie : "
        f"{OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # Visualisation
    # --------------------------------------------------------

    for index, image_id in enumerate(
        sorted(error_images),
        start=1
    ):

        ground_truths = (
            load_ground_truth(
                image_id
            )
        )

        predictions = (
            predictions_by_image.get(
                image_id,
                []
            )
        )

        prediction_status, gt_status = (
            classify_image(
                ground_truths,
                predictions
            )
        )

        visualize_image(
            image_id,
            ground_truths,
            predictions,
            prediction_status,
            gt_status
        )

        print(
            f"[{index:02d}/"
            f"{len(error_images):02d}] "
            f"{image_id}"
        )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RÉSUMÉ"
    )

    print(
        "=" * 70
    )

    print(
        f"\nImages visualisées : "
        f"{len(error_images)}"
    )

    print(
        f"Images sauvegardées dans : "
        f"{OUTPUT_DIR}"
    )

    print(
        "\nVisualisation terminée."
    )


if __name__ == "__main__":
    main()