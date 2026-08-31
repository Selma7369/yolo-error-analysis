"""
Moteur de rendu visuel pour l'onglet "Visualisation des erreurs".

Reprend le design déjà validé de visualize_errors.py (cartes arrondies,
ombres, badges, panneau d'analyse, légende), mais construit ses données
à partir de matching_results.csv déjà calculé, au lieu de recalculer le
matching — pour ne jamais dupliquer la logique de match_predictions.py.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter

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


# ============================================================
# RECONSTRUCTION DES DONNÉES DEPUIS matching_results.csv
# ============================================================

def build_visual_data(image_events):
    """
    À partir des lignes matching_results.csv d'UNE image, reconstruit :
    - ground_truths / gt_status  (mêmes structures que classify_image())
    - predictions / prediction_status
    sans recalculer le matching, juste en relisant ce qui a déjà été décidé.
    """
    ground_truths, predictions = [], []
    gt_status, prediction_status = {}, {}

    for _, row in image_events.iterrows():
        t = row["type_erreur"]

        if t in ("TP", "CONFUSION"):
            gt_index = len(ground_truths)
            ground_truths.append({
                "class_name": row["classe_reelle"],
                "xmin": row["gt_xmin"], "ymin": row["gt_ymin"],
                "xmax": row["gt_xmax"], "ymax": row["gt_ymax"],
            })
            pred_index = len(predictions)
            predictions.append({
                "class_name": row["classe_predite"],
                "confidence": row["confiance"],
                "xmin": row["pred_xmin"], "ymin": row["pred_ymin"],
                "xmax": row["pred_xmax"], "ymax": row["pred_ymax"],
            })
            gt_status[gt_index] = {"type": t, "iou": row["IoU"], "prediction_index": pred_index}
            prediction_status[pred_index] = {"type": t, "iou": row["IoU"], "gt_index": gt_index}

        elif t == "FN":
            gt_index = len(ground_truths)
            ground_truths.append({
                "class_name": row["classe_reelle"],
                "xmin": row["gt_xmin"], "ymin": row["gt_ymin"],
                "xmax": row["gt_xmax"], "ymax": row["gt_ymax"],
            })
            gt_status[gt_index] = {"type": "FN", "iou": 0.0, "prediction_index": None}

        elif t in ("FP_LOCALIZATION", "FP_NO_MATCH"):
            pred_index = len(predictions)
            predictions.append({
                "class_name": row["classe_predite"],
                "confidence": row["confiance"],
                "xmin": row["pred_xmin"], "ymin": row["pred_ymin"],
                "xmax": row["pred_xmax"], "ymax": row["pred_ymax"],
            })
            prediction_status[pred_index] = {"type": t, "iou": row["IoU"], "gt_index": None}

    return ground_truths, gt_status, predictions, prediction_status


# ============================================================
# POLICES
# ============================================================

def load_font(size, bold=False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold else
        ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()


# ============================================================
# OUTILS GRAPHIQUES
# ============================================================

def add_shadow(base, xy, radius=18, shadow_color=(0, 0, 0, 100), offset=(0, 6)):
    x1, y1, x2, y2 = xy
    shadow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow)
    draw.rounded_rectangle(
        (x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]),
        radius=radius, fill=shadow_color,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    base.alpha_composite(shadow)


def fit_image_without_crop(image, max_width, max_height):
    width, height = image.size
    scale = min(max_width / width, max_height / height)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def draw_numbered_box(draw, box, color, label, scale_x, scale_y, offset_x, offset_y):
    x1 = int(box["xmin"] * scale_x + offset_x)
    y1 = int(box["ymin"] * scale_y + offset_y)
    x2 = int(box["xmax"] * scale_x + offset_x)
    y2 = int(box["ymax"] * scale_y + offset_y)

    line_width = max(2, int(2 * min(scale_x, scale_y)))
    draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

    font_size = max(12, int(min(18, 16 * min(scale_x, scale_y))))
    font = load_font(font_size, bold=True)

    bbox = draw.textbbox((0, 0), label, font=font)
    text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
    label_height = text_height + 6

    label_x = max(0, x1)
    label_y = y1

    draw.rounded_rectangle(
        (label_x, label_y, label_x + text_width + 8, label_y + label_height),
        radius=4, fill=color,
    )
    draw.text((label_x + 4, label_y + 2), label, fill=(255, 255, 255), font=font)


def create_image_card(original, objects, statuses, prefix, title, max_width, max_height):
    card_padding = 16
    card = Image.new("RGBA", (max_width, max_height), CARD_COLOR + (255,))
    draw = ImageDraw.Draw(card)

    title_height = 44
    draw.text((card_padding, 13), title, fill=TEXT_PRIMARY, font=load_font(16, bold=True))

    image_area_x, image_area_y = card_padding, title_height
    image_area_width = max_width - 2 * card_padding
    image_area_height = max_height - title_height - card_padding

    fitted = fit_image_without_crop(original, image_area_width, image_area_height)
    image_x = image_area_x + (image_area_width - fitted.width) // 2
    image_y = image_area_y + (image_area_height - fitted.height) // 2

    draw.rounded_rectangle(
        (image_area_x, image_area_y, image_area_x + image_area_width, image_area_y + image_area_height),
        radius=10, fill=(10, 12, 15),
    )
    card.alpha_composite(fitted.convert("RGBA"), (image_x, image_y))

    scale_x = fitted.width / original.width
    scale_y = fitted.height / original.height
    card_draw = ImageDraw.Draw(card)

    for index, obj in enumerate(objects):
        status = statuses.get(index)
        if status is None:
            continue
        draw_numbered_box(
            card_draw, obj, COLORS[status["type"]], f"{prefix}{index + 1:02d}",
            scale_x, scale_y, image_x, image_y,
        )

    draw.rounded_rectangle((0, 0, max_width - 1, max_height - 1), radius=16, outline=BORDER_COLOR, width=1)
    return card


def calculate_counts(prediction_status, gt_status):
    counts = {"TP": 0, "FP_NO_MATCH": 0, "FP_LOCALIZATION": 0, "CONFUSION": 0, "FN": 0}
    for status in prediction_status.values():
        if status["type"] in counts:
            counts[status["type"]] += 1
    for status in gt_status.values():
        if status["type"] == "FN":
            counts["FN"] += 1
    return counts


def draw_stat_badges(draw, x, y, width, counts):
    labels = [("TP", "TP"), ("FP_NO_MATCH", "FP"), ("FP_LOCALIZATION", "FP LOC"),
              ("CONFUSION", "CONF"), ("FN", "FN")]
    gap = 8
    badge_width = (width - 2 * 20 - 4 * gap) // 5
    badge_height = 58

    for index, (key, display_name) in enumerate(labels):
        bx = x + 20 + index * (badge_width + gap)
        by = y
        color = COLORS[key]

        draw.rounded_rectangle((bx, by, bx + badge_width, by + badge_height),
                                radius=12, fill=CARD_COLOR_2, outline=BORDER_COLOR, width=1)
        draw.rounded_rectangle((bx + 10, by + 10, bx + 20, by + 20), radius=5, fill=color)
        draw.text((bx + 27, by + 7), display_name, fill=TEXT_SECONDARY, font=load_font(11, bold=True))
        draw.text((bx + 10, by + 26), str(counts[key]), fill=TEXT_PRIMARY, font=load_font(22, bold=True))


def create_analysis_panel(image_id, model_name, split, ground_truths, predictions,
                           prediction_status, gt_status, width, height):
    horizontal_padding, column_gap = 20, 16
    header_height, section_header_height, row_height, bottom_padding = 150, 42, 24, 20

    max_rows = max(len(ground_truths), len(predictions))
    list_height = section_header_height + max_rows * row_height + bottom_padding
    panel_height = max(height, header_height + list_height)

    panel = Image.new("RGBA", (width, panel_height), CARD_COLOR + (255,))
    draw = ImageDraw.Draw(panel)

    draw.text((20, 18), f"ANALYSE — {image_id}", fill=TEXT_PRIMARY, font=load_font(22, bold=True))
    draw.text((21, 48), f"Comparaison Ground Truth / {model_name} — {split.upper()}",
              fill=TEXT_MUTED, font=load_font(12))

    counts = calculate_counts(prediction_status, gt_status)
    draw_stat_badges(draw, 0, 78, width, counts)

    separator_y = 150
    draw.line((20, separator_y, width - 20, separator_y), fill=BORDER_COLOR, width=1)

    column_width = (width - 2 * horizontal_padding - column_gap) // 2
    left_x = horizontal_padding
    right_x = horizontal_padding + column_width + column_gap
    column_top = separator_y + 12

    draw.rounded_rectangle((left_x, column_top, left_x + column_width, panel_height - 12),
                            radius=12, fill=CARD_COLOR_2, outline=BORDER_COLOR, width=1)
    draw.rounded_rectangle((right_x, column_top, right_x + column_width, panel_height - 12),
                            radius=12, fill=CARD_COLOR_2, outline=BORDER_COLOR, width=1)

    section_font = load_font(14, bold=True)
    draw.text((left_x + 14, column_top + 12), "GROUND TRUTH", fill=TEXT_PRIMARY, font=section_font)
    draw.text((right_x + 14, column_top + 12), "PREDICTIONS", fill=TEXT_PRIMARY, font=section_font)

    count_font = load_font(10)
    draw.text((left_x + column_width - 45, column_top + 15), str(len(ground_truths)),
              fill=TEXT_MUTED, font=count_font)
    draw.text((right_x + column_width - 45, column_top + 15), str(len(predictions)),
              fill=TEXT_MUTED, font=count_font)

    title_separator_y = column_top + section_header_height
    draw.line((left_x + 12, title_separator_y, left_x + column_width - 12, title_separator_y),
              fill=BORDER_COLOR, width=1)
    draw.line((right_x + 12, title_separator_y, right_x + column_width - 12, title_separator_y),
              fill=BORDER_COLOR, width=1)

    detail_font = load_font(10)

    y_gt = title_separator_y + 12
    for gt_index, gt in enumerate(ground_truths):
        status = gt_status.get(gt_index, {"type": "FN", "iou": 0.0, "prediction_index": None})
        error_type = status["type"]
        prediction_index = status.get("prediction_index")

        text = f"GT{gt_index + 1:02d}  {gt['class_name']}"
        if error_type == "TP":
            text += f"  → P{prediction_index + 1:02d}  IoU {status['iou']:.2f}"
        elif error_type == "CONFUSION":
            predicted_class = predictions[prediction_index]["class_name"]
            text += f"  → P{prediction_index + 1:02d} ({predicted_class})  IoU {status['iou']:.2f}"
        else:
            text += "  FN"

        draw.rounded_rectangle((left_x + 14, y_gt + 3, left_x + 22, y_gt + 11),
                                radius=3, fill=COLORS[error_type])
        draw.text((left_x + 30, y_gt - 2), text, fill=TEXT_SECONDARY, font=detail_font)
        y_gt += row_height

    y_pred = title_separator_y + 12
    for prediction_index, prediction in enumerate(predictions):
        status = prediction_status.get(prediction_index)
        if status is None:
            continue
        error_type = status["type"]
        gt_index = status.get("gt_index")

        text = f"P{prediction_index + 1:02d}  {prediction['class_name']}"
        if error_type == "TP":
            text += f"  → GT{gt_index + 1:02d}  conf {prediction['confidence']:.2f}  IoU {status['iou']:.2f}"
        elif error_type == "FP_LOCALIZATION":
            text += f"  FP LOC  conf {prediction['confidence']:.2f}  IoU {status['iou']:.2f}"
        elif error_type == "CONFUSION":
            text += f"  → GT{gt_index + 1:02d}  CONF  conf {prediction['confidence']:.2f}  IoU {status['iou']:.2f}"
        else:
            text += f"  FP  conf {prediction['confidence']:.2f}  IoU {status['iou']:.2f}"

        draw.rounded_rectangle((right_x + 14, y_pred + 3, right_x + 22, y_pred + 11),
                                radius=3, fill=COLORS[error_type])
        draw.text((right_x + 30, y_pred - 2), text, fill=TEXT_SECONDARY, font=detail_font)
        y_pred += row_height

    draw.rounded_rectangle((0, 0, width - 1, panel_height - 1), radius=18, outline=BORDER_COLOR, width=1)
    return panel


def create_legend(width, height=54):
    legend = Image.new("RGBA", (width, height), HEADER_COLOR + (255,))
    draw = ImageDraw.Draw(legend)
    font = load_font(11)

    items = [
        ("TP", "vrai positif"), ("FP_NO_MATCH", "faux positif"),
        ("FP_LOCALIZATION", "mauvaise localisation"),
        ("CONFUSION", "mauvaise classe"), ("FN", "objet manqué"),
    ]

    x = 18
    for error_type, description in items:
        draw.rounded_rectangle((x, 19, x + 12, 31), radius=4, fill=COLORS[error_type])
        text = f"{error_type} · {description}"
        draw.text((x + 18, 16), text, fill=TEXT_SECONDARY, font=font)
        text_width = draw.textbbox((0, 0), text, font=font)[2]
        x += 18 + text_width + 28
        if x > width - 150:
            break

    return legend


# ============================================================
# FONCTION PRINCIPALE — appelée depuis streamlit_app.py
# ============================================================

def render_error_card(original_image, image_id, model_name, split,
                       ground_truths, gt_status, predictions, prediction_status):
    """Construit le visuel complet (GT | Predictions | Analyse | légende) en une seule image PIL."""
    max_image_width, max_image_height = 720, 500
    fitted = fit_image_without_crop(original_image, max_image_width, max_image_height)

    image_card_width = fitted.width + 32
    image_card_height = fitted.height + 60

    gt_card = create_image_card(original_image, ground_truths, gt_status, "GT", "GROUND TRUTH",
                                 image_card_width, image_card_height)
    pred_card = create_image_card(original_image, predictions, prediction_status, "P",
                                   f"PREDICTIONS · {model_name}", image_card_width, image_card_height)

    analysis_width = 720
    analysis_panel = create_analysis_panel(image_id, model_name, split, ground_truths, predictions,
                                            prediction_status, gt_status, analysis_width, image_card_height)

    gap = 18
    content_width = image_card_width * 2 + gap * 2 + analysis_width
    content_height = max(image_card_height, analysis_panel.height)

    canvas = Image.new("RGBA", (content_width, content_height + 54), BG_COLOR + (255,))

    add_shadow(canvas, (0, 0, image_card_width, image_card_height))
    add_shadow(canvas, (image_card_width + gap, 0, image_card_width * 2 + gap, image_card_height))
    add_shadow(canvas, (image_card_width * 2 + gap * 2, 0, content_width, image_card_height))

    canvas.alpha_composite(gt_card, (0, 0))
    canvas.alpha_composite(pred_card, (image_card_width + gap, 0))
    canvas.alpha_composite(analysis_panel, (image_card_width * 2 + gap * 2, 0))

    legend = create_legend(content_width)
    canvas.alpha_composite(legend, (0, content_height))

    return canvas.convert("RGB")
