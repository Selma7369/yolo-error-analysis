from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(".")

DATA_ROOT = PROJECT_ROOT / "data" / "VOC2007" / "test" / "JPEGImages"

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "yolo_world_cards"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YOLOV5_WEIGHTS = PROJECT_ROOT / "yolov5s.pt"
YOLOV8_WEIGHTS = PROJECT_ROOT / "yolov8n.pt"
YOLOWORLD_WEIGHTS = PROJECT_ROOT / "yolov8s-worldv2.pt"

CONFIDENCE_THRESHOLD = 0.25
IMAGE_SIZE = 640

CUSTOM_CLASSES = ["cat", "dog", "car", "bus", "person", "bicycle"]

# Image -> modèle ayant produit l'erreur initiale (d'après la catégorisation manuelle)
IMAGE_MODEL_MAP = {
    "003198": "yolov5",
    "009489": "yolov5",
    "003352": "yolov8",
    "005621": "yolov5",
    "007453": "yolov8",
    "004104": "yolov5",
    "002694": "yolov5",
}

MODEL_LABELS = {"yolov5": "YOLOv5s", "yolov8": "YOLOv8n"}

CLASS_COLORS = {
    "person": "#00c2ff",
    "bicycle": "#b06bff",
    "car": "#fa5abe",
    "bus": "#ff5a5a",
    "cat": "#00d682",
    "dog": "#ffd600",
}
DEFAULT_CLASS_COLOR = "#9aa0aa"

BG_COLOR = (15, 17, 21)
CARD_COLOR = (25, 28, 34)
HEADER_COLOR = (34, 38, 46)
BORDER_COLOR = (55, 60, 70)

TEXT_PRIMARY = (240, 243, 247)
TEXT_SECONDARY = (165, 172, 183)
TEXT_MUTED = (115, 122, 135)


def hex_to_rgb(color_hex):
    return tuple(int(color_hex.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))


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
# CHARGEMENT DES MODÈLES
# ============================================================

def load_yolov5_model():
    import torch
    model = torch.hub.load(
        "ultralytics/yolov5", "custom", path=str(YOLOV5_WEIGHTS), force_reload=False
    )
    model.conf = CONFIDENCE_THRESHOLD
    model.imgsz = IMAGE_SIZE
    return model


def load_yolov8_model():
    from ultralytics import YOLO
    return YOLO(str(YOLOV8_WEIGHTS))


def load_yoloworld_model():
    from ultralytics import YOLOWorld
    model = YOLOWorld(str(YOLOWORLD_WEIGHTS))
    model.set_classes(CUSTOM_CLASSES)
    return model


def run_yolov5(model, image_path):
    results = model(str(image_path), size=IMAGE_SIZE)
    predictions = results.pandas().xyxy[0]
    return [
        {
            "class": row["name"],
            "confidence": float(row["confidence"]),
            "xmin": row["xmin"], "ymin": row["ymin"],
            "xmax": row["xmax"], "ymax": row["ymax"],
        }
        for _, row in predictions.iterrows()
    ]


def run_ultralytics_model(model, image_path, conf=CONFIDENCE_THRESHOLD):
    results = model.predict(source=str(image_path), imgsz=IMAGE_SIZE, conf=conf, verbose=False)
    result = results[0]
    detections = []
    if result.boxes is not None:
        for i in range(len(result.boxes)):
            cls_id = int(result.boxes.cls[i].item())
            xyxy = result.boxes.xyxy[i].tolist()
            detections.append({
                "class": result.names[cls_id],
                "confidence": float(result.boxes.conf[i].item()),
                "xmin": xyxy[0], "ymin": xyxy[1], "xmax": xyxy[2], "ymax": xyxy[3],
            })
    return detections

def draw_predictions(draw, predictions, scale_x, scale_y, offset_x, offset_y):
    for pred in predictions:
        color_hex = CLASS_COLORS.get(pred["class"], DEFAULT_CLASS_COLOR)
        color = hex_to_rgb(color_hex)

        x1 = int(pred["xmin"] * scale_x + offset_x)
        y1 = int(pred["ymin"] * scale_y + offset_y)
        x2 = int(pred["xmax"] * scale_x + offset_x)
        y2 = int(pred["ymax"] * scale_y + offset_y)

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)

        label = f"{pred['class']} {pred['confidence']:.2f}"
        font = load_font(14, bold=True)
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

        label_y = max(0, y1 - text_h - 8)
        draw.rounded_rectangle(
            (x1, label_y, x1 + text_w + 10, label_y + text_h + 6),
            radius=4, fill=color,
        )
        draw.text((x1 + 5, label_y + 2), label, fill=(15, 17, 21), font=font)


def fit_image(image, max_width, max_height):
    ratio = min(max_width / image.width, max_height / image.height)
    new_size = (int(image.width * ratio), int(image.height * ratio))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def build_legend(width, class_names=None):
    if class_names is None:
        class_names = list(CLASS_COLORS.keys())

    font = load_font(12)
    padding_x = 16
    gap = 26
    line_height = 30
    dot_size = 12

    tmp_img = Image.new("RGBA", (width, 10), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp_img)

    positions = []
    x = padding_x
    line_index = 0

    for class_name in class_names:
        text_w = tmp_draw.textbbox((0, 0), class_name, font=font)[2]
        item_width = dot_size + 6 + text_w

        if x + item_width > width - padding_x and x > padding_x:
            line_index += 1
            x = padding_x

        positions.append((class_name, x, line_index))
        x += item_width + gap

    total_lines = line_index + 1
    height = total_lines * line_height + 16

    legend = Image.new("RGBA", (width, height), HEADER_COLOR + (255,))
    draw = ImageDraw.Draw(legend)

    for class_name, item_x, item_line in positions:
        color = hex_to_rgb(CLASS_COLORS.get(class_name, DEFAULT_CLASS_COLOR))
        y = 12 + item_line * line_height
        draw.rounded_rectangle((item_x, y, item_x + dot_size, y + dot_size), radius=3, fill=color)
        draw.text((item_x + dot_size + 6, y - 3), class_name, fill=TEXT_SECONDARY, font=font)

    return legend


def create_card(title, subtitle, image, predictions, max_width=760, max_height=560):
    padding = 18
    header_height = 52

    fitted = fit_image(image, max_width - 2 * padding, max_height - header_height - padding)

    card_width = fitted.width + 2 * padding
    card_height = fitted.height + header_height + padding

    card = Image.new("RGBA", (card_width, card_height), CARD_COLOR + (255,))
    draw = ImageDraw.Draw(card)

    title_font = load_font(15, bold=True)
    subtitle_font = load_font(11)

    draw.text((padding, 12), title, fill=TEXT_PRIMARY, font=title_font)
    draw.text((padding, 32), subtitle, fill=TEXT_MUTED, font=subtitle_font)

    image_x = padding
    image_y = header_height

    draw.rounded_rectangle(
        (image_x, image_y, image_x + fitted.width, image_y + fitted.height),
        radius=8, fill=(10, 12, 15),
    )
    card.alpha_composite(fitted.convert("RGBA"), (image_x, image_y))

    scale_x = fitted.width / image.width
    scale_y = fitted.height / image.height
    draw_predictions(draw, predictions, scale_x, scale_y, image_x, image_y)

    draw.rounded_rectangle(
        (0, 0, card_width - 1, card_height - 1),
        radius=12, outline=BORDER_COLOR, width=1,
    )

    return card


def save_card(image_id, title, subtitle, predictions, suffix):
    image_path = DATA_ROOT / f"{image_id}.jpg"
    image = Image.open(image_path).convert("RGB")

    card = create_card(title, subtitle, image, predictions)

    classes_present = sorted({p["class"] for p in predictions}) or list(CLASS_COLORS.keys())
    legend = build_legend(card.width, classes_present)

    canvas = Image.new("RGBA", (card.width, card.height + legend.height), BG_COLOR + (255,))
    canvas.alpha_composite(card, (0, 0))
    canvas.alpha_composite(legend, (0, card.height))

    output_path = OUTPUT_DIR / f"{image_id}_{suffix}.jpg"
    canvas.convert("RGB").save(output_path, quality=95)
    print(f"  -> {output_path}")


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    print("=" * 70)
    print("GENERATION DES CARTES AVANT / APRES YOLO-WORLD")
    print("=" * 70)

    print("\nChargement des modeles...")
    yolov5_model = load_yolov5_model()
    yolov8_model = load_yolov8_model()
    yoloworld_model = load_yoloworld_model()

    for image_id, original_model in IMAGE_MODEL_MAP.items():
        print(f"\n{image_id} (erreur initiale : {MODEL_LABELS[original_model]})")

        image_path = DATA_ROOT / f"{image_id}.jpg"

        # -- AVANT : modele original --
        if original_model == "yolov5":
            predictions_before = run_yolov5(yolov5_model, image_path)
        else:
            predictions_before = run_ultralytics_model(yolov8_model, image_path)

        save_card(
            image_id,
            title=f"{image_id} \u2014 {MODEL_LABELS[original_model]}",
            subtitle="Predictions du modele leger",
            predictions=predictions_before,
            suffix="avant",
        )

        # -- APRES : YOLO-World --
        predictions_after = run_ultralytics_model(yoloworld_model, image_path)

        save_card(
            image_id,
            title=f"{image_id} \u2014 YOLO-World",
            subtitle="Detecteur open-vocabulary",
            predictions=predictions_after,
            suffix="apres",
        )

    print(f"\nCartes sauvegardees dans : {OUTPUT_DIR}")
    print("\nGeneration terminee.")


if __name__ == "__main__":
    main()