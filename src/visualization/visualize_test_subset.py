from pathlib import Path
import xml.etree.ElementTree as ET
import random

from PIL import Image, ImageDraw, ImageFont


# ============================================================
# CONFIGURATION
# ============================================================

VOC_ROOT = Path("data/VOC2007/test")

ANNOTATIONS_DIR = VOC_ROOT / "Annotations"
IMAGES_DIR = VOC_ROOT / "JPEGImages"

SUBSET_FILE = Path("splits/test_subset_500.txt")

OUTPUT_DIR = Path("outputs/test_visualization")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CLASSES ÉTUDIÉES + PALETTE FIXE
# ============================================================

CLASS_COLORS = {
    "person": "#00c2ff",
    "bicycle": "#b06bff",
    "car": "#fa5abe",
    "bus": "#ff5a5a",
    "cat": "#00d682",
    "dog": "#ffd600",
}

TARGET_CLASSES = set(CLASS_COLORS.keys())

RANDOM_SEED = 42
NUMBER_OF_IMAGES = 30

BG_COLOR = (15, 17, 21)
CARD_COLOR = (25, 28, 34)
HEADER_COLOR = (34, 38, 46)
BORDER_COLOR = (55, 60, 70)

TEXT_PRIMARY = (240, 243, 247)
TEXT_SECONDARY = (165, 172, 183)
TEXT_MUTED = (115, 122, 135)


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
# LECTURE DES IDs / ANNOTATIONS
# ============================================================

def load_subset_ids():
    with open(SUBSET_FILE, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def read_annotations(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = []
    for obj in root.findall("object"):
        name_element = obj.find("name")
        if name_element is None:
            continue

        class_name = name_element.text.strip()
        if class_name not in TARGET_CLASSES:
            continue

        bbox = obj.find("bndbox")
        if bbox is None:
            continue

        annotations.append({
            "class": class_name,
            "xmin": int(float(bbox.find("xmin").text)),
            "ymin": int(float(bbox.find("ymin").text)),
            "xmax": int(float(bbox.find("xmax").text)),
            "ymax": int(float(bbox.find("ymax").text)),
        })

    return annotations


def get_scene_type(annotations):
    classes = {a["class"] for a in annotations}
    n = len(classes)
    if n == 1:
        return "1 classe"
    elif n == 2:
        return "2 classes"
    return "3 classes et plus"


def select_images(ids):
    rng = random.Random(RANDOM_SEED)
    shuffled = ids.copy()
    rng.shuffle(shuffled)
    return shuffled[:NUMBER_OF_IMAGES]


# ============================================================
# DESSIN
# ============================================================

def draw_annotations(draw, annotations, scale_x, scale_y, offset_x, offset_y):
    for annotation in annotations:
        color = CLASS_COLORS[annotation["class"]]

        x1 = int(annotation["xmin"] * scale_x + offset_x)
        y1 = int(annotation["ymin"] * scale_y + offset_y)
        x2 = int(annotation["xmax"] * scale_x + offset_x)
        y2 = int(annotation["ymax"] * scale_y + offset_y)

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)

        label = annotation["class"]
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
    """Légende avec retour à la ligne automatique si elle ne tient pas sur une ligne."""
    if class_names is None:
        class_names = list(CLASS_COLORS.keys())

    font = load_font(12)
    padding_x = 16
    gap = 26
    line_height = 30
    dot_size = 12

    tmp_img = Image.new("RGBA", (width, 10), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp_img)

    positions = []  # (class_name, x, line_index)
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
        color = CLASS_COLORS[class_name]
        y = 12 + item_line * line_height
        draw.rounded_rectangle((item_x, y, item_x + dot_size, y + dot_size), radius=3, fill=color)
        draw.text((item_x + dot_size + 6, y - 3), class_name, fill=TEXT_SECONDARY, font=font)

    return legend


# ============================================================
# CARTE PAR IMAGE
# ============================================================

def create_card(image_id, image, annotations, scene_type, max_width=760, max_height=560):
    padding = 18
    header_height = 52

    fitted = fit_image(image, max_width - 2 * padding, max_height - header_height - padding)

    card_width = fitted.width + 2 * padding
    card_height = fitted.height + header_height + padding

    card = Image.new("RGBA", (card_width, card_height), CARD_COLOR + (255,))
    draw = ImageDraw.Draw(card)

    # -- En-tête --
    title_font = load_font(15, bold=True)
    subtitle_font = load_font(11)

    draw.text((padding, 12), image_id, fill=TEXT_PRIMARY, font=title_font)
    draw.text((padding, 32), f"{len(annotations)} objet(s) \u00b7 {scene_type}",
              fill=TEXT_MUTED, font=subtitle_font)

    # -- Zone image --
    image_x = padding
    image_y = header_height

    draw.rounded_rectangle(
        (image_x, image_y, image_x + fitted.width, image_y + fitted.height),
        radius=8, fill=(10, 12, 15),
    )
    card.alpha_composite(fitted.convert("RGBA"), (image_x, image_y))

    scale_x = fitted.width / image.width
    scale_y = fitted.height / image.height
    draw_annotations(draw, annotations, scale_x, scale_y, image_x, image_y)

    # -- Bordure --
    draw.rounded_rectangle(
        (0, 0, card_width - 1, card_height - 1),
        radius=12, outline=BORDER_COLOR, width=1,
    )

    return card


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    print("=" * 70)
    print("VISUALISATION DES ANNOTATIONS DU SOUS-ENSEMBLE VOC2007 (TEST)")
    print("=" * 70)

    ids = load_subset_ids()
    print(f"\nNombre d'images dans le sous-ensemble : {len(ids)}")

    selected_ids = select_images(ids)
    print(f"Nombre d'images a visualiser : {len(selected_ids)}")

    scene_counts = {"1 classe": 0, "2 classes": 0, "3 classes et plus": 0}

    for index, image_id in enumerate(selected_ids, start=1):
        image_path = IMAGES_DIR / f"{image_id}.jpg"
        xml_path = ANNOTATIONS_DIR / f"{image_id}.xml"

        if not image_path.exists() or not xml_path.exists():
            print(f"[ERREUR] Fichier manquant pour {image_id}")
            continue

        image = Image.open(image_path).convert("RGB")
        annotations = read_annotations(xml_path)
        scene_type = get_scene_type(annotations)
        scene_counts[scene_type] += 1

        card = create_card(image_id, image, annotations, scene_type)

        legend = build_legend(card.width)
        canvas = Image.new("RGBA", (card.width, card.height + legend.height), BG_COLOR + (255,))
        canvas.alpha_composite(card, (0, 0))
        canvas.alpha_composite(legend, (0, card.height))

        output_path = OUTPUT_DIR / f"{image_id}_annotated.jpg"
        canvas.convert("RGB").save(output_path, quality=95)

        print(f"[{index:02d}/{len(selected_ids)}] {image_id} -> {scene_type}")

    print("\n" + "=" * 70)
    print("RESUME")
    print("=" * 70)
    for scene_type, count in scene_counts.items():
        print(f"Images avec {scene_type} : {count}")
    print(f"\nImages sauvegardees dans : {OUTPUT_DIR}")
    print("\nVisualisation terminee.")


if __name__ == "__main__":
    main()