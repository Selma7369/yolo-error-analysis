from pathlib import Path
import xml.etree.ElementTree as ET

import cv2


# ============================================================
# CONFIGURATION
# ============================================================

TRAINVAL_ROOT = Path("data/VOC2007/trainval")

SPLIT_FILE = Path(
    "splits/trainval_dev_20.txt"
)

IMAGE_DIR = (
    TRAINVAL_ROOT
    / "JPEGImages"
)

ANNOTATION_DIR = (
    TRAINVAL_ROOT
    / "Annotations"
)

OUTPUT_DIR = Path(
    "outputs/trainval_visualization"
)


# ============================================================
# LECTURE DES IDS
# ============================================================

def load_ids():

    if not SPLIT_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {SPLIT_FILE}"
        )

    with open(
        SPLIT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        ids = [
            line.strip()
            for line in file
            if line.strip()
        ]

    return ids


# ============================================================
# LECTURE DES ANNOTATIONS VOC
# ============================================================

def load_annotations(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = []

    for obj in root.findall("object"):

        name_element = obj.find("name")
        bbox_element = obj.find("bndbox")

        if (
            name_element is None
            or bbox_element is None
        ):
            continue

        class_name = (
            name_element.text.strip()
        )

        xmin = int(
            float(
                bbox_element.find(
                    "xmin"
                ).text
            )
        )

        ymin = int(
            float(
                bbox_element.find(
                    "ymin"
                ).text
            )
        )

        xmax = int(
            float(
                bbox_element.find(
                    "xmax"
                ).text
            )
        )

        ymax = int(
            float(
                bbox_element.find(
                    "ymax"
                ).text
            )
        )

        annotations.append(
            {
                "class": class_name,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )

    return annotations


# ============================================================
# VISUALISATION D'UNE IMAGE
# ============================================================

def visualize_image(image_id):

    image_path = (
        IMAGE_DIR
        / f"{image_id}.jpg"
    )

    xml_path = (
        ANNOTATION_DIR
        / f"{image_id}.xml"
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image introuvable : {image_path}"
        )

    if not xml_path.exists():

        raise FileNotFoundError(
            f"Annotation introuvable : {xml_path}"
        )

    # --------------------------------------------------------
    # Charger l'image
    # --------------------------------------------------------

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        raise RuntimeError(
            f"Impossible de lire : {image_path}"
        )

    # --------------------------------------------------------
    # Charger les annotations
    # --------------------------------------------------------

    annotations = load_annotations(
        xml_path
    )

    # --------------------------------------------------------
    # Dessiner les bounding boxes
    # --------------------------------------------------------

    for annotation in annotations:

        class_name = annotation["class"]

        xmin = annotation["xmin"]
        ymin = annotation["ymin"]
        xmax = annotation["xmax"]
        ymax = annotation["ymax"]

        # Rectangle
        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        label = class_name

        cv2.putText(
            image,
            label,
            (xmin, max(ymin - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / f"{image_id}_annotated.jpg"
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:

        raise RuntimeError(
            f"Impossible de sauvegarder : "
            f"{output_path}"
        )

    return output_path, len(annotations)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print(
        "VISUALISATION DES ANNOTATIONS "
        "VOC2007 TRAINVAL"
    )
    print("=" * 70)

    ids = load_ids()

    print(
        f"\nNombre d'images dans le sous-ensemble : "
        f"{len(ids)}"
    )

    print(
        f"Dossier de sortie : "
        f"{OUTPUT_DIR}"
    )

    total_objects = 0

    class_counts = {}

    print("\nVisualisation...")

    for index, image_id in enumerate(ids, start=1):

        output_path, number_of_objects = (
            visualize_image(image_id)
        )

        # Recharger les annotations pour compter les classes.
        xml_path = (
            ANNOTATION_DIR
            / f"{image_id}.xml"
        )

        annotations = load_annotations(
            xml_path
        )

        for annotation in annotations:

            class_name = annotation["class"]

            class_counts[class_name] = (
                class_counts.get(
                    class_name,
                    0
                ) + 1
            )

        total_objects += number_of_objects

        print(
            f"[{index:02d}/{len(ids):02d}] "
            f"{image_id} -> "
            f"{number_of_objects} objets"
        )

    print("\n" + "=" * 70)
    print("RÉSUMÉ")
    print("=" * 70)

    print(
        f"\nImages visualisées : {len(ids)}"
    )

    print(
        f"Objets annotés : {total_objects}"
    )

    print(
        "\nObjets par classe :"
    )

    for class_name in sorted(
        class_counts
    ):

        print(
            f"{class_name:<15} : "
            f"{class_counts[class_name]:4d}"
        )

    print(
        f"\nImages sauvegardées dans : "
        f"{OUTPUT_DIR}"
    )

    print(
        "\nVisualisation terminée."
    )

if __name__ == "__main__":
    main()