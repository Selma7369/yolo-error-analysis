from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

VOC_ROOT = Path("data/VOC2007/test")
ANNOTATIONS_DIR = VOC_ROOT / "Annotations"

OUTPUT_DIR = Path("results/dataset")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = [
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
]


# ============================================================
# ANALYSE
# ============================================================

def main():

    image_counter = Counter()

    xml_files = sorted(ANNOTATIONS_DIR.glob("*.xml"))

    for xml_path in xml_files:

        tree = ET.parse(xml_path)
        root = tree.getroot()

        classes_in_image = set()

        for obj in root.findall("object"):

            name = obj.find("name").text.strip()

            if name in TARGET_CLASSES:
                classes_in_image.add(name)

        # Une image ne compte qu'une fois par classe
        for class_name in classes_in_image:
            image_counter[class_name] += 1

    # ========================================================
    # AFFICHAGE
    # ========================================================

    values = [
        image_counter[class_name]
        for class_name in TARGET_CLASSES
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(TARGET_CLASSES, values)

    plt.xlabel("Classe")
    plt.ylabel("Nombre d'images")
    plt.title(
        "Distribution des classes étudiées "
        "dans VOC2007 Test"
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / "class_distribution.png"
    )

    plt.savefig(output_path, dpi=300)

    plt.show()

    print(
        f"Graphique sauvegardé dans : {output_path}"
    )


if __name__ == "__main__":
    main()