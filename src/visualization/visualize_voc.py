from pathlib import Path
import xml.etree.ElementTree as ET

import cv2


# ============================================================
# Configuration
# ============================================================

VOC_ROOT = Path("data/VOC2007/trainval")

IMAGES_DIR = VOC_ROOT / "JPEGImages"
ANNOTATIONS_DIR = VOC_ROOT / "Annotations"


# ============================================================
# Lecture d'une annotation Pascal VOC
# ============================================================

def read_voc_annotation(xml_path):
    """
    Lit un fichier XML Pascal VOC.

    Retourne une liste contenant :
    - le nom de la classe
    - les coordonnées de la bounding box
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    objects = []

    for obj in root.findall("object"):

        class_name = obj.find("name").text

        bbox = obj.find("bndbox")

        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)

        objects.append({
            "class": class_name,
            "bbox": (xmin, ymin, xmax, ymax)
        })

    return objects


# ============================================================
# Dessiner les annotations
# ============================================================

def draw_annotations(image, objects):

    for obj in objects:

        class_name = obj["class"]

        xmin, ymin, xmax, ymax = obj["bbox"]

        # Bounding box
        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        # Nom de la classe
        cv2.putText(
            image,
            class_name,
            (xmin, max(ymin - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return image

def main():

    if not IMAGES_DIR.exists():
        print(f"Dossier images introuvable : {IMAGES_DIR}")
        return

    if not ANNOTATIONS_DIR.exists():
        print(f"Dossier annotations introuvable : {ANNOTATIONS_DIR}")
        return

    image_files = sorted(
        IMAGES_DIR.glob("*.jpg")
    )[:5]

    if not image_files:
        print("Aucune image trouvée.")
        return

    print(f"{len(image_files)} images sélectionnées pour la vérification.")

    for image_path in image_files:

        # Annotation correspondante
        xml_path = ANNOTATIONS_DIR / f"{image_path.stem}.xml"

        if not xml_path.exists():
            print(
                f"Annotation absente pour {image_path.name}"
            )
            continue

        # Lire l'image
        image = cv2.imread(str(image_path))

        if image is None:
            print(
                f"Impossible de lire {image_path.name}"
            )
            continue

        # Lire les annotations
        objects = read_voc_annotation(xml_path)

        print()
        print("=" * 50)
        print(f"Image : {image_path.name}")
        print(f"Annotation : {xml_path.name}")
        print(f"Nombre d'objets : {len(objects)}")

        for obj in objects:

            print(
                f"  Classe : {obj['class']}"
                f" | BBox : {obj['bbox']}"
            )

        # Dessiner les annotations
        image_with_annotations = draw_annotations(
            image,
            objects
        )

        cv2.imshow(
            "Pascal VOC - Ground Truth",
            image_with_annotations
        )

        print("Appuyez sur une touche pour passer à l'image suivante.")
        print("Appuyez sur ESC pour quitter.")

        key = cv2.waitKey(0)

        if key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()