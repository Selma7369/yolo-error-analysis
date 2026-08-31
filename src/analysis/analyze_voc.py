from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET


# ============================================================
# CONFIGURATION
# ============================================================

VOC_ROOT = Path("data/VOC2007/test")

ANNOTATIONS_DIR = VOC_ROOT / "Annotations"
IMAGES_DIR = VOC_ROOT / "JPEGImages"


TARGET_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}


# ============================================================
# LECTURE D'UNE ANNOTATION VOC
# ============================================================

def read_voc_annotation(xml_path):
    """
    Lit une annotation Pascal VOC.

    Retourne la liste des classes présentes dans l'image.
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    objects = []

    for obj in root.findall("object"):

        name_element = obj.find("name")

        if name_element is None:
            continue

        class_name = name_element.text.strip()

        objects.append(class_name)

    return objects


# ============================================================
# ANALYSE DU DATASET
# ============================================================

def main():

    print("=" * 60)
    print("ANALYSE DU DATASET PASCAL VOC 2007 - TEST")
    print("=" * 60)

    # Vérification des dossiers
    if not ANNOTATIONS_DIR.exists():
        print(f"\nERREUR : dossier introuvable : {ANNOTATIONS_DIR}")
        return

    if not IMAGES_DIR.exists():
        print(f"\nERREUR : dossier introuvable : {IMAGES_DIR}")
        return

    # Récupération des fichiers
    xml_files = sorted(ANNOTATIONS_DIR.glob("*.xml"))
    image_files = sorted(IMAGES_DIR.glob("*.jpg"))

    print(f"\nNombre d'images : {len(image_files)}")
    print(f"Nombre d'annotations XML : {len(xml_files)}")

    # Compteurs
    object_counter = Counter()
    image_counter = Counter()

    # Nombre d'images contenant plusieurs classes étudiées
    multi_class_images = 0

    # Images contenant au moins une classe étudiée
    target_images = 0

    # XML problématiques
    invalid_xml = []

    # ========================================================
    # PARCOURS DES ANNOTATIONS
    # ========================================================

    for xml_path in xml_files:

        try:
            classes = read_voc_annotation(xml_path)

        except Exception as error:
            invalid_xml.append(
                (xml_path.name, str(error))
            )
            continue

        # Compter chaque objet
        for class_name in classes:
            object_counter[class_name] += 1

        # Classes différentes présentes dans cette image
        unique_classes = set(classes)

        # Classes étudiées présentes dans cette image
        target_classes_in_image = (
            unique_classes & TARGET_CLASSES
        )

        if target_classes_in_image:

            target_images += 1

            # Une image contenant au moins deux classes étudiées
            if len(target_classes_in_image) >= 2:
                multi_class_images += 1

            # Compter les images contenant chaque classe
            for class_name in target_classes_in_image:
                image_counter[class_name] += 1

    # ========================================================
    # AFFICHAGE DES RÉSULTATS
    # ========================================================

    print("\n" + "=" * 60)
    print("1. NOMBRE D'OBJETS PAR CLASSE")
    print("=" * 60)

    for class_name in sorted(object_counter):
        print(
            f"{class_name:<15} : "
            f"{object_counter[class_name]:>6}"
        )

    print("\n" + "=" * 60)
    print("2. NOMBRE D'IMAGES PAR CLASSE ÉTUDIÉE")
    print("=" * 60)

    for class_name in sorted(TARGET_CLASSES):
        print(
            f"{class_name:<15} : "
            f"{image_counter[class_name]:>6} images"
        )

    print("\n" + "=" * 60)
    print("3. RÉSUMÉ DES CLASSES ÉTUDIÉES")
    print("=" * 60)

    print(
        f"Images contenant au moins une classe étudiée : "
        f"{target_images}"
    )

    print(
        f"Images contenant au moins deux classes étudiées : "
        f"{multi_class_images}"
    )

    print("\n" + "=" * 60)
    print("4. CLASSES ÉTUDIÉES")
    print("=" * 60)

    for class_name in sorted(TARGET_CLASSES):
        print(f"- {class_name}")

    print("\n" + "=" * 60)
    print("5. VÉRIFICATION DES FICHIERS XML")
    print("=" * 60)

    if invalid_xml:
        print(
            f"ATTENTION : {len(invalid_xml)} "
            f"fichiers XML problématiques."
        )

        for filename, error in invalid_xml[:10]:
            print(f"- {filename} : {error}")

    else:
        print("Tous les fichiers XML ont été lus correctement.")

    print("\n" + "=" * 60)
    print("FIN DE L'ANALYSE")
    print("=" * 60)


if __name__ == "__main__":
    main()