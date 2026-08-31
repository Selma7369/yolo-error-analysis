from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET


# ============================================================
# CONFIGURATION
# ============================================================

VOC_ROOT = Path("data/VOC2007/test")

ANNOTATIONS_DIR = VOC_ROOT / "Annotations"
IMAGES_DIR = VOC_ROOT / "JPEGImages"

SUBSET_FILE = Path("splits/test_subset_500.txt")

TARGET_CLASSES = [
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
]


# ============================================================
# LECTURE DES CLASSES D'UNE IMAGE
# ============================================================

def read_annotation(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    classes_in_image = set()
    object_counter = Counter()

    for obj in root.findall("object"):

        name_element = obj.find("name")

        if name_element is None:
            continue

        class_name = name_element.text.strip()

        if class_name in TARGET_CLASSES:

            classes_in_image.add(class_name)
            object_counter[class_name] += 1

    return classes_in_image, object_counter


# ============================================================
# ANALYSE D'UNE LISTE D'IMAGES
# ============================================================

def analyze_ids(ids):

    image_counter = Counter()
    object_counter = Counter()

    for image_id in ids:

        xml_path = (
            ANNOTATIONS_DIR /
            f"{image_id}.xml"
        )

        classes_in_image, objects = read_annotation(
            xml_path
        )

        for class_name in classes_in_image:
            image_counter[class_name] += 1

        for class_name, count in objects.items():
            object_counter[class_name] += count

    return image_counter, object_counter


# ============================================================
# AFFICHAGE
# ============================================================

def print_statistics(title, image_counter, object_counter):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(
        f"\n{'Classe':<15}"
        f"{'Images':>10}"
        f"{'% images':>12}"
        f"{'Objets':>10}"
    )

    print("-" * 50)

    for class_name in TARGET_CLASSES:

        images = image_counter[class_name]
        objects = object_counter[class_name]

        print(
            f"{class_name:<15}"
            f"{images:>10}"
            f"{'':>4}"
            f"{images:>5}"
            f"{'':>3}"
            f"{objects:>10}"
        )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print("VALIDATION DU SOUS-ENSEMBLE VOC2007 TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # Vérifier le fichier de sélection
    # --------------------------------------------------------

    if not SUBSET_FILE.exists():

        print(
            f"\nERREUR : fichier introuvable : "
            f"{SUBSET_FILE}"
        )

        return

    # --------------------------------------------------------
    # Lire les IDs
    # --------------------------------------------------------

    with open(
        SUBSET_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        subset_ids = [
            line.strip()
            for line in file
            if line.strip()
        ]

    # --------------------------------------------------------
    # Vérification du nombre d'images
    # --------------------------------------------------------

    print(
        f"\nNombre d'images dans le sous-ensemble : "
        f"{len(subset_ids)}"
    )

    if len(subset_ids) != 500:

        print(
            "ERREUR : le sous-ensemble ne contient "
            "pas exactement 500 images."
        )

        return

    print("[OK] 500 images")

    # --------------------------------------------------------
    # Vérification des doublons
    # --------------------------------------------------------

    unique_ids = set(subset_ids)

    print(
        f"Nombre d'IDs uniques : "
        f"{len(unique_ids)}"
    )

    if len(unique_ids) != 500:

        print(
            "ERREUR : des doublons sont présents."
        )

        return

    print("[OK] Aucun doublon")

    # --------------------------------------------------------
    # Vérification des fichiers
    # --------------------------------------------------------

    missing_images = []
    missing_annotations = []

    for image_id in subset_ids:

        image_path = (
            IMAGES_DIR /
            f"{image_id}.jpg"
        )

        xml_path = (
            ANNOTATIONS_DIR /
            f"{image_id}.xml"
        )

        if not image_path.exists():
            missing_images.append(image_id)

        if not xml_path.exists():
            missing_annotations.append(image_id)

    print(
        f"\nImages manquantes : "
        f"{len(missing_images)}"
    )

    print(
        f"Annotations manquantes : "
        f"{len(missing_annotations)}"
    )

    if missing_images:
        print(
            "\nIDs des images manquantes :"
        )

        for image_id in missing_images:
            print(image_id)

        return

    if missing_annotations:
        print(
            "\nIDs des annotations manquantes :"
        )

        for image_id in missing_annotations:
            print(image_id)

        return

    print("[OK] Toutes les images existent")
    print("[OK] Toutes les annotations existent")

    # --------------------------------------------------------
    # Analyser le dataset TEST complet
    # --------------------------------------------------------

    print(
        "\nAnalyse du dataset TEST complet..."
    )

    all_xml_files = sorted(
        ANNOTATIONS_DIR.glob("*.xml")
    )

    all_ids = [
        xml_path.stem
        for xml_path in all_xml_files
    ]

    full_image_counts, full_object_counts = analyze_ids(
        all_ids
    )

    # --------------------------------------------------------
    # Analyser le sous-ensemble
    # --------------------------------------------------------

    print(
        "Analyse du sous-ensemble..."
    )

    subset_image_counts, subset_object_counts = analyze_ids(
        subset_ids
    )

    # --------------------------------------------------------
    # Afficher les statistiques
    # --------------------------------------------------------

    print_statistics(
        "DATASET TEST COMPLET",
        full_image_counts,
        full_object_counts
    )

    print_statistics(
        "SOUS-ENSEMBLE DE 500 IMAGES",
        subset_image_counts,
        subset_object_counts
    )

    # --------------------------------------------------------
    # Comparaison des proportions
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMPARAISON DES PROPORTIONS")
    print("=" * 70)

    full_count = len(all_ids)
    subset_count = len(subset_ids)

    print(
        f"\n{'Classe':<15}"
        f"{'Test complet':>15}"
        f"{'Sous-ensemble':>18}"
        f"{'Écart':>12}"
    )

    print("-" * 65)

    for class_name in TARGET_CLASSES:

        full_percentage = (
            full_image_counts[class_name]
            / full_count
            * 100
        )

        subset_percentage = (
            subset_image_counts[class_name]
            / subset_count
            * 100
        )

        difference = (
            subset_percentage
            - full_percentage
        )

        print(
            f"{class_name:<15}"
            f"{full_percentage:>13.2f}%"
            f"{subset_percentage:>16.2f}%"
            f"{difference:>10.2f}%"
        )

    # --------------------------------------------------------
    # Vérification des minima
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("VÉRIFICATION DES MINIMA")
    print("=" * 70)

    minimum = 30

    all_ok = True

    for class_name in TARGET_CLASSES:

        count = subset_image_counts[class_name]

        if count >= minimum:

            print(
                f"[OK] {class_name:<12} "
                f"{count} >= {minimum}"
            )

        else:

            print(
                f"[ERREUR] {class_name:<12} "
                f"{count} < {minimum}"
            )

            all_ok = False

    # --------------------------------------------------------
    # Résultat final
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    if all_ok:

        print(
            "VALIDATION STATISTIQUE : OK"
        )

        print(
            "\nLe sous-ensemble de 500 images "
            "respecte les contraintes définies."
        )

    else:

        print(
            "VALIDATION STATISTIQUE : ERREUR"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()