from pathlib import Path
import xml.etree.ElementTree as ET


# ============================================================
# CONFIGURATION
# ============================================================

TRAINVAL_ROOT = Path("data/VOC2007/trainval")

SPLIT_FILE = Path(
    "splits/trainval_dev_20.txt"
)

JPEG_DIR = (
    TRAINVAL_ROOT
    / "JPEGImages"
)

ANNOTATION_DIR = (
    TRAINVAL_ROOT
    / "Annotations"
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
# VERIFICATION XML
# ============================================================

def check_xml(xml_path):

    try:

        tree = ET.parse(xml_path)

        root = tree.getroot()

        if root.tag != "annotation":

            return False, (
                f"racine XML inattendue : "
                f"{root.tag}"
            )

        objects = root.findall("object")

        if not objects:

            return False, "aucun objet"

        return True, len(objects)

    except ET.ParseError as error:

        return False, (
            f"XML invalide : {error}"
        )

    except Exception as error:

        return False, str(error)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print(
        "VALIDATION DU SOUS-ENSEMBLE "
        "DE DÉVELOPPEMENT VOC2007 TRAINVAL"
    )
    print("=" * 70)

    ids = load_ids()

    print(
        f"\nNombre d'images dans le sous-ensemble : "
        f"{len(ids)}"
    )

    # --------------------------------------------------------
    # Vérification du nombre d'IDs
    # --------------------------------------------------------

    if len(ids) != 20:

        print(
            f"[ATTENTION] 20 IDs attendus, "
            f"{len(ids)} trouvés"
        )

    else:

        print("[OK] 20 IDs")

    # --------------------------------------------------------
    # Vérification des doublons
    # --------------------------------------------------------

    unique_ids = set(ids)

    print(
        f"Nombre d'IDs uniques : "
        f"{len(unique_ids)}"
    )

    if len(unique_ids) == len(ids):

        print("[OK] Aucun doublon")

    else:

        print("[ERREUR] Des doublons existent")

    # --------------------------------------------------------
    # Vérification des fichiers
    # --------------------------------------------------------

    missing_images = []
    missing_annotations = []

    invalid_xml = []

    total_objects = 0

    print("\nVérification des fichiers...")

    for image_id in ids:

        image_path = (
            JPEG_DIR
            / f"{image_id}.jpg"
        )

        xml_path = (
            ANNOTATION_DIR
            / f"{image_id}.xml"
        )

        # Image

        if not image_path.exists():

            missing_images.append(
                image_id
            )

        # Annotation

        if not xml_path.exists():

            missing_annotations.append(
                image_id
            )

        else:

            valid, result = check_xml(
                xml_path
            )

            if not valid:

                invalid_xml.append(
                    (image_id, result)
                )

            else:

                total_objects += result

    # --------------------------------------------------------
    # Résultats fichiers
    # --------------------------------------------------------

    print(
        f"\nImages manquantes : "
        f"{len(missing_images)}"
    )

    if missing_images:

        for image_id in missing_images:

            print(
                f"  - {image_id}"
            )

    else:

        print(
            "[OK] Toutes les images existent"
        )

    print(
        f"\nAnnotations manquantes : "
        f"{len(missing_annotations)}"
    )

    if missing_annotations:

        for image_id in missing_annotations:

            print(
                f"  - {image_id}"
            )

    else:

        print(
            "[OK] Toutes les annotations existent"
        )

    # --------------------------------------------------------
    # Résultats XML
    # --------------------------------------------------------

    print(
        f"\nXML invalides : "
        f"{len(invalid_xml)}"
    )

    if invalid_xml:

        for image_id, error in invalid_xml:

            print(
                f"  - {image_id} : {error}"
            )

    else:

        print(
            "[OK] Tous les XML sont valides"
        )

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RÉSUMÉ")
    print("=" * 70)

    print(
        f"\nImages vérifiées : {len(ids)}"
    )

    print(
        f"Objets annotés au total : "
        f"{total_objects}"
    )

    if (
        not missing_images
        and not missing_annotations
        and not invalid_xml
        and len(unique_ids) == len(ids)
    ):

        print(
            "\n[OK] SOUS-ENSEMBLE TRAINVAL VALIDE"
        )

    else:

        print(
            "\n[ERREUR] Le sous-ensemble "
            "nécessite une vérification"
        )

    print(
        "\nValidation terminée."
    )

if __name__ == "__main__":
    main()