from pathlib import Path
import random


# ============================================================
# CONFIGURATION
# ============================================================

TRAINVAL_ROOT = Path("data/VOC2007/trainval")

IMAGESETS_FILE = (
    TRAINVAL_ROOT
    / "ImageSets"
    / "Main"
    / "trainval.txt"
)

OUTPUT_FILE = Path(
    "splits/trainval_dev_20.txt"
)

NUMBER_OF_IMAGES = 20

RANDOM_SEED = 42


# ============================================================
# LECTURE DU FICHIER TRAINVAL
# ============================================================

def load_trainval_ids():

    if not IMAGESETS_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {IMAGESETS_FILE}"
        )

    with open(
        IMAGESETS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        ids = []

        for line in file:

            line = line.strip()

            if not line:
                continue

            # Le fichier VOC Main peut contenir :
            # ID
            # ou ID + information supplémentaire.
            image_id = line.split()[0]

            ids.append(image_id)

    return ids


# ============================================================
# SÉLECTION
# ============================================================

def select_dev_images(ids):

    if len(ids) < NUMBER_OF_IMAGES:

        raise RuntimeError(
            f"Seulement {len(ids)} images disponibles."
        )

    rng = random.Random(
        RANDOM_SEED
    )

    selected_ids = rng.sample(
        ids,
        NUMBER_OF_IMAGES
    )

    # Tri pour avoir un fichier final facile à lire et parfaitement déterministe.
    selected_ids.sort()

    return selected_ids


# ============================================================
# SAUVEGARDE
# ============================================================

def save_ids(ids):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for image_id in ids:

            file.write(
                image_id + "\n"
            )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print(
        "CRÉATION DU SOUS-ENSEMBLE DE DÉVELOPPEMENT VOC2007 TRAINVAL"
    )
    print("=" * 70)

    print(
        f"\nFichier source : {IMAGESETS_FILE}"
    )

    print(
        f"Nombre d'images souhaitées : "
        f"{NUMBER_OF_IMAGES}"
    )

    print(
        f"Seed : {RANDOM_SEED}"
    )

    # --------------------------------------------------------
    # Lire les IDs
    # --------------------------------------------------------

    ids = load_trainval_ids()

    print(
        f"\nNombre d'IDs disponibles : {len(ids)}"
    )

    # --------------------------------------------------------
    # Vérifier les doublons
    # --------------------------------------------------------

    unique_ids = set(ids)

    if len(unique_ids) != len(ids):

        raise RuntimeError(
            "Des IDs en doublon ont été trouvés "
            "dans trainval.txt."
        )

    print(
        "[OK] Aucun doublon dans trainval.txt"
    )

    # --------------------------------------------------------
    # Sélection
    # --------------------------------------------------------

    selected_ids = select_dev_images(
        ids
    )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    save_ids(
        selected_ids
    )

    # --------------------------------------------------------
    # Résultat
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "RÉSULTAT"
    )

    print(
        "=" * 70
    )

    print(
        f"\nNombre d'images sélectionnées : "
        f"{len(selected_ids)}"
    )

    print(
        "\nIDs sélectionnés :"
    )

    for image_id in selected_ids:

        print(
            f"  {image_id}"
        )

    print(
        f"\nListe sauvegardée dans : "
        f"{OUTPUT_FILE}"
    )

    print(
        "\nSélection terminée avec succès."
    )


if __name__ == "__main__":
    main()