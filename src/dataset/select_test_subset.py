from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import random


# ============================================================
# CONFIGURATION
# ============================================================

VOC_ROOT = Path("data/VOC2007/test")

ANNOTATIONS_DIR = VOC_ROOT / "Annotations"
IMAGES_DIR = VOC_ROOT / "JPEGImages"

SPLITS_DIR = Path("splits")
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = SPLITS_DIR / "test_subset_500.txt"


# ============================================================
# CLASSES ÉTUDIÉES
# ============================================================

TARGET_CLASSES = [
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
]


# ============================================================
# PARAMÈTRES
# ============================================================

TARGET_SIZE = 500

RANDOM_SEED = 42

# Minimum global souhaité pour chaque classe.
MIN_IMAGES_PER_CLASS = 30

# Composition souhaitée des scènes.
#
# Groupe 1 :
# exactement 1 classe étudiée
#
# Groupe 2 :
# exactement 2 classes étudiées
#
# Groupe 3 :
# au moins 3 classes étudiées

TARGET_SINGLE_CLASS = 300
TARGET_TWO_CLASSES = 150
TARGET_THREE_PLUS_CLASSES = 50


# ============================================================
# LECTURE DES ANNOTATIONS
# ============================================================

def read_image_classes(xml_path):
    """
    Retourne l'ensemble des classes étudiées
    présentes dans une image.
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    classes = set()

    for obj in root.findall("object"):

        name_element = obj.find("name")

        if name_element is None:
            continue

        class_name = name_element.text.strip()

        if class_name in TARGET_CLASSES:
            classes.add(class_name)

    return sorted(classes)


# ============================================================
# CHARGEMENT DES CANDIDATS
# ============================================================

def load_candidates():

    candidates = {}

    xml_files = sorted(
        ANNOTATIONS_DIR.glob("*.xml")
    )

    for xml_path in xml_files:

        image_id = xml_path.stem

        image_path = IMAGES_DIR / f"{image_id}.jpg"

        if not image_path.exists():
            continue

        classes = read_image_classes(xml_path)

        # L'image doit contenir au moins une classe étudiée.
        if classes:

            candidates[image_id] = classes

    return candidates


# ============================================================
# CLASSIFICATION DES IMAGES PAR COMPLEXITÉ
# ============================================================

def classify_candidates(candidates):

    single_class = []
    two_classes = []
    three_plus_classes = []

    for image_id, classes in candidates.items():

        number_of_classes = len(classes)

        if number_of_classes == 1:

            single_class.append(image_id)

        elif number_of_classes == 2:

            two_classes.append(image_id)

        else:

            three_plus_classes.append(image_id)

    return (
        single_class,
        two_classes,
        three_plus_classes
    )


# ============================================================
# COMPTAGE DES CLASSES
# ============================================================

def count_classes(
    selected_ids,
    candidates
):

    counts = Counter()

    for image_id in selected_ids:

        for class_name in candidates[image_id]:

            counts[class_name] += 1

    return counts


# ============================================================
# SCORE D'UNE IMAGE
# ============================================================

def calculate_need_score(
    image_id,
    candidates,
    counts
):
    """
    Donne un score à une image selon les classes
    qu'elle permet de couvrir.

    Une classe qui a encore peu d'images
    donne davantage de points.

    Cela permet d'éviter de sélectionner
    uniquement des images contenant person.
    """

    score = 0.0

    for class_name in candidates[image_id]:

        current = counts[class_name]

        # Plus une classe est peu représentée, plus elle est prioritaire.
        score += 1.0 / (1.0 + current)

    return score


# ============================================================
# SÉLECTION D'UN GROUPE
# ============================================================

def select_from_group(
    candidate_ids,
    number_to_select,
    candidates,
    selected,
    counts,
    rng
):
    """
    Sélectionne exactement number_to_select nouvelles images
    dans un groupe.

    La sélection favorise les classes encore peu représentées,
    tout en restant reproductible grâce au seed.
    """

    available = sorted(candidate_ids)

    # Nombre d'images ajoutées pendant CETTE phase.
    added = 0

    while (
        added < number_to_select
        and available
    ):

        # ----------------------------------------------------
        # Calcul des scores
        # ----------------------------------------------------

        scored = []

        for image_id in sorted(available):

            score = calculate_need_score(
                image_id,
                candidates,
                counts
            )

            scored.append(
                (score, image_id)
            )

        if not scored:
            break

        # ----------------------------------------------------
        # Trouver le meilleur score
        # ----------------------------------------------------

        max_score = max(
            score
            for score, _ in scored
        )

        best_ids = [
            image_id
            for score, image_id in scored
            if score == max_score
        ]

        # ----------------------------------------------------
        # Choix reproductible
        # ----------------------------------------------------

        chosen_id = rng.choice(
            best_ids
        )

        # ----------------------------------------------------
        # Ajouter l'image
        # ----------------------------------------------------

        selected.add(chosen_id)
        available.remove(chosen_id)

        # ----------------------------------------------------
        # Mettre à jour les compteurs
        # ----------------------------------------------------

        for class_name in candidates[chosen_id]:

            counts[class_name] += 1

        added += 1

    # --------------------------------------------------------
    # Vérification
    # --------------------------------------------------------

    if added < number_to_select:

        raise RuntimeError(
            f"Impossible de sélectionner "
            f"{number_to_select} images dans ce groupe. "
            f"Seulement {added} disponibles."
        )

    return selected, counts


# ============================================================
# VÉRIFICATION DES MINIMA
# ============================================================

def minimums_are_respected(counts):

    for class_name in TARGET_CLASSES:

        if (
            counts[class_name]
            < MIN_IMAGES_PER_CLASS
        ):

            return False

    return True


# ============================================================
# SÉLECTION PRINCIPALE
# ============================================================

def select_subset(candidates):

    rng = random.Random(
        RANDOM_SEED
    )

    (
        single_class,
        two_classes,
        three_plus_classes
    ) = classify_candidates(
        candidates
    )

    print("\nDisponibilité par complexité :")

    print(
        f"Images avec exactement 1 classe : "
        f"{len(single_class)}"
    )

    print(
        f"Images avec exactement 2 classes : "
        f"{len(two_classes)}"
    )

    print(
        f"Images avec 3 classes ou plus : "
        f"{len(three_plus_classes)}"
    )

    # --------------------------------------------------------
    # Vérification de la faisabilité
    # --------------------------------------------------------

    if len(single_class) < TARGET_SINGLE_CLASS:

        raise RuntimeError(
            "Pas assez d'images avec exactement "
            "1 classe étudiée."
        )

    if len(two_classes) < TARGET_TWO_CLASSES:

        raise RuntimeError(
            "Pas assez d'images avec exactement "
            "2 classes étudiées."
        )

    if (
        len(three_plus_classes)
        < TARGET_THREE_PLUS_CLASSES
    ):

        raise RuntimeError(
            "Pas assez d'images avec "
            "3 classes ou plus."
        )

    # --------------------------------------------------------
    # Sélection
    # --------------------------------------------------------

    selected = set()

    counts = Counter()

    # --------------------------------------------------------
    # Groupe 1
    # --------------------------------------------------------

    print(
        "\nSélection du groupe 1 "
        "(exactement 1 classe)..."
    )

    (
        selected,
        counts
    ) = select_from_group(
        single_class,
        TARGET_SINGLE_CLASS,
        candidates,
        selected,
        counts,
        rng
    )

    # --------------------------------------------------------
    # Groupe 2
    # --------------------------------------------------------

    print(
        "Sélection du groupe 2 "
        "(exactement 2 classes)..."
    )

    (
        selected,
        counts
    ) = select_from_group(
        two_classes,
        TARGET_TWO_CLASSES,
        candidates,
        selected,
        counts,
        rng
    )

    # --------------------------------------------------------
    # Groupe 3
    # --------------------------------------------------------

    print(
        "Sélection du groupe 3 "
        "(3 classes ou plus)..."
    )

    (
        selected,
        counts
    ) = select_from_group(
        three_plus_classes,
        TARGET_THREE_PLUS_CLASSES,
        candidates,
        selected,
        counts,
        rng
    )

    # --------------------------------------------------------
    # Vérification
    # --------------------------------------------------------

    if len(selected) != TARGET_SIZE:

        raise RuntimeError(
            f"{len(selected)} images sélectionnées "
            f"au lieu de {TARGET_SIZE}."
        )

    # --------------------------------------------------------
    # Vérification des minima
    # --------------------------------------------------------

    if not minimums_are_respected(counts):

        print(
            "\nATTENTION : certains minima "
            "ne sont pas atteints."
        )

        for class_name in TARGET_CLASSES:

            print(
                f"{class_name:<15} : "
                f"{counts[class_name]}"
            )

        raise RuntimeError(
            "Les minima par classe ne sont "
            "pas respectés."
        )

    return sorted(selected)


# ============================================================
# STATISTIQUES FINALES
# ============================================================

def compute_statistics(
    selected_ids,
    candidates
):

    image_counts = Counter()

    object_counts = Counter()

    single_count = 0
    two_count = 0
    three_plus_count = 0

    for image_id in selected_ids:

        classes = candidates[image_id]

        number_of_classes = len(classes)

        if number_of_classes == 1:

            single_count += 1

        elif number_of_classes == 2:

            two_count += 1

        else:

            three_plus_count += 1

        # ----------------------------------------------------
        # Images par classe
        # ----------------------------------------------------

        for class_name in classes:

            image_counts[class_name] += 1

        # ----------------------------------------------------
        # Objets par classe
        # ----------------------------------------------------

        xml_path = (
            ANNOTATIONS_DIR
            / f"{image_id}.xml"
        )

        tree = ET.parse(xml_path)
        root = tree.getroot()

        for obj in root.findall("object"):

            name_element = obj.find("name")

            if name_element is None:
                continue

            class_name = name_element.text.strip()

            if class_name in TARGET_CLASSES:

                object_counts[class_name] += 1

    return (
        image_counts,
        object_counts,
        single_count,
        two_count,
        three_plus_count
    )


# ============================================================
# SAUVEGARDE
# ============================================================

def save_ids(selected_ids):

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for image_id in selected_ids:

            file.write(
                f"{image_id}\n"
            )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 70)
    print(
        "SÉLECTION PAR COMPLEXITÉ "
        "DU SOUS-ENSEMBLE VOC2007 TEST"
    )
    print("=" * 70)

    print(
        f"\nSeed : {RANDOM_SEED}"
    )

    print(
        f"Taille cible : {TARGET_SIZE}"
    )

    print(
        f"Minimum par classe : "
        f"{MIN_IMAGES_PER_CLASS}"
    )

    print(
        "\nComposition cible :"
    )

    print(
        f"1 classe      : "
        f"{TARGET_SINGLE_CLASS}"
    )

    print(
        f"2 classes     : "
        f"{TARGET_TWO_CLASSES}"
    )

    print(
        f"3+ classes    : "
        f"{TARGET_THREE_PLUS_CLASSES}"
    )

    # --------------------------------------------------------
    # Vérification des dossiers
    # --------------------------------------------------------

    if not ANNOTATIONS_DIR.exists():

        raise FileNotFoundError(
            f"Dossier introuvable : "
            f"{ANNOTATIONS_DIR}"
        )

    if not IMAGES_DIR.exists():

        raise FileNotFoundError(
            f"Dossier introuvable : "
            f"{IMAGES_DIR}"
        )

    # --------------------------------------------------------
    # Chargement
    # --------------------------------------------------------

    candidates = load_candidates()

    print(
        f"\nNombre d'images candidates : "
        f"{len(candidates)}"
    )

    # --------------------------------------------------------
    # Disponibilité des classes
    # --------------------------------------------------------

    available_counts = Counter()

    for classes in candidates.values():

        for class_name in classes:

            available_counts[class_name] += 1

    print(
        "\nImages disponibles par classe :"
    )

    for class_name in TARGET_CLASSES:

        print(
            f"{class_name:<15} : "
            f"{available_counts[class_name]}"
        )

    # --------------------------------------------------------
    # Sélection
    # --------------------------------------------------------

    selected_ids = select_subset(
        candidates
    )

    # --------------------------------------------------------
    # Statistiques
    # --------------------------------------------------------

    (
        image_counts,
        object_counts,
        single_count,
        two_count,
        three_plus_count
    ) = compute_statistics(
        selected_ids,
        candidates
    )

    # --------------------------------------------------------
    # Affichage
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RÉSULTAT FINAL")
    print("=" * 70)

    print(
        f"\nNombre d'images sélectionnées : "
        f"{len(selected_ids)}"
    )

    print(
        "\nComposition par complexité :"
    )

    print(
        f"Exactement 1 classe : "
        f"{single_count}"
    )

    print(
        f"Exactement 2 classes : "
        f"{two_count}"
    )

    print(
        f"3 classes ou plus : "
        f"{three_plus_count}"
    )

    print(
        "\nNombre d'images contenant "
        "chaque classe :"
    )

    for class_name in TARGET_CLASSES:

        print(
            f"{class_name:<15} : "
            f"{image_counts[class_name]:>4}"
        )

    print(
        "\nNombre total d'objets "
        "par classe :"
    )

    for class_name in TARGET_CLASSES:

        print(
            f"{class_name:<15} : "
            f"{object_counts[class_name]:>4}"
        )

    # --------------------------------------------------------
    # Vérification des minima
    # --------------------------------------------------------

    print(
        "\nVérification des minima :"
    )

    for class_name in TARGET_CLASSES:

        count = image_counts[class_name]

        if count >= MIN_IMAGES_PER_CLASS:

            print(
                f"[OK] {class_name:<12} "
                f"{count} >= "
                f"{MIN_IMAGES_PER_CLASS}"
            )

        else:

            print(
                f"[ERREUR] {class_name:<12} "
                f"{count} < "
                f"{MIN_IMAGES_PER_CLASS}"
            )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    save_ids(
        selected_ids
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