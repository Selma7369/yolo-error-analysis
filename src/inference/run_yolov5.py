from pathlib import Path
import argparse
import csv

import torch


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(".")

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "VOC2007"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "yolov5s.pt"
)

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25

IOU_NMS = None

STUDIED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}

# ============================================================
# ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Inférence YOLOv5s sur DEV ou TEST"
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=["dev", "test"],
        help="Sous-ensemble à évaluer"
    )

    return parser.parse_args()


# ============================================================
# CONFIGURATION DU SPLIT
# ============================================================

def get_split_configuration(split):

    if split == "dev":

        split_file = (
            PROJECT_ROOT
            / "splits"
            / "trainval_dev_20.txt"
        )

        dataset_root = (
            DATASET_ROOT
            / "trainval"
        )

    else:

        split_file = (
            PROJECT_ROOT
            / "splits"
            / "test_subset_500.txt"
        )

        dataset_root = (
            DATASET_ROOT
            / "test"
        )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "yolov5"
        / split
        / "predictions"
    )

    return split_file, dataset_root, output_dir

# ============================================================
# CHARGEMENT DES IDS
# ============================================================

def load_ids(split_file):

    if not split_file.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {split_file}"
        )

    with open(
        split_file,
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
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    args = parse_arguments()

    split = args.split

    split_file, dataset_root, output_dir = (
        get_split_configuration(split)
    )

    print("=" * 70)
    print(
        f"INFÉRENCE YOLOv5s — {split.upper()}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Vérifications
    # --------------------------------------------------------

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Poids YOLOv5 introuvables : {MODEL_PATH}"
        )

    ids = load_ids(split_file)

    print(
        f"\nSplit : {split}"
    )

    print(
        f"Fichier de split : {split_file}"
    )

    print(
        f"Nombre d'images : {len(ids)}"
    )

    print(
        f"Poids : {MODEL_PATH}"
    )

    print(
        f"Image size : {IMAGE_SIZE}"
    )

    print(
        f"Confidence : {CONFIDENCE_THRESHOLD}"
    )

    print(
        "IoU NMS : valeur par défaut YOLOv5"
    )

    # --------------------------------------------------------
    # Charger YOLOv5
    # --------------------------------------------------------

    print("\nChargement de YOLOv5s...")

    model = torch.hub.load(
        "ultralytics/yolov5",
        "custom",
        path=str(MODEL_PATH),
        force_reload=False
    )

    # --------------------------------------------------------
    # Paramètres d'inférence
    # --------------------------------------------------------

    model.conf = CONFIDENCE_THRESHOLD

    model.imgsz = IMAGE_SIZE

    # --------------------------------------------------------
    # Préparation du dossier de sortie
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        output_dir
        / "predictions.csv"
    )

    # --------------------------------------------------------
    # Fichier CSV
    # --------------------------------------------------------

    fieldnames = [
        "image_id",
        "class_id",
        "class_name",
        "confidence",
        "xmin",
        "ymin",
        "xmax",
        "ymax"
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # ----------------------------------------------------
        # Inférence
        # ----------------------------------------------------

        total_detections = 0

        for index, image_id in enumerate(
            ids,
            start=1
        ):
            
            image_path = (
                dataset_root
                / "JPEGImages"
                / f"{image_id}.jpg"
            )

            if not image_path.exists():

                raise FileNotFoundError(
                    f"Image introuvable : {image_path}"
                )

            print(
                f"[{index:03d}/{len(ids):03d}] "
                f"{image_id}"
            )

            # -----------------------------------------------
            # Inférence
            # -----------------------------------------------

            results = model(
                str(image_path),
                size=IMAGE_SIZE
            )

            # -----------------------------------------------
            # Conversion en DataFrame
            # -----------------------------------------------

            predictions = (
                results
                .pandas()
                .xyxy[0]
            )

            # -----------------------------------------------
            # Sauvegarde
            # -----------------------------------------------

            image_detection_count = 0

            for _, detection in predictions.iterrows():

                class_name = detection["name"]

                if class_name not in STUDIED_CLASSES:
                    continue

                writer.writerow(
                    {
                        "image_id": image_id,
                        "class_id": int(
                            detection["class"]
                        ),
                        "class_name": class_name,
                        "confidence": float(
                            detection["confidence"]
                        ),
                        "xmin": float(
                            detection["xmin"]
                        ),
                        "ymin": float(
                            detection["ymin"]
                        ),
                        "xmax": float(
                            detection["xmax"]
                        ),
                        "ymax": float(
                            detection["ymax"]
                        )
                    }
                )

                image_detection_count += 1
                total_detections += 1

            print(
                f"       → "
                f"{image_detection_count} détection(s)"
            )

    print("\n" + "=" * 70)
    print("RÉSULTAT")
    print("=" * 70)

    print(
        f"\nSplit : {split}"
    )

    print(
        f"Images traitées : {len(ids)}"
    )

    print(
        f"Détections totales : "
        f"{total_detections}"
    )

    print(
        "\nPrédictions sauvegardées dans :"
    )

    print(
        f"  {csv_path}"
    )

    print(
        "\nInférence YOLOv5s terminée."
    )


if __name__ == "__main__":
    main()