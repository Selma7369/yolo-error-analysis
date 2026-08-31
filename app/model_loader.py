"""
Chargement des modèles pour l'inférence en direct dans l'interface.

Reprend EXACTEMENT la méthode de chargement et les paramètres utilisés dans
run_yolov5.py / run_yolov8.py, pour garantir la cohérence avec le protocole
expérimental (mêmes poids, même résolution, même seuil de confiance/IoU).
"""

from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(".")

YOLOV5_WEIGHTS = PROJECT_ROOT / "yolov5s.pt"
YOLOV8_WEIGHTS = PROJECT_ROOT / "yolov8n.pt"

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.45  # utilisé explicitement pour YOLOv8 ; valeur par défaut pour YOLOv5


@st.cache_resource
def load_yolov5_model():
    """Charge YOLOv5s — identique à run_yolov5.py."""
    import torch

    if not YOLOV5_WEIGHTS.exists():
        raise FileNotFoundError(f"Poids YOLOv5 introuvables : {YOLOV5_WEIGHTS}")

    model = torch.hub.load(
        "ultralytics/yolov5",
        "custom",
        path=str(YOLOV5_WEIGHTS),
        force_reload=False,
    )
    model.conf = CONFIDENCE_THRESHOLD
    model.imgsz = IMAGE_SIZE
    return model


@st.cache_resource
def load_yolov8_model():
    """Charge YOLOv8n — identique à run_yolov8.py."""
    from ultralytics import YOLO

    if not YOLOV8_WEIGHTS.exists():
        raise FileNotFoundError(f"Poids YOLOv8 introuvables : {YOLOV8_WEIGHTS}")

    return YOLO(str(YOLOV8_WEIGHTS))


def run_inference(model_name: str, image):
    """
    Lance l'inférence sur une image PIL et retourne une liste de détections :
    [{"class_name": str, "confidence": float, "box": (x1,y1,x2,y2)}, ...]

    Utilise exactement les mêmes paramètres (conf=0.25, imgsz=640,
    iou=0.45 pour YOLOv8) que le pipeline d'évaluation par lots.
    """
    detections = []

    if model_name == "yolov5":
        model = load_yolov5_model()
        results = model(image, size=IMAGE_SIZE)
        predictions = results.pandas().xyxy[0]

        for _, row in predictions.iterrows():
            detections.append(
                {
                    "class_name": row["name"],
                    "confidence": float(row["confidence"]),
                    "box": (
                        float(row["xmin"]),
                        float(row["ymin"]),
                        float(row["xmax"]),
                        float(row["ymax"]),
                    ),
                }
            )

    elif model_name == "yolov8":
        model = load_yolov8_model()
        results = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            iou=NMS_IOU_THRESHOLD,
            verbose=False,
        )
        result = results[0]

        if result.boxes is not None:
            boxes = result.boxes
            for i in range(len(boxes)):
                class_id = int(boxes.cls[i].item())
                detections.append(
                    {
                        "class_name": model.names[class_id],
                        "confidence": float(boxes.conf[i].item()),
                        "box": tuple(boxes.xyxy[i].tolist()),
                    }
                )

    return detections
