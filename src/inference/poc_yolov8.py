from ultralytics import YOLO


# Charger YOLOv8 pré-entraîné
model = YOLO("yolov8n.pt")

# Faire une détection sur une image de test
results = model("https://ultralytics.com/images/bus.jpg")

# Afficher les résultats
for result in results:
    result.show()