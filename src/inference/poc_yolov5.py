import torch


# Charger le modèle YOLOv5 pré-entraîné
model = torch.hub.load(
    "ultralytics/yolov5",
    "yolov5s",
    pretrained=True
)

# Utiliser le CPU
model.to("cpu")

# Image de test
image = "https://ultralytics.com/images/zidane.jpg"

# Effectuer la détection
results = model(image)

# Afficher les résultats dans le terminal
results.print()

# Afficher les résultats graphiquement
results.show()