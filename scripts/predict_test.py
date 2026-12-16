import pandas as pd
import torch
from src.preprocess import DataConfig, build_dataloaders, ID_TO_LABEL
from src.models.resnet import ResNet18, ResNet34, ResNet50   # change "resnet" to your file's name

data = build_dataloaders(DataConfig())
device = "cuda" if torch.cuda.is_available() else "cpu"

model = ResNet18().to(device)
model.load_state_dict(torch.load("outputs/checkpoints/resnet18_best.pt", map_location=device))
model.eval()

results = []
with torch.no_grad():
    for images, image_ids in data["test_loader"]:
        preds = model(images.to(device)).argmax(dim=1).tolist()
        for image_id, p in zip(image_ids, preds):
            results.append({"image_id": image_id, "label": ID_TO_LABEL[p]})

pd.DataFrame(results).to_csv("outputs/submissions/submission.csv", index=False)
print(f"Saved {len(results)} predictions")