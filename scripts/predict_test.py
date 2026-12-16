import pandas as pd
import torch
import sys
from src.preprocess import DataConfig, build_dataloaders, ID_TO_LABEL
from src.models.resnet import ResNet18, ResNet34, ResNet50

def main():
    data = build_dataloaders(DataConfig())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    MODELS = {
        "resnet18": ResNet18,
        "resnet34": ResNet34,
        "resnet50": ResNet50,
    }

    name = sys.argv[1]
    model = MODELS[name]().to(device)
    model.load_state_dict(torch.load(f"outputs/checkpoints/{name}_best.pt", map_location=device))
    model.eval()

    results = []
    with torch.no_grad():
        for images, image_ids in data["test_loader"]:
            preds = model(images.to(device)).argmax(dim=1).tolist()
            for image_id, p in zip(image_ids, preds):
                results.append({"image_id": image_id, "label": ID_TO_LABEL[p]})

    pd.DataFrame(results).to_csv(f"outputs/submissions/{name}_submission.csv", index=False)
    print(f"Saved {len(results)} predictions")

if __name__ == "__main__":
    main()