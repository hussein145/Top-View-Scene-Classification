import os
import sys
import torch
from src.preprocess import DataConfig, build_dataloaders
from src.models.resnet import ResNet18, ResNet50, ResNet34

MODELS = {"resnet18": ResNet18,
            "resnet50": ResNet50,
            "resnet34":ResNet34}          # add each new model here

name = sys.argv[1]
data = build_dataloaders(DataConfig())
device = "cuda" if torch.cuda.is_available() else "cpu"

model = MODELS[name]().to(device)
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

os.makedirs("outputs/checkpoints", exist_ok=True)
loader = data["train_loader"]
print("Training on", device)

model.train()
for epoch in range(10):
    for i, (images, labels) in enumerate(loader, 1):
        optimizer.zero_grad()
        loss_fn(model(images.to(device)), labels.to(device)).backward()
        optimizer.step()
        print(f"epoch {epoch + 1}/10, batch {i}/{len(loader)}", end="\r", flush=True)
    torch.save(model.state_dict(), f"outputs/checkpoints/{name}_best.pt")
    print(f"\nepoch {epoch + 1} saved")
