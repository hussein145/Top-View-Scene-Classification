import os
import sys
import torch
from src.preprocess import DataConfig, build_dataloaders
from src.models.resnet import ResNet18, ResNet50, ResNet34

def main():
    MODELS = {
        "resnet18": ResNet18,
        "resnet34": ResNet34,
        "resnet50": ResNet50,
    }

    name = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    data = build_dataloaders(DataConfig())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MODELS[name]().to(device)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    os.makedirs("outputs/checkpoints", exist_ok=True)
    train_loader = data["train_loader"]
    print(len(train_loader.dataset))
    val_loader = data["val_loader"]
    best_acc = 0.0

    print(f"Training {name} on {device} for {epochs} epochs")

    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Evaluate on validation set before deciding whether to save
        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for images, labels in val_loader:
                preds = model(images.to(device)).argmax(dim=1)
                correct += (preds == labels.to(device)).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        status = ""
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"outputs/checkpoints/{name}_best.pt")
            status = " -> new best saved!"

        print(f"Epoch {epoch + 1}/{epochs} | val_acc: {val_acc:.2%} | lr: {scheduler.get_last_lr()[0]:.6f}{status}")

    print(f"Best validation accuracy: {best_acc:.2%}")

if __name__ == "__main__":
    main()