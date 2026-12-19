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
    val_loader = data["val_loader"]
    best_acc = 0.0

    print(f"training size: {len(train_loader.dataset)} | testing size: {len(val_loader.dataset)}")
    print(f"Training {name} on {device} for {epochs} epochs")

    for epoch in range(epochs):
        # ---------------- Train ----------------
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)   # weight by batch size
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()

        # ---------------- Validation ----------------
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.inference_mode():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                val_loss += loss_fn(outputs, labels).item() * labels.size(0)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total
        val_loss /= val_total
        val_acc = val_correct / val_total

        status = ""
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"outputs/checkpoints/{name}_best.pt")
            status = " -> new best saved!"

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.2%} | "
            f"val_loss: {val_loss:.4f} | val_acc: {val_acc:.2%} | "
            f"lr: {scheduler.get_last_lr()[0]:.6f}{status}"
        )

    print(f"Best validation accuracy: {best_acc:.2%}")

if __name__ == "__main__":
    main()