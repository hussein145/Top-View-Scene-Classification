# import torch
# from src.preprocess import DataConfig, build_dataloaders
# from src.models.resnet import ResNet18, ResNet50, ResNet34   

# data = build_dataloaders(DataConfig())
# device = "cuda" if torch.cuda.is_available() else "cpu"

# model = ResNet18().to(device)
# model.load_state_dict(torch.load("outputs/checkpoints/resnet18_best.pt", map_location=device))
# model.eval()

# correct = 0
# with torch.no_grad():
#     for images, labels in data["val_loader"]:
#         preds = model(images.to(device)).argmax(dim=1)
#         correct += (preds == labels.to(device)).sum().item()

# print(f"Validation accuracy: {correct / len(data['val_dataset']):.2%}")