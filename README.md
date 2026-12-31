# Top-View Scene Classification

A deep learning project that classifies top-view scene images into 11 classes, built with PyTorch for the **FCIS 2026 Neural Networks** Kaggle competition. It includes a Streamlit GUI.

## Highlights
- 11 classes: baseball field, beach, dense residential, farmland, forest, harbor, medium residential, parking lot, river, sparse residential and storage tanks
- 11,476 labeled training images and 1,100 test images (256×256)
- Models built from scratch (VGG16, GoogLeNet, ResNet, Vision Transformer) and a pretrained ensemble

## App Features
- **Predict:** upload a top-view photo and classify it with ResNet-18, GoogLeNet or ViT
- **Compare CSVs:** compare two prediction files

## Results

| Model | Training | Kaggle public score |
|---|---|---|
| Ensemble (ConvNeXt-Tiny, ConvNeXt-Small, EfficientNetV2-S, Swin-T) | Pretrained | **0.99272** |
| GoogLeNet | From scratch | 0.97636 |
| ResNet-18 | From scratch | 0.96363 |
| ResNet-34 | From scratch | 0.96000 |
| ResNet-50 | From scratch | 0.94545 |
| Vision Transformer | From scratch | 0.90545 |
| VGG16 | From scratch | 0.83818 |

## Tech Stack
Python, PyTorch, Streamlit

## How to Run

1. Clone the repository and open its folder:
   ```bash
   git clone <repo-url>
   cd <project-folder>
   ```
2. Install the dependencies:
   ```bash
   pip install torch torchvision streamlit pillow pandas
   ```
3. Start the app:
   ```bash
   streamlit run app_gui.py
   ```

Streamlit opens the app in your browser, usually at http://localhost:8501.
