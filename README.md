# Sago Pearl Classification

A deep learning project to classify sago pearls into **flavoured** and **unflavoured** categories using PyTorch and EfficientNet-B0.

## Project Overview
This project provides a complete pipeline for sago pearl classification:
- **Data Preparation**: Organizing raw images into a structured dataset.
- **Training**: Fine-tuning a pre-trained EfficientNet-B0 model.
- **Inference**: Predicting the class of new sago pearl images.

## Setup

### Prerequisites
- Python 3.8+
- PyTorch
- Torchvision
- Scikit-learn
- Pillow (PIL)

Install dependencies:
```bash
pip install torch torchvision scikit-learn pillow
```

## How to Use

### 1. Prepare the Data
Ensure your raw images are available and update the `BASE_PATH` in `prepare_data.py` if necessary. Then run:
```bash
python prepare_data.py
```
This creates the `sago_dataset/` folder.

### 2. Train the Model
To train the model from scratch:
```bash
python train.py
```
The best model weights will be saved as `sago_model.pth`.

### 3. Run Predictions
To classify a specific image:
```bash
python predict.py "path/to/image.jpg"
```

## Model Details
- **Architecture**: EfficientNet-B0
- **Classes**: `flavoured`, `unflavoured`
- **Input Size**: 224x224
- **Training**: 20 epochs with Adam optimizer and CrossEntropyLoss.

## License
MIT
