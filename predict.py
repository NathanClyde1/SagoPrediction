import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys
import os

# Config
MODEL_PATH = 'sago_model.pth'
CLASSES = ['flavoured', 'unflavoured']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    model = models.efficientnet_b0()
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def predict(image_path):
    model = load_model()
    
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    try:
        img = Image.open(image_path).convert('RGB')
        img_t = preprocess(img)
        batch_t = torch.unsqueeze(img_t, 0).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(batch_t)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        class_name = CLASSES[predicted.item()]
        conf_score = confidence.item()
        
        return class_name, conf_score
    except Exception as e:
        return f"Error: {str(e)}", 0.0

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
    else:
        img_path = sys.argv[1]
        if not os.path.exists(img_path):
            print(f"File not found: {img_path}")
        else:
            label, confidence = predict(img_path)
            print(f"Prediction: {label.capitalize()} Sago")
            print(f"Confidence: {confidence * 100:.1f}%")
            
            if confidence < 0.80:
                print("Warning: Low confidence prediction. Please verify visually.")
