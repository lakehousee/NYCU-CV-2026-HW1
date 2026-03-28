import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from PIL import Image
import pandas as pd
import os

NUM_CLASSES = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Class mapping
train_dataset = ImageFolder('data/train')
idx_to_class = {v: int(k) for k, v in train_dataset.class_to_idx.items()}

# Model
model = torchvision.models.resnet101(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(model.fc.in_features, NUM_CLASSES)
)
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model = model.to(device)
model.eval()

# Test transforms
test_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Predictions
test_dir = 'data/test'
test_images = sorted(os.listdir(test_dir))
predictions = []

with torch.no_grad():
    for img_name in test_images:
        img_path = os.path.join(test_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        img_tensor = test_transforms(img).unsqueeze(0).to(device)
        output = model(img_tensor)
        _, predicted = output.max(1)
        predictions.append({
            'image_name': img_name.replace('.jpg', ''),
            'pred_label': idx_to_class[predicted.item()]
        })

df = pd.DataFrame(predictions)
df.to_csv('prediction.csv', index=False)
print(f"Done! {len(predictions)} predictions saved.")
print(df.head(10))