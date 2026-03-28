import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt

# Hyperparameter
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
EPOCHS = 20
NUM_CLASSES = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Data transforms
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    transforms.RandomErasing(p=0.25),
])

val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = ImageFolder('data/train', transform=train_transforms)
val_dataset = ImageFolder('data/val', transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Number of classes: {len(train_dataset.classes)}")

# Model
model = torchvision.models.resnet101(weights='IMAGENET1K_V1')
model.fc = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(model.fc.in_features, NUM_CLASSES)
)
model = model.to(device)

# Training
train_accs = []
val_accs = []
best_val_acc = 0.0

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# Phase 1: Freeze backbone
print("Phase 1: Only last layer is trained (Epochs 1-5)")
for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)

for epoch in range(EPOCHS):
    # Phase 2: Unfreeze backbone
    if epoch == 5:
        print("\nPhase 2: Full model is trained (from Epoch 6)")
        for param in model.parameters():
            param.requires_grad = True

        fc_params = list(model.fc.parameters())
        fc_param_ids = set(id(p) for p in fc_params)
        backbone_params = [
            p for p in model.parameters()
            if id(p) not in fc_param_ids
        ]

        optimizer = torch.optim.Adam([
            {"params": fc_params, "lr": 1e-3},
            {"params": backbone_params, "lr": 1e-4}
        ])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=25
        )

    # Training
    model.train()
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    train_acc = 100 * correct / total

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    val_acc = 100 * correct / total

    train_accs.append(train_acc)
    val_accs.append(val_acc)
    scheduler.step()

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_model.pth')
        print(
            f"Epoch {epoch+1}/{EPOCHS} - "
            f"Train: {train_acc:.1f}% | Val: {val_acc:.1f}% <- saved!"
        )
    else:
        print(
            f"Epoch {epoch+1}/{EPOCHS} - "
            f"Train: {train_acc:.1f}% | Val: {val_acc:.1f}%"
        )

print(f"\nBest Val Accuracy: {best_val_acc:.1f}%")

# Plot training curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(train_accs) + 1), train_accs, label='Training')
plt.plot(range(1, len(val_accs) + 1), val_accs, label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Training Curve')
plt.legend()
plt.savefig('training_curve.png')
plt.show()