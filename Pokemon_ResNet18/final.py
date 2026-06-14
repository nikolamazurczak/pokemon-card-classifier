import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight

# ==========================================
# 1. KONFIGURACJA I PRZYGOTOWANIE ŚRODOWISKA
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Używane urządzenie: {device}")

# Transformacje dostosowane do wymagań ResNet (ImageNet standards)
# Zwiększamy obraz do 224x224 i używamy specyficznej normalizacji
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 2. WCZYTANIE DANYCH I PODZIAŁ
# ==========================================
full_dataset = ImageFolder(root='./data/raw', transform=transform)
klasy = full_dataset.classes
num_classes = len(klasy)
print(f"Wykryto {num_classes} klas: {klasy}")

total_size = len(full_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size 

train_data, val_data, test_data = random_split(full_dataset, [train_size, val_size, test_size])

batch_size = int(os.getenv('BATCH_SIZE', '16'))
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

print(f"Rozmiary zbiorów -> Train: {train_size}, Val: {val_size}, Test: {test_size}")

# ==========================================
# 3. OBLICZANIE WAG KLAS (Balansowanie)
# ==========================================
train_labels = [full_dataset.targets[i] for i in train_data.indices]
test_indices = test_data.indices
test_files = [full_dataset.samples[i][0] if hasattr(full_dataset, 'samples') else full_dataset.imgs[i][0] for i in test_indices]

class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(train_labels), y=train_labels)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

# ==========================================
# 4. PRZYGOTOWANIE MODELU RESNET18 (Transfer Learning)
# ==========================================
print("\nInicjalizacja modelu ResNet18...")
# Wczytujemy pre-trenowane wagi
weights = ResNet18_Weights.DEFAULT
net = resnet18(weights=weights)

# Zamrażamy wszystkie warstwy (feature extraction)
for param in net.parameters():
    param.requires_grad = False

# Podmieniamy ostatnią warstwę liniową na nową (domyślnie ma requires_grad=True)
num_ftrs = net.fc.in_features
net.fc = nn.Linear(num_ftrs, num_classes)
net = net.to(device)

# ==========================================
# 5. TRENING I WALIDACJA
# ==========================================
criterion = nn.CrossEntropyLoss(weight=weights_tensor)
# Optymailzator aktualizuje TYLKO wagi ostatniej warstwy
optimizer = optim.Adam(net.fc.parameters(), lr=0.001)

liczba_epok = int(os.getenv('TRAIN_EPOCHS', '10'))
output_dir = os.getenv('OUTPUT_DIR', 'outputs_resnet18')
os.makedirs(output_dir, exist_ok=True)

print("\nRozpoczęcie treningu...")
train_losses, val_losses = [], []

for epoch in range(liczba_epok):
    net.train()
    loss_epoch = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(net(inputs), labels)
        loss.backward()
        optimizer.step()
        loss_epoch += loss.item()
        
    net.eval()
    val_loss = 0.0
    with torch.no_grad():
        for val_inputs, val_labels in val_loader:
            val_inputs, val_labels = val_inputs.to(device), val_labels.to(device)
            val_loss += criterion(net(val_inputs), val_labels).item()
            
    avg_train_loss = loss_epoch / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    print(f"Epoch {epoch+1:2d}/{liczba_epok} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

# ==========================================
# 6. EWALUACJA NA ZBIORZE TESTOWYM
# ==========================================
print("\nRozpoczęcie ewaluacji na zbiorze testowym...")
net.eval()
p_test, y_test = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        # ResNet zwraca logity, aplikujemy Softmax do prawdpodobieństw
        outputs = net(images)
        p_test.append(torch.nn.functional.softmax(outputs, dim=1).cpu().numpy())
        y_test.append(labels.numpy())

y_test = np.concatenate(y_test)
p_test = np.concatenate(p_test)
preds = np.argmax(p_test, axis=1)

ACC = np.mean(preds == y_test)
print(f"Test ACC = {ACC:.4f}")

AUC = None
try:
    AUC = roc_auc_score(y_true=y_test, y_score=p_test, multi_class='ovr')
    print(f"Test AUC = {AUC:.4f}")
except ValueError as e:
    pass

# ==========================================
# 7. ZAPIS ARTEFAKTÓW I WYKRESÓW
# ==========================================
try:
    torch.save(net.state_dict(), os.path.join(output_dir, 'model_resnet18.pt'))
    np.savez(os.path.join(output_dir, 'predictions_resnet18.npz'), y_test=y_test, p_test=p_test, classes=np.array(klasy), test_files=np.array(test_files), test_indices=np.array(test_indices))
    np.savez(os.path.join(output_dir, 'training_history.npz'), train_losses=np.array(train_losses), val_losses=np.array(val_losses))

    with open(os.path.join(output_dir, 'train_results.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Test ACC = {ACC:.4f}\n")
        f.write(f"Test AUC = {AUC:.4f}\n" if AUC else "AUC not computed\n")
        
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(classification_report(y_test, preds, target_names=klasy, digits=4))
        
    np.savetxt(os.path.join(output_dir, 'confusion_matrix.txt'), confusion_matrix(y_test, preds), fmt='%d')

    print(f'Pomyślnie zapisano wszystkie artefakty do: {output_dir}/')
except Exception as e:
    print(f'Wystąpił błąd podczas zapisu artefaktów: {e}')