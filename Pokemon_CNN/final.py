import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder

from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight

# ==========================================
# 1. KONFIGURACJA I PRZYGOTOWANIE ŚRODOWISKA
# ==========================================
# Wybór urządzenia: preferuj dedykowaną kartę NVIDIA RTX jeśli jest dostępna
use_cuda = torch.cuda.is_available()
selected_cuda_index = None
if use_cuda:
    # Wybierz pierwszą kartę, która w nazwie ma 'RTX' lub 'NVIDIA'
    try:
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i).upper()
            if 'RTX' in name or 'NVIDIA' in name:
                selected_cuda_index = i
                break
        if selected_cuda_index is None:
            selected_cuda_index = 0
        torch.cuda.set_device(selected_cuda_index)
        device = torch.device(f'cuda:{selected_cuda_index}')
        torch.backends.cudnn.benchmark = True
    except Exception:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
else:
    device = torch.device('cpu')

print(f"Używane urządzenie: {device}")

# Zwiększona rozdzielczość i proste augmentacje dla lepszej separowalności klas
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# ==========================================
# 2. WCZYTANIE DANYCH I PODZIAŁ
# ==========================================
full_dataset = ImageFolder(root='./data/raw', transform=transform)
klasy = full_dataset.classes
num_classes = len(klasy)
print(f"Wykryto {num_classes} klas: {klasy}")

# Podział: 70% trening, 15% walidacja, 15% test
total_size = len(full_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size 

train_data, val_data, test_data = random_split(full_dataset, [train_size, val_size, test_size])

batch_size = int(os.getenv('BATCH_SIZE', '16'))
loader_kwargs = {'batch_size': batch_size, 'shuffle': False}
if use_cuda:
    # On Windows the default multiprocessing start method requires
    # protecting the entry point. To avoid spawn-related errors here,
    # use 0 workers on Windows and >0 on Unix.
    num_workers = 0 if os.name == 'nt' else 4
    loader_kwargs.update({'pin_memory': True, 'num_workers': num_workers})

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, pin_memory=use_cuda, num_workers=(0 if os.name == 'nt' else (4 if use_cuda else 0)))
val_loader = DataLoader(val_data, **loader_kwargs)
test_loader = DataLoader(test_data, **loader_kwargs)

print(f"Rozmiary zbiorów -> Train: {train_size}, Val: {val_size}, Test: {test_size}")

# ==========================================
# 3. OBLICZANIE WAG KLAS (Balansowanie)
# ==========================================
train_labels = [full_dataset.targets[i] for i in train_data.indices]
test_indices = test_data.indices
# Próba wyciągnięcia ścieżek do plików testowych (przydatne do Grad-CAM)
test_files = [full_dataset.samples[i][0] if hasattr(full_dataset, 'samples') else full_dataset.imgs[i][0] for i in test_indices]

# Obliczenie wag dla funkcji straty, aby zniwelować ewentualny brak balansu w klasach
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(train_labels), y=train_labels)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

print("\nObliczone wagi klas:")
for nazwa, waga in zip(klasy, class_weights):
    print(f"{nazwa}: {waga:.4f}")

# ==========================================
# 4. DEFINICJA MODELU (CNN)
# ==========================================
class PokemonCNN(nn.Module):
    def __init__(self, num_classes):
        super(PokemonCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 4, padding=0)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=0)
        
        # AdaptiveAvgPool2d ułatwia zmianę rozdzielczości wejściowej bez ręcznego przeliczania wymiarów
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64, 256)
        self.dropout = nn.Dropout(0.5) 
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

# ==========================================
# 5. TRENING I WALIDACJA
# ==========================================
net = PokemonCNN(num_classes).to(device)
criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = optim.Adam(net.parameters(), lr=0.001)

liczba_epok = int(os.getenv('TRAIN_EPOCHS', '30'))
output_dir = os.getenv('OUTPUT_DIR', 'outputs_model2')
os.makedirs(output_dir, exist_ok=True)

print("\nRozpoczęcie treningu...")
train_losses, val_losses = [], []

for epoch in range(liczba_epok):
    # Faza treningu
    net.train()
    loss_epoch = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(net(inputs), labels)
        loss.backward()
        optimizer.step()
        loss_epoch += loss.item()
        
    # Faza walidacji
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
        images = images.to(device, non_blocking=use_cuda)
        outputs = net(images)
        p_test.append(F.softmax(outputs, dim=1).cpu().numpy())
        y_test.append(labels.numpy())

y_test = np.concatenate(y_test)
p_test = np.concatenate(p_test)
preds = np.argmax(p_test, axis=1)

# Obliczanie metryk
ACC = np.mean(preds == y_test)
print(f"Test ACC = {ACC:.4f}")

AUC = None
try:
    AUC = roc_auc_score(y_true=y_test, y_score=p_test, multi_class='ovr')
    print(f"Test AUC = {AUC:.4f}")
except ValueError as e:
    print(f"Ostrzeżenie: Nie udało się policzyć wieloklasowego AUC (prawdopodobnie brak reprezentanta każdej klasy w test_loaderze). Szczegóły: {e}")

# ==========================================
# 7. ZAPIS ARTEFAKTÓW I WYKRESÓW
# ==========================================
try:
    # Model i predykcje
    torch.save(net.state_dict(), os.path.join(output_dir, 'model2.pt'))
    np.savez(os.path.join(output_dir, 'predictions_model2.npz'), y_test=y_test, p_test=p_test, classes=np.array(klasy), test_files=np.array(test_files), test_indices=np.array(test_indices))
    
    # Historia treningu
    np.savez(os.path.join(output_dir, 'training_history.npz'), train_losses=np.array(train_losses), val_losses=np.array(val_losses))

    # Raporty tekstowe
    with open(os.path.join(output_dir, 'train_results_model2.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Test ACC = {ACC:.4f}\n")
        f.write(f"Test AUC = {AUC:.4f}\n" if AUC else "AUC not computed\n")
        
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(classification_report(y_test, preds, target_names=klasy, digits=4))
        
    cm = confusion_matrix(y_test, preds)
    np.savetxt(os.path.join(output_dir, 'confusion_matrix.txt'), cm, fmt='%d')
    # Zapisz znormalizowaną macierz (po wierszach)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)
    np.savetxt(os.path.join(output_dir, 'confusion_matrix_normalized.txt'), cm_norm, fmt='%.4f')

    # Zapisz wykres znormalizowanej macierzy
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        import seaborn as sns
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=klasy, yticklabels=klasy)
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.title('Normalized Confusion Matrix')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'confusion_matrix_normalized.png'))
        plt.close()
    except Exception:
        pass

    # Wykres funkcji straty
    plt.figure(figsize=(6,4))
    plt.plot(range(1, len(train_losses)+1), train_losses, label='train')
    plt.plot(range(1, len(val_losses)+1), val_losses, label='val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'))
    plt.close()

    # Wykresy ROC
    plt.figure(figsize=(6,6))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve((y_test == i).astype(int), p_test[:, i])
        plt.plot(fpr, tpr, lw=1, label=f'{klasy[i]} (AUC={auc(fpr, tpr):.2f})')
    plt.plot([0,1], [0,1], 'k--', lw=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves per class')
    plt.legend(loc='lower right', fontsize='small')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'))
    plt.close()

    print(f'Pomyślnie zapisano wszystkie artefakty i wykresy do katalogu: {output_dir}/')

except Exception as e:
    print(f'Wystąpił błąd podczas zapisu artefaktów: {e}')