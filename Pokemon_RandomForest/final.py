import os
import numpy as np
import joblib

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. KONFIGURACJA I PRZYGOTOWANIE ŚRODOWISKA
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Używane urządzenie do ekstrakcji cech: {device}")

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

total_size = len(full_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size 

train_data, val_data, test_data = random_split(full_dataset, [train_size, val_size, test_size])

batch_size = int(os.getenv('BATCH_SIZE', '16'))
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=False)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

test_indices = test_data.indices
test_files = [full_dataset.samples[i][0] if hasattr(full_dataset, 'samples') else full_dataset.imgs[i][0] for i in test_indices]

# ==========================================
# 3. EKSTRAKCJA CECH ZA POMOCĄ RESNET18
# ==========================================
print("\nInicjalizacja ekstraktora cech (ResNet18)...")
weights = ResNet18_Weights.DEFAULT
backbone = resnet18(weights=weights)

# Podmieniamy warstwę w pełni połączoną na Identity, aby wyciągnąć czysty wektor cech (512 wartości)
backbone.fc = nn.Identity()
backbone = backbone.to(device)
backbone.eval()

def extract_features(data_loader):
    features_list, labels_list = [], []
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            outputs = backbone(inputs)
            features_list.append(outputs.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(features_list), np.concatenate(labels_list)

print("Ekstrakcja cech dla zbioru treningowego...")
X_train, y_train = extract_features(train_loader)

print("Ekstrakcja cech dla zbioru walidacyjnego...")
X_val, y_val = extract_features(val_loader)

print("Ekstrakcja cech dla zbioru testowego...")
X_test, y_test = extract_features(test_loader)

# Połączenie zbioru treningowego i walidacyjnego dla optymalnego treningu Lasu Losowego
X_train_full = np.concatenate([X_train, X_val])
y_train_full = np.concatenate([y_train, y_val])

# ==========================================
# 4. TRENING KLASYFIKATORA RANDOM FOREST
# ==========================================
print(f"\nTrenowanie klasyfikatora Random Forest na macierzy cech {X_train_full.shape}...")
rf_classifier = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
rf_classifier.fit(X_train_full, y_train_full)

# ==========================================
# 5. OSTATECZNA EWALUACJA TESTOWA
# ==========================================
preds = rf_classifier.predict(X_test)
p_test = rf_classifier.predict_proba(X_test)

ACC = accuracy_score(y_test, preds)
print(f"Osiągnięta dokładność (Test ACC): {ACC:.4f}")

# ==========================================
# 6. ZAPIS ARTEFAKTÓW
# ==========================================
script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.getenv('OUTPUT_DIR', os.path.join(script_dir, 'outputs_rf_resnet18'))
os.makedirs(output_dir, exist_ok=True)

try:
    # Zapis klasyfikatora sklearn
    joblib.dump(rf_classifier, os.path.join(output_dir, 'rf_classifier.joblib'))
    
    # Zapis struktury predykcji identycznej z pierwszym modelem
    np.savez(
        os.path.join(output_dir, 'predictions_rf_resnet18.npz'), 
        y_test=y_test, 
        p_test=p_test, 
        classes=np.array(klasy), 
        test_files=np.array(test_files), 
        test_indices=np.array(test_indices)
    )
    
    with open(os.path.join(output_dir, 'train_results.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Test ACC = {ACC:.4f}\n")
        
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(classification_report(y_test, preds, target_names=klasy, digits=4))
        
    np.savetxt(os.path.join(output_dir, 'confusion_matrix.txt'), confusion_matrix(y_test, preds), fmt='%d')

    print(f'\nPomyślnie wyeksportowano model i wyniki do: {output_dir}/')
except Exception as e:
    print(f'Błąd zapisu plików wynikowych: {e}')