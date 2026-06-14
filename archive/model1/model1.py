import numpy as np
import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision.utils import save_image
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Używane urządzenie: {device}")

# Transformacje - zachowany rozmiar 32x32 z oryginalnego kodu.
# Uwaga: dla kart Pokémon 32x32 może być nieco małe, warto poeksperymentować np. z 64x64.
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Skalowanie do [-1,1]
])

# Wczytanie całego zbioru z folderu raw
full_dataset = ImageFolder(root='./data/raw', transform=transform)
klasy = full_dataset.classes
num_classes = len(klasy)
print(f"Wykryto {num_classes} klas: {klasy}")

# Podział na zbiór treningowy (70%), walidacyjny (15%) i testowy (15%)
total_size = len(full_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size 

train_data, val_data, test_data = random_split(full_dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16, shuffle=False)
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

class PokemonCNN(nn.Module):
    def __init__(self, num_classes):
        super(PokemonCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 4, padding=0)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=0)
        self.flatten = nn.Flatten()
        # Dla wejścia 64x64 i obecnych warstw konwolucyjnych rozmiar mapy cech wynosi 6x6
        # (obliczone: 64 -> conv1(kernel=4,pad=0)->61 pool->30 -> conv2(kernel=2,pad=1)->31 pool->15 -> conv3(kernel=3,pad=0)->13 pool->6)
        self.fc1 = nn.Linear(64*6*6, 128)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, num_classes) # Wyjście dopasowane do liczby typów kart

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)  # <-- Dodane wywołanie dropoutu, którego brakowało
        x = self.fc2(x)      # Logity
        return x

net = PokemonCNN(num_classes)
net.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.001)

liczba_epok = int(os.getenv('TRAIN_EPOCHS', '10'))  # Można nadpisać przez zmienną środowiskową

# Uczenie modelu z weryfikacją na zbiorze walidacyjnym (z zapisem accuracy i loss)
train_losses = []
train_accs = []
val_losses = []
val_accs = []

for epoch in range(liczba_epok):
    net.train()
    loss_epoch = 0.0
    train_correct = 0
    train_total = 0
    for i, batch in enumerate(train_loader, 0):
        inputs, labels = batch
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        loss_epoch += loss.item()
        preds = outputs.argmax(dim=1)
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)
        
    train_loss_avg = loss_epoch / len(train_loader)
    train_acc = train_correct / train_total if train_total > 0 else 0.0
    train_losses.append(train_loss_avg)
    train_accs.append(train_acc)

    # Walidacja
    net.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for val_inputs, val_labels in val_loader:
            val_inputs, val_labels = val_inputs.to(device), val_labels.to(device)
            val_outputs = net(val_inputs)
            val_loss += criterion(val_outputs, val_labels).item()
            val_preds = val_outputs.argmax(dim=1)
            val_correct += (val_preds == val_labels).sum().item()
            val_total += val_labels.size(0)

    val_loss_avg = val_loss / len(val_loader) if len(val_loader) > 0 else 0.0
    val_acc = val_correct / val_total if val_total > 0 else 0.0
    val_losses.append(val_loss_avg)
    val_accs.append(val_acc)

    print(f"Epoch {epoch+1}/{liczba_epok} | Train Loss: {train_loss_avg:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss_avg:.4f} | Val Acc: {val_acc:.4f}")

print("Zakończono trening. Rozpoczęcie ewaluacji na zbiorze testowym...")

# Ewaluacja na zbiorze testowym
net.eval()
p_test = []
y_test = []

with torch.no_grad():
    for batch in test_loader:
        images, labels = batch
        images = images.to(device)
        outputs = net(images)

        p_tmp = nn.functional.softmax(outputs, dim=1)
        y_test.append(labels.numpy())
        p_test.append(p_tmp.cpu().numpy())

y_test = np.concatenate(y_test)
p_test = np.concatenate(p_test)

# Zliczenie trafień (Accuracy)
ACC = np.mean(np.argmax(p_test, axis=1) == y_test)

# AUC dla wielu klas (One-vs-Rest)
# Ustawienie multi_class='ovr' pozwala na policzenie AUC dla 11 klas
try:
    AUC = roc_auc_score(y_true=y_test, y_score=p_test, multi_class='ovr')
    print(f"Test ACC = {ACC:.4f}, Test AUC = {AUC:.4f}")
except ValueError as e:
    # Zabezpieczenie: jeśli zbiór testowy jest zbyt mały i brakuje w nim reprezentanta
    # jakiejś klasy, roc_auc_score wyrzuci błąd. 
    print(f"Test ACC = {ACC:.4f}")
    print(f"Nie udało się policzyć AUC: {e} (najprawdopodobniej zbiór testowy nie zawiera próbek z każdej klasy).")

# Zapis wyników do pliku, żeby można było je łatwo odczytać z zewnątrz
try:
    with open('train_results.txt', 'w', encoding='utf-8') as f:
        f.write(f"Test ACC = {ACC:.4f}\n")
        try:
            f.write(f"Test AUC = {AUC:.4f}\n")
        except NameError:
            f.write("AUC not computed\n")
except Exception:
    pass

# Save model and predictions for later evaluation
try:
    os.makedirs('outputs', exist_ok=True)
    torch.save(net.state_dict(), os.path.join('outputs', 'model.pt'))
    np.savez(os.path.join('outputs', 'predictions.npz'), y_test=y_test, p_test=p_test, classes=np.array(klasy))
    print('Saved model.pt and predictions.npz to outputs/')
except Exception as e:
    print(f'Could not save model/predictions: {e}')

# Dodatkowe metryki: confusion matrix i raport klasyfikacji
try:
    preds_test = np.argmax(p_test, axis=1)
    conf = confusion_matrix(y_test, preds_test)
    report = classification_report(y_test, preds_test, target_names=klasy, zero_division=0)
    print('\nConfusion Matrix:')
    print(conf)
    print('\nClassification Report:')
    print(report)

    # Zapis raportu do pliku
    with open('train_results.txt', 'a', encoding='utf-8') as f:
        f.write('\nConfusion Matrix:\n')
        f.write(np.array2string(conf))
        f.write('\n\nClassification Report:\n')
        f.write(report)

    # Rysowanie i zapisywanie macierzy konfuzji
    os.makedirs('outputs', exist_ok=True)
    plt.figure(figsize=(10,8))
    sns.heatmap(conf, annot=True, fmt='d', cmap='Blues', xticklabels=klasy, yticklabels=klasy)
    plt.ylabel('True')
    plt.xlabel('Pred')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join('outputs', 'confusion_matrix.png'))
    plt.close()

    # Zapis historii treningu (loss i accuracy)
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(range(1, len(train_losses)+1), train_losses, label='train')
    plt.plot(range(1, len(val_losses)+1), val_losses, label='val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss')

    plt.subplot(1,2,2)
    plt.plot(range(1, len(train_accs)+1), train_accs, label='train')
    plt.plot(range(1, len(val_accs)+1), val_accs, label='val')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join('outputs', 'training_history.png'))
    plt.close()

    # Zapis kilku błędnie sklasyfikowanych przykładów
    mis_dir = os.path.join('outputs', 'misclassified')
    os.makedirs(mis_dir, exist_ok=True)
    saved = 0
    max_save = 10
    with torch.no_grad():
        for i, (imgs, labels) in enumerate(test_loader):
            imgs_cpu = imgs.cpu()
            outputs = net(imgs.to(device))
            preds = outputs.argmax(dim=1).cpu().numpy()
            for j in range(imgs_cpu.size(0)):
                true = labels[j].item()
                pred = int(preds[j])
                if true != pred and saved < max_save:
                    img = imgs_cpu[j]
                    # Denormalize
                    img = img * 0.5 + 0.5
                    path = os.path.join(mis_dir, f"idx_{i}_{j}_true_{klasy[true]}_pred_{klasy[pred]}.png")
                    save_image(img, path)
                    saved += 1
            if saved >= max_save:
                break

    print(f"Saved {saved} misclassified examples to {mis_dir}")
except Exception as e:
    print(f"Could not compute additional metrics: {e}")

# ROC curves (per-class and micro/macro)
try:
    # Binarize labels for multiclass ROC
    y_bin = label_binarize(y_test, classes=list(range(len(klasy))))
    n_classes = y_bin.shape[1]

    # Compute ROC curve and AUC for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], p_test[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Compute micro-average ROC curve and AUC
    fpr['micro'], tpr['micro'], _ = roc_curve(y_bin.ravel(), p_test.ravel())
    roc_auc['micro'] = auc(fpr['micro'], tpr['micro'])

    # Compute macro-average ROC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr['macro'] = all_fpr
    tpr['macro'] = mean_tpr
    roc_auc['macro'] = auc(fpr['macro'], tpr['macro'])

    # Plot per-class ROC (all classes on one plot)
    plt.figure(figsize=(10,8))
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], lw=1, label=f"{klasy[i]} (AUC = {roc_auc[i]:.2f})")
    plt.plot(fpr['micro'], tpr['micro'], label=f"micro-average (AUC = {roc_auc['micro']:.2f})", color='deeppink', linestyle=':', linewidth=2)
    plt.plot(fpr['macro'], tpr['macro'], label=f"macro-average (AUC = {roc_auc['macro']:.2f})", color='navy', linestyle=':', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves per Class')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join('outputs', 'roc_per_class.png'))
    plt.close()

    # Plot micro & macro averages separately
    plt.figure(figsize=(6,6))
    plt.plot(fpr['micro'], tpr['micro'], label=f"micro-average (AUC = {roc_auc['micro']:.2f})", color='deeppink', linestyle='-', linewidth=2)
    plt.plot(fpr['macro'], tpr['macro'], label=f"macro-average (AUC = {roc_auc['macro']:.2f})", color='navy', linestyle='-', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (micro & macro)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join('outputs', 'roc_micro_macro.png'))
    plt.close()
    print('Saved ROC plots to outputs/')
except Exception as e:
    print(f'Could not compute ROC plots: {e}')