import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_curve, average_precision_score

# ==========================================
# 1. KONFIGURACJA I ŚCIEŻKI
# ==========================================
script_dir = os.path.dirname(os.path.abspath(__file__))
default_out1 = os.path.join(script_dir, 'outputs_final')
default_out2 = os.path.join(script_dir, 'outputs_cnn')
OUT_DIR = os.getenv('NEW_OUTPUT_DIR', default_out1 if os.path.exists(default_out1) else default_out2)
EVAL_DIR = os.path.join(OUT_DIR, 'eval')
os.makedirs(EVAL_DIR, exist_ok=True)

pred_file = os.path.join(OUT_DIR, 'predictions_model2.npz')
model_file = os.path.join(OUT_DIR, 'model2.pt')
history_file = os.path.join(OUT_DIR, 'training_history.npz')
test_idx_file = os.path.join(OUT_DIR, 'test_indices.npy')

if not os.path.exists(pred_file):
    print(f"Brak pliku z predykcjami: {pred_file}\nUmieść predictions_model2.npz w katalogu {OUT_DIR}")
    raise SystemExit(1)

# ==========================================
# 2. DEFINICJA ARCHITEKTURY MODELU
# ==========================================
# Definicja musi być zgodna z tą używaną podczas treningu
class PokemonCNN(nn.Module):
    def __init__(self, num_classes):
        super(PokemonCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 4, padding=0)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=0)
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
# 3. ŁADOWANIE WYNIKÓW PREDYKCJI
# ==========================================
data = np.load(pred_file, allow_pickle=True)
y_test = data['y_test']
p_test = data['p_test']
classes = [c.decode('utf-8') if isinstance(c, bytes) else str(c) for c in data['classes']]

preds = np.argmax(p_test, axis=1)
acc = accuracy_score(y_test, preds)

# ==========================================
# 4. ZAPIS METRYK TEKSTOWYCH (RAPORT, MACIERZ)
# ==========================================
report = classification_report(y_test, preds, target_names=classes, zero_division=0)
conf = confusion_matrix(y_test, preds)

with open(os.path.join(EVAL_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump({'accuracy': float(acc)}, f, indent=2)
with open(os.path.join(EVAL_DIR, 'classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
with open(os.path.join(EVAL_DIR, 'confusion_matrix.txt'), 'w', encoding='utf-8') as f:
    f.write(np.array2string(conf))

print(f"Accuracy: {acc:.4f}")
print(f"Zapisano raport klasyfikacji i macierz pomyłek w {EVAL_DIR}")

# ==========================================
# 5. GENEROWANIE WYKRESÓW EWALUACYJNYCH
# ==========================================
# Macierz pomyłek (Znormalizowana)
try:
    cm_norm = conf.astype('float') / (conf.sum(axis=1)[:, np.newaxis] + 1e-12)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('Prawdziwe')
    plt.xlabel('Przewidywane')
    plt.title('Znormalizowana Macierz Pomyłek')
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'confusion_matrix_normalized.png'))
    plt.close()
except Exception as e:
    print(f"Błąd generowania macierzy pomyłek: {e}")

# Krzywe Precision-Recall (One-vs-Rest)
try:
    plt.figure(figsize=(8, 8))
    for i in range(p_test.shape[1]):
        y_true_bin = (y_test == i).astype(int)
        precision, recall, _ = precision_recall_curve(y_true_bin, p_test[:, i])
        ap = average_precision_score(y_true_bin, p_test[:, i])
        plt.plot(recall, precision, lw=1, label=f'{classes[i]} (AP={ap:.2f})')
    
    plt.xlabel('Czułość (Recall)')
    plt.ylabel('Precyzja (Precision)')
    plt.title('Krzywe Precision-Recall')
    plt.legend(loc='lower left', fontsize='small')
    plt.grid(True, lw=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'precision_recall_curves.png'))
    plt.close()
except Exception as e:
    print(f"Błąd generowania krzywych PR: {e}")

# Histogram pewności (poprawne vs błędne)
try:
    pred_probs = np.max(p_test, axis=1)
    correct_mask = (preds == y_test)
    
    plt.figure(figsize=(6, 4))
    plt.hist(pred_probs[correct_mask], bins=20, alpha=0.6, label='Poprawne', color='g', density=True)
    plt.hist(pred_probs[~correct_mask], bins=20, alpha=0.6, label='Błędne', color='r', density=True)
    plt.xlabel('Prawdopodobieństwo wybranej klasy')
    plt.ylabel('Gęstość')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'confidence_histogram.png'))
    plt.close()
except Exception as e:
    print(f"Błąd generowania histogramu pewności: {e}")

# Wykresy historii treningu (jeśli dostępne)
if os.path.exists(history_file):
    try:
        h = np.load(history_file, allow_pickle=True)
        plt.figure(figsize=(6, 4))
        
        if 'train_accs' in h.files and 'val_accs' in h.files:
            plt.plot(range(1, len(h['train_accs'])+1), h['train_accs'], label='Trening ACC')
            plt.plot(range(1, len(h['val_accs'])+1), h['val_accs'], label='Walidacja ACC')
            plt.ylabel('Dokładność (Accuracy)')
            plot_name = 'accuracy_curve.png'
        elif 'train_losses' in h.files and 'val_losses' in h.files:
            plt.plot(range(1, len(h['train_losses'])+1), h['train_losses'], label='Trening Loss')
            plt.plot(range(1, len(h['val_losses'])+1), h['val_losses'], label='Walidacja Loss')
            plt.ylabel('Funkcja straty (Loss)')
            plot_name = 'loss_curve_from_history.png'
            
        plt.xlabel('Epoka')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(EVAL_DIR, plot_name))
        plt.close()
    except Exception as e:
        print(f"Błąd przetwarzania historii treningu: {e}")

# ==========================================
# 6. WIZUALIZACJE GRAD-CAM
# ==========================================
def generate_gradcam():
    if not os.path.exists(model_file) or not os.path.exists(test_idx_file):
        print("Brak pliku modelu lub indeksów testowych. Pomijam Grad-CAM.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PokemonCNN(len(classes)).to(device)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()

    viz_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    full_dataset = ImageFolder(root='./data/raw', transform=viz_transform)
    test_indices = np.load(test_idx_file)

    def get_cam(model, input_tensor, target_class, layer_name='conv3'):
        activations, gradients = {}, {}

        def forward_hook(module, inp, out): activations['value'] = out.detach()
        def backward_hook(module, grad_in, grad_out): gradients['value'] = grad_out[0].detach()

        fh, bh = None, None
        for name, module in model.named_modules():
            if name == layer_name:
                fh = module.register_forward_hook(forward_hook)
                bh = module.register_backward_hook(backward_hook)
                break

        x = input_tensor.unsqueeze(0).to(device)
        out = model(x)
        model.zero_grad()
        out[0, target_class].backward(retain_graph=True)

        if 'value' not in activations or 'value' not in gradients:
            if fh:
                fh.remove()
            if bh:
                bh.remove()
            return None

        act, grad = activations['value'], gradients['value']
        weights = torch.mean(grad, dim=(2, 3))[0]
        
        cam = torch.zeros(act.shape[2:], dtype=torch.float32).to(device)
        for i, w in enumerate(weights):
            cam += w * act[0, i]
            
        cam = F.relu(cam)
        cam -= cam.min()
        if cam.max() != 0: cam /= cam.max()
        
        cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(64, 64), mode='bilinear', align_corners=False)
        if fh:
            fh.remove()
        if bh:
            bh.remove()
        return cam.squeeze().cpu().numpy()

    # Wybór 5 błędnych i 5 poprawnych przykładów
    mis_idx = np.where(preds != y_test)[0][:5]
    corr_idx = np.where(preds == y_test)[0][:5]
    
    for ex in np.concatenate([mis_idx, corr_idx]):
        global_idx = int(test_indices[ex])
        img_tensor, true_label = full_dataset[global_idx]
        pred_label = int(preds[ex])
        
        cam = get_cam(model, img_tensor, pred_label)
        if cam is None: continue

        # Odkodowanie normalizacji obrazu
        img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
        img_np = np.clip((img_np * 0.5) + 0.5, 0, 1)

        plt.figure(figsize=(4, 4))
        plt.imshow(img_np)
        plt.imshow(cam, cmap='jet', alpha=0.5)
        plt.title(f'Prawdziwa: {classes[true_label]} | Predykcja: {classes[pred_label]}')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(EVAL_DIR, f'gradcam_ex{ex}_true_{classes[true_label]}_pred_{classes[pred_label]}.png'))
        plt.close()
        
    print(f"Zapisano wizualizacje Grad-CAM w {EVAL_DIR}")

try:
    generate_gradcam()
except Exception as e:
    print(f"Błąd podczas generowania Grad-CAM: {e}")

print(f"\nEwaluacja zakończona. Wyniki znajdują się w katalogu: {EVAL_DIR}")