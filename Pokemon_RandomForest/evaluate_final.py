import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_curve, average_precision_score

# ==========================================
# 1. KONFIGURACJA I ŚCIEŻKI
# ==========================================
script_dir = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.getenv('NEW_OUTPUT_DIR', os.path.join(script_dir, 'outputs_rf_resnet18'))
EVAL_DIR = os.path.join(OUT_DIR, 'eval')
os.makedirs(EVAL_DIR, exist_ok=True)

pred_file = os.path.join(OUT_DIR, 'predictions_rf_resnet18.npz')

if not os.path.exists(pred_file):
    print(f"Nie odnaleziono pliku wejściowego: {pred_file}")
    raise SystemExit(1)

# ==========================================
# 2. ŁADOWANIE WYNIKÓW PREDYKCJI
# ==========================================
data = np.load(pred_file, allow_pickle=True)
y_test = data['y_test']
p_test = data['p_test']
classes = [c.decode('utf-8') if isinstance(c, bytes) else str(c) for c in data['classes']]

preds = np.argmax(p_test, axis=1)
acc = accuracy_score(y_test, preds)

# ==========================================
# 3. ZAPIS METRYK TEKSTOWYCH
# ==========================================
report = classification_report(y_test, preds, target_names=classes, zero_division=0)
conf = confusion_matrix(y_test, preds)

with open(os.path.join(EVAL_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump({'accuracy': float(acc)}, f, indent=2)
with open(os.path.join(EVAL_DIR, 'classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
with open(os.path.join(EVAL_DIR, 'confusion_matrix.txt'), 'w', encoding='utf-8') as f:
    f.write(np.array2string(conf))

print(f"Wynik końcowy dokładności (Accuracy): {acc:.4f}")

# ==========================================
# 4. GENEROWANIE WYKRESÓW EWALUACYJNYCH
# ==========================================
# Znormalizowana Macierz Pomyłek
try:
    cm_norm = conf.astype('float') / (conf.sum(axis=1)[:, np.newaxis] + 1e-12)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('Klasa prawdziwa')
    plt.xlabel('Klasa przewidziana')
    plt.title('Znormalizowana Macierz Pomyłek (ResNet18 + Random Forest)')
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'confusion_matrix_normalized.png'))
    plt.close()
except Exception as e:
    print(f"Problem z generowaniem macierzy pomyłek: {e}")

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
    plt.title('Krzywe Precision-Recall (Podejście Hybrydowe)')
    plt.legend(loc='lower left', fontsize='small')
    plt.grid(True, lw=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'precision_recall_curves.png'))
    plt.close()
except Exception as e:
    print(f"Problem z wykreśleniem krzywych PR: {e}")

# Histogram pewności predykcji modelu
try:
    pred_probs = np.max(p_test, axis=1)
    correct_mask = (preds == y_test)
    
    plt.figure(figsize=(6, 4))
    plt.hist(pred_probs[correct_mask], bins=20, alpha=0.6, label='Poprawne klasyfikacje', color='g', density=True)
    plt.hist(pred_probs[~correct_mask], bins=20, alpha=0.6, label='Błędne klasyfikacje', color='r', density=True)
    plt.xlabel('Pewność decyzji (Prawdopodobieństwo przypisane przez RF)')
    plt.ylabel('Gęstość rozkładu')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'confidence_histogram.png'))
    plt.close()
except Exception as e:
    print(f"Problem z histogramem rozkładu pewności: {e}")

print(f"\nProces ewaluacji zakończony pomyślnie. Pliki graficzne i tekstowe znajdują się w: {EVAL_DIR}/")