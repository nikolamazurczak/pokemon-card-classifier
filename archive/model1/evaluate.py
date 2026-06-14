import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
import json

script_dir = os.path.dirname(os.path.abspath(__file__))
default_out1 = os.path.join(script_dir, 'outputs')
default_out2 = os.path.join(script_dir, 'outputs_model1')
OUT_DIR = os.getenv('NEW_OUTPUT_DIR', default_out1 if os.path.exists(default_out1) else default_out2)
EVAL_DIR = os.path.join(OUT_DIR, 'eval')
os.makedirs(EVAL_DIR, exist_ok=True)

pred_file = os.path.join(OUT_DIR, 'predictions.npz')
if not os.path.exists(pred_file):
    print(f"Predictions file not found: {pred_file}\nRun training first to produce {OUT_DIR}/predictions.npz")
    raise SystemExit(1)

data = np.load(pred_file, allow_pickle=True)
y_test = data['y_test']
p_test = data['p_test']
classes = [c.decode('utf-8') if isinstance(c, bytes) else str(c) for c in data['classes']]

preds = np.argmax(p_test, axis=1)
acc = accuracy_score(y_test, preds)

# Classification report and confusion matrix
report = classification_report(y_test, preds, target_names=classes, zero_division=0)
conf = confusion_matrix(y_test, preds)

# Save textual metrics
metrics = {
    'accuracy': float(acc)
}
with open(os.path.join(EVAL_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2)
with open(os.path.join(EVAL_DIR, 'classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
with open(os.path.join(EVAL_DIR, 'confusion_matrix.txt'), 'w', encoding='utf-8') as f:
    f.write(np.array2string(conf))

print(f"Accuracy: {acc:.4f}")
print('Saved classification report and confusion matrix to outputs/eval')

# Plot confusion matrix
plt.figure(figsize=(10,8))
sns.heatmap(conf, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.ylabel('True')
plt.xlabel('Pred')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(EVAL_DIR, 'confusion_matrix.png'))
plt.close()

# ROC and AUC
try:
    y_bin = label_binarize(y_test, classes=list(range(len(classes))))
    n_classes = y_bin.shape[1]
    fpr = dict(); tpr = dict(); roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], p_test[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    fpr['micro'], tpr['micro'], _ = roc_curve(y_bin.ravel(), p_test.ravel())
    roc_auc['micro'] = auc(fpr['micro'], tpr['micro'])
    # macro
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr['macro'] = all_fpr
    tpr['macro'] = mean_tpr
    roc_auc['macro'] = auc(fpr['macro'], tpr['macro'])

    # Save aggregated AUCs
    aucs = {str(k): float(v) for k, v in roc_auc.items()}
    with open(os.path.join(EVAL_DIR, 'aucs.json'), 'w') as f:
        json.dump(aucs, f, indent=2)

    # Plot per-class ROC
    plt.figure(figsize=(10,8))
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], lw=1, label=f"{classes[i]} (AUC = {roc_auc[i]:.2f})")
    plt.plot(fpr['micro'], tpr['micro'], label=f"micro-average (AUC = {roc_auc['micro']:.2f})", color='deeppink', linestyle=':', linewidth=2)
    plt.plot(fpr['macro'], tpr['macro'], label=f"macro-average (AUC = {roc_auc['macro']:.2f})", color='navy', linestyle=':', linewidth=2)
    plt.plot([0,1],[0,1],'k--', lw=1)
    plt.xlim([0,1]); plt.ylim([0,1.05])
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curves per Class')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'roc_per_class.png'))
    plt.close()

    # Micro/macro plot
    plt.figure(figsize=(6,6))
    plt.plot(fpr['micro'], tpr['micro'], label=f"micro-average (AUC = {roc_auc['micro']:.2f})", color='deeppink', linewidth=2)
    plt.plot(fpr['macro'], tpr['macro'], label=f"macro-average (AUC = {roc_auc['macro']:.2f})", color='navy', linewidth=2)
    plt.plot([0,1],[0,1],'k--', lw=1)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (micro & macro)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'roc_micro_macro.png'))
    plt.close()
    print('Saved ROC plots to', EVAL_DIR)
except Exception as e:
    print('Could not compute ROC plots:', e)

# Krzywe Precision-Recall (One-vs-Rest)
try:
    plt.figure(figsize=(8, 8))
    from sklearn.metrics import precision_recall_curve, average_precision_score
    for i in range(p_test.shape[1]):
        y_true_bin = (y_test == i).astype(int)
        precision, recall, _ = precision_recall_curve(y_true_bin, p_test[:, i])
        ap = average_precision_score(y_true_bin, p_test[:, i])
        plt.plot(recall, precision, lw=1, label=f'{classes[i]} (AP={ap:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(loc='lower left', fontsize='small')
    plt.grid(True, lw=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'precision_recall_curves.png'))
    plt.close()
except Exception as e:
    print('Could not compute PR curves:', e)

# Histogram pewności predykcji
try:
    pred_probs = np.max(p_test, axis=1)
    correct_mask = (preds == y_test)
    plt.figure(figsize=(6, 4))
    plt.hist(pred_probs[correct_mask], bins=20, alpha=0.6, label='Correct', color='g', density=True)
    plt.hist(pred_probs[~correct_mask], bins=20, alpha=0.6, label='Wrong', color='r', density=True)
    plt.xlabel('Predicted probability')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'confidence_histogram.png'))
    plt.close()
except Exception as e:
    print('Could not compute confidence histogram:', e)

# Per-class precision/recall bar chart
try:
    lines = report.split('\n')
    # parse report lines for classes
    precisions = []
    recalls = []
    f1s = []
    supports = []
    for cls in classes:
        for line in lines:
            if line.strip().startswith(cls):
                parts = line.split()
                precisions.append(float(parts[1]))
                recalls.append(float(parts[2]))
                f1s.append(float(parts[3]))
                supports.append(int(parts[4]))
                break
    x = np.arange(len(classes))
    width = 0.25
    plt.figure(figsize=(12,6))
    plt.bar(x - width, precisions, width, label='precision')
    plt.bar(x, recalls, width, label='recall')
    plt.bar(x + width, f1s, width, label='f1')
    plt.xticks(x, classes, rotation=45, ha='right')
    plt.ylabel('Score')
    plt.title('Per-class precision/recall/f1')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'per_class_prf.png'))
    plt.close()
    print('Saved per-class precision/recall/f1 to outputs/eval')
except Exception as e:
    print('Could not produce per-class plot:', e)

print('Evaluation complete. See', EVAL_DIR, 'for artifacts.')
