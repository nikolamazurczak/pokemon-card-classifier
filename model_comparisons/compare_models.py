import os
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.preprocessing import label_binarize

# ==========================================
# KONFIGURACJA ŚCIEŻEK
# ==========================================
ROOT = Path(__file__).resolve().parent.parent
THIS_DIR = Path(__file__).resolve().parent
OUT_DIR = THIS_DIR / "outputs_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# FUNKCJE POMOCNICZE WGRYWANIA DANYCH
# ==========================================
def load_json_metrics(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Błąd ładowania pliku JSON ({path}): {e}")
        return None

def parse_classification_report_txt(path):
    if not path.exists():
        return None
    per_class = {}
    accuracy = None
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.rstrip() for l in f if l.strip()]
        
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 4:
            label = parts[0]
            try:
                p, r, f1 = float(parts[-4]), float(parts[-3]), float(parts[-2])
                s = int(float(parts[-1]))
                per_class[label] = {"precision": p, "recall": r, "f1-score": f1, "support": s}
            except ValueError:
                if label.lower() == "accuracy" and len(parts) >= 2:
                    try:
                        accuracy = float(parts[1])
                    except ValueError:
                        pass
                        
    out = {"per_class": per_class}
    if accuracy is not None:
        out["accuracy"] = accuracy
    return out

def try_load_predictions_npz(npz_path):
    if not npz_path.exists():
        return None
    try:
        data = np.load(npz_path, allow_pickle=True)
        return {k: data[k] for k in data.files}
    except Exception as e:
        print(f"Błąd ładowania piku NPZ ({npz_path}): {e}")
        return None

def collect_model_info(name, outputs_dir):
    out_path = Path(outputs_dir)
    info = {"model": name, "outputs_dir": str(out_path)}
    eval_dir = out_path / "eval"
    
    # 1. Metryki JSON
    metrics_json = eval_dir / "metrics.json"
    if metrics_json.exists():
        mj = load_json_metrics(metrics_json)
        if isinstance(mj, dict): info["metrics_json"] = mj
            
    # 2. Raport tekstowy
    cr_txt = eval_dir / "classification_report.txt"
    if cr_txt.exists():
        parsed = parse_classification_report_txt(cr_txt)
        if parsed: info.setdefault("reports", {})["text"] = parsed
            
    # 3. Predykcje NPZ
    for npz in out_path.glob("**/*.npz"):
        if "training_history" in npz.name: continue
        arr = try_load_predictions_npz(npz)
        if arr:
            info["predictions_npz"] = str(npz)
            info["predictions_data"] = list(arr.keys())
            info["pred_npz_arr"] = arr
            
            # Flagi dla prawdopodobieństw i prawdziwych etykiet
            keys = arr.keys()
            if any(k in keys for k in ["y_score", "y_prob", "probs", "p_test"]):
                info["has_probas"] = True
            if any(k in keys for k in ["y_true", "y_test"]):
                info["has_ytrue"] = True
            break
            
    # 4. Historia treningu
    for npz in out_path.glob("**/training_history*.npz"):
        info["training_history"] = str(npz)
        break
        
    # 5. Rozmiary modeli
    for ext in ("*.pt", "*.pth", "*.joblib", "*.pkl"):
        for mf in out_path.glob("**/" + ext):
            try:
                info.setdefault("model_files", []).append({
                    "path": str(mf), 
                    "size_mb": mf.stat().st_size / (1024 * 1024)
                })
            except Exception: pass
            
    return info

# ==========================================
# AGREGACJA WYNIKÓW
# ==========================================
def unify_metrics(models_info):
    rows = []
    per_class_f1 = {}
    
    for m in models_info:
        name = m["model"]
        acc, macro_f1, precision, recall = None, None, None, None
        
        # Ekstrakcja z JSON
        if mj := m.get("metrics_json"):
            acc = mj.get("accuracy", mj.get("acc"))
            ma = mj.get("macro avg", mj.get("macro_avg", mj.get("macro", {})))
            if isinstance(ma, dict):
                macro_f1, precision, recall = ma.get("f1-score", ma.get("f1")), ma.get("precision"), ma.get("recall")
            
            pc = {k: v for k, v in mj.items() if isinstance(v, dict) and "avg" not in k.lower()}
            for cls, vals in pc.items():
                if f1 := vals.get("f1-score", vals.get("f1")): per_class_f1.setdefault(cls, {})[name] = f1

        # Ekstrakcja z tekstowego raportu (jeśli brak z JSON)
        if rpt := m.get("reports", {}).get("text"):
            acc = acc or rpt.get("accuracy")
            for cls, vals in rpt.get("per_class", {}).items():
                per_class_f1.setdefault(cls, {})[name] = vals.get("f1-score")

        # Obliczanie metryk "w locie" z predykcji, jeśli nadal czegoś brakuje
        if m.get("has_ytrue"):
            arr = m["pred_npz_arr"]
            y_true = arr.get("y_true", arr.get("y_test"))
            y_pred = arr.get("y_pred", arr.get("preds"))
            
            # Jeżeli mamy tylko p_test a nie ma y_pred to argmaxujemy
            if y_pred is None and "p_test" in arr:
                y_pred = np.argmax(arr["p_test"], axis=1)
                
            if y_true is not None and y_pred is not None:
                acc = acc or float(accuracy_score(y_true, y_pred))
                rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
                if ma := rep.get("macro avg"):
                    macro_f1 = macro_f1 or ma.get("f1-score")
                for cls, vals in rep.items():
                    if "avg" not in cls and "accuracy" not in cls:
                        per_class_f1.setdefault(cls, {})[name] = vals.get("f1-score")

        rows.append({
            "model": name, 
            "accuracy": acc, 
            "macro_f1": macro_f1, 
            "precision_macro": precision, 
            "recall_macro": recall
        })

    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(per_class_f1).T.fillna(0)

def compute_model_size_table(models_info):
    rows = []
    for m in models_info:
        total = sum(f.get("size_mb", 0) for f in m.get("model_files", []))
        rows.append({"model": m["model"], "size_mb": total})
    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(OUT_DIR / "model_sizes.csv")
    return df

# ==========================================
# GENEROWANIE WYKRESÓW
# ==========================================
def plot_auc_roc_curves(models_info):
    plt.figure(figsize=(10, 8))
    plotted = False
    
    for m in models_info:
        if not m.get("has_probas") or not m.get("has_ytrue"): continue
        arr = m["pred_npz_arr"]
        
        y_true = arr.get("y_true", arr.get("y_test"))
        probs = arr.get("y_score", arr.get("y_prob", arr.get("p_test", arr.get("probs"))))
        
        if y_true is None or probs is None: continue
        
        try:
            # Uproszczone krzywe: wyliczamy Macro AUC (uśrednienie po klasach) dla danego modelu
            classes = np.unique(y_true)
            y_bin = label_binarize(y_true, classes=classes)
            
            # Rysujemy ROC dla poszczególnych klas - wykres zbiorczy, więc by uniknąć 
            # chaosu zrobimy jeden zagregowany ROC(Macro) dla każdego modelu.
            # Zrobienie wielu klas * wiele modeli jest nieczytelne.
            
            n_classes = y_bin.shape[1]
            fpr_grid = np.linspace(0.0, 1.0, 1000)
            tpr_interpolated = np.zeros_like(fpr_grid)
            
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
                tpr_interpolated += np.interp(fpr_grid, fpr, tpr)
                
            tpr_interpolated /= n_classes
            macro_auc = roc_auc_score(y_bin, probs, multi_class="ovr", average="macro")
            
            plt.plot(fpr_grid, tpr_interpolated, label=f"{m['model']} (Macro AUC = {macro_auc:.3f})")
            plotted = True
            
        except Exception as e:
            print(f"Błąd generowania krzywej ROC dla {m['model']}: {e}")

    if plotted:
        plt.plot([0, 1], [0, 1], 'k--', label="Losowy wybór")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Porównanie Krzywych ROC (Macro Average)")
        handles, labels = plt.gca().get_legend_handles_labels()
        if handles:
            plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "comparison_roc_curves.png")
    plt.close()

def plot_overall_metrics(df):
    if df.empty or df[["accuracy", "macro_f1"]].isnull().all().all(): return
    
    df_plot = df[["accuracy", "macro_f1"]].reset_index().melt(id_vars=["model"], var_name="metric", value_name="value")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df_plot, x="model", y="value", hue="metric", palette="Set2")
    plt.title("Główne Metryki Zestawienie: Accuracy vs Macro F1")
    plt.ylim(0, 1.0)
    for p in plt.gca().patches:
        plt.gca().annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height()), 
                           ha='center', va='bottom', xytext=(0, 5), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(OUT_DIR / "comparison_overall_metrics.png")
    plt.close()

def plot_per_class_heatmap(per_class_df):
    if per_class_df.empty: return
    plt.figure(figsize=(10, len(per_class_df)*0.5 + 2))
    sns.heatmap(per_class_df, annot=True, fmt=".3f", cmap="YlGnBu", cbar=True)
    plt.title("Dokładność (F1-Score) na poszczególnych klasach")
    plt.ylabel("Klasy")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "comparison_per_class_f1_heatmap.png")
    plt.close()

def plot_training_histories(models_info):
    plt.figure(figsize=(12, 5))
    
    # 1. Porównanie funkcji straty
    plt.subplot(1, 2, 1)
    loss_plotted = False
    for m in models_info:
        if th := m.get("training_history"):
            try:
                data = np.load(th)
                if "val_loss" in data.files or "val_losses" in data.files:
                    vl = data["val_loss"] if "val_loss" in data.files else data["val_losses"]
                    plt.plot(vl, label=f"{m['model']} (Val Loss)")
                    loss_plotted = True
                if "train_loss" in data.files or "train_losses" in data.files:
                    tl = data["train_loss"] if "train_loss" in data.files else data["train_losses"]
                    plt.plot(tl, label=f"{m['model']} (Train Loss)")
                    loss_plotted = True
            except Exception:
                pass
    plt.title("Porównanie funkcji straty (Loss)")
    plt.xlabel("Epoka")
    plt.ylabel("Loss")
    if loss_plotted:
        plt.legend()
    else:
        plt.text(0.5, 0.5, "Brak danych loss do wykresu", ha="center", va="center")
    
    # 2. Porównanie dokładności
    plt.subplot(1, 2, 2)
    acc_plotted = False
    for m in models_info:
        if th := m.get("training_history"):
            try:
                data = np.load(th)
                if "val_acc" in data.files or "val_accs" in data.files:
                    va = data["val_acc"] if "val_acc" in data.files else data["val_accs"]
                    plt.plot(va, label=f"{m['model']} (Val Acc)")
                    acc_plotted = True
                if "train_acc" in data.files or "train_accs" in data.files:
                    ta = data["train_acc"] if "train_acc" in data.files else data["train_accs"]
                    plt.plot(ta, label=f"{m['model']} (Train Acc)")
                    acc_plotted = True
            except Exception:
                pass
    plt.title("Porównanie dokładności (Accuracy)")
    plt.xlabel("Epoka")
    plt.ylabel("Accuracy")
    if acc_plotted:
        plt.legend()
    else:
        plt.text(0.5, 0.5, "Brak danych accuracy do wykresu", ha="center", va="center")
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "comparison_training_histories.png")
    plt.close()

def copy_and_plot_confusion_matrices(models_info):
    fig, axes = plt.subplots(1, len(models_info), figsize=(6*len(models_info), 5))
    if len(models_info) == 1: axes = [axes]
    
    for ax, m in zip(axes, models_info):
        if not m.get("has_ytrue"): continue
        arr = m["pred_npz_arr"]
        
        y_true = arr.get("y_true", arr.get("y_test"))
        y_pred = arr.get("y_pred", arr.get("preds"))
        
        if y_pred is None and "p_test" in arr: y_pred = np.argmax(arr["p_test"], axis=1)
        classes = [str(c) for c in arr.get("classes", np.unique(y_true))]
        
        if y_true is not None and y_pred is not None:
            cm = confusion_matrix(y_true, y_pred)
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(cm_norm, annot=False, cmap="Blues", ax=ax, xticklabels=False, yticklabels=False)
            ax.set_title(f"Macierz Pomyłek: {m['model']}")
            ax.set_xlabel("Predykcje")
            ax.set_ylabel("Rzeczywiste")
            
    plt.tight_layout()
    plt.savefig(OUT_DIR / "comparison_confusion_matrices.png")
    plt.close()

# ==========================================
# GŁÓWNA LOGIKA
# ==========================================
def main():
    print(f"Uruchamiam skrypt porównujący w katalogu: {THIS_DIR}")
    
    candidates = [
        ("CNN", ROOT / "Pokemon_CNN" / "outputs_cnn"),
        ("ResNet18", ROOT / "Pokemon_ResNet18" / "outputs_resnet18"),
        ("RandomForest_Hybryda", ROOT / "Pokemon_RandomForest" / "outputs_rf_resnet18"),
    ]
    
    models_info = []
    for name, outdir in candidates:
        if outdir.exists():
            models_info.append(collect_model_info(name, outdir))
        else:
            print(f"[!] Ostrzeżenie: Brak katalogu dla modelu {name}: {outdir}")

    if not models_info:
        print("Nie znaleziono danych żadnego modelu. Zakończenie pracy.")
        return

    # Zbieranie metryk
    df, per_class_df = unify_metrics(models_info)
    df.to_csv(OUT_DIR / "comparison_overall_metrics.csv")
    per_class_df.to_csv(OUT_DIR / "comparison_per_class_f1.csv")
    
    compute_model_size_table(models_info)
    
    # Rysowanie wykresów
    plot_overall_metrics(df)
    plot_per_class_heatmap(per_class_df)
    plot_auc_roc_curves(models_info)
    plot_training_histories(models_info)
    copy_and_plot_confusion_matrices(models_info)

    # Backup pełnego stanu
    # Usuwamy zrzuty numpy z JSON by zapobiec błędom serializacji
    clean_info = [{k:v for k,v in m.items() if k != "pred_npz_arr"} for m in models_info]
    with open(OUT_DIR / "models_info_summary.json", "w", encoding="utf-8") as f:
        json.dump(clean_info, f, indent=2)

    print("\nZakończono pomyślnie. Pliki zapisane w:", OUT_DIR)

if __name__ == "__main__":
    main()