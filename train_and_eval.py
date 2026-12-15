"""
NASA KC1 Yazılım Hata Tahmini (Software Defect Prediction)
Eğitim, 5-Katlı Tabakalı Çapraz Doğrulama (Deney 1), Final Test (Deney 2)
ve Akademik Poster Grafiği Üretim Scripti.

Kullanım:
    python train_and_eval.py
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from model import DefectMLP, count_parameters, get_architecture_summary


# ==============================================================================
# SABİTLER VE HİPERPARAMETRELER
# ==============================================================================
SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 120
EARLY_STOPPING_PATIENCE = 20
N_FOLDS = 5
TEST_SIZE = 0.20
VAL_RATIO_INTERNAL = 0.15

BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
PLOTS_DIR = BASE_DIR / "poster" / "poster_grafikler"
SAMPLES_DIR = BASE_DIR / "ornek_veriler"


def set_seed(seed: int = SEED) -> None:
    """Tam tekrarlanabilirlik (reproducibility) için tüm rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_kc1_dataset() -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """
    OpenML üzerinden NASA KC1 Software Defect Prediction veri setini indirir,
    özellikleri sayısallaştırır ve hedef sütunu ('defects') 0/1 ikili formata çevirir.
    """
    print("[1/5] NASA KC1 veri seti OpenML üzerinden yükleniyor...")
    data_cache_dir = BASE_DIR / "data_cache"
    data_cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = fetch_openml(
        name="kc1", version=1, as_frame=True, data_home=str(data_cache_dir)
    )
    df_features = dataset.data.copy()
    target = dataset.target.copy()

    # Tüm özellikleri sayısal formata zorla (olası string/eksik değerleri NaN yap)
    for col in df_features.columns:
        df_features[col] = pd.to_numeric(df_features[col], errors="coerce")

    # Hedef sütunu binary (1: Hatalı/Riskli, 0: Temiz) formatına çevir
    y = (
        target.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})
        .to_numpy(dtype=np.int64)
    )

    if np.isnan(y).any():
        raise ValueError("Hedef sütunda dönüştürülemeyen değerler bulundu!")

    feature_names = list(df_features.columns)
    n_samples = len(y)
    n_pos = int(y.sum())
    n_neg = n_samples - n_pos
    n_missing = int(df_features.isna().sum().sum())

    print(f"    Toplam Örnek Sayısı  : {n_samples}")
    print(f"    Özellik Sayısı       : {len(feature_names)}")
    print(f"    Temiz Modül (0)      : {n_neg} (%{100.0 * n_neg / n_samples:.2f})")
    print(f"    Hatalı Modül (1)     : {n_pos} (%{100.0 * n_pos / n_samples:.2f})")
    print(f"    Eksik Değer Sayısı   : {n_missing}")

    return df_features, y, feature_names


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """İkili sınıflandırma için kapsamlı akademik metrikleri hesaplar."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def preprocess_fit_transform(
    X_train: np.ndarray, X_eval_list: List[np.ndarray]
) -> Tuple[np.ndarray, List[np.ndarray], SimpleImputer, StandardScaler]:
    """
    Veri sızıntısını (data leakage) önlemek için SimpleImputer ve StandardScaler
    KESİNLİKLE yalnızca X_train üzerinde fit edilir, diğer setlere transform uygulanır.
    """
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train_imp)

    transformed_evals = []
    for X_eval in X_eval_list:
        X_eval_imp = imputer.transform(X_eval)
        X_eval_scaled = scaler.transform(X_eval_imp)
        transformed_evals.append(X_eval_scaled)

    return X_train_scaled, transformed_evals, imputer, scaler


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: List[int],
    dropout_rate: float,
    use_batchnorm: bool,
    device: torch.device,
    seed: int = SEED,
) -> Tuple[DefectMLP, List[float], List[float], int]:
    """
    Sıfırdan yazılmış DefectMLP modelini BCEWithLogitsLoss(pos_weight=...) ile eğitir.
    Validation kaybına göre Early Stopping uygular ve en iyi ağırlıkları geri yükler.
    """
    set_seed(seed)

    model = DefectMLP(
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims,
        dropout_rate=dropout_rate,
        use_batchnorm=use_batchnorm,
    ).to(device)

    # Sınıf dengesizliği için pozitif sınıf ağırlığı sadece eğitim setinden hesaplanır
    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(int(len(y_train) - n_pos), 1)
    pos_weight_val = n_neg / n_pos
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8
    )

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    # BatchNorm1d tek örneklik son batch'te hata vermesin diye drop_last kontrolü
    drop_last = use_batchnorm and (len(train_dataset) % BATCH_SIZE == 1)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=drop_last
    )

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    train_losses: List[float] = []
    val_losses: List[float] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item() * batch_x.size(0)
            total_samples += batch_x.size(0)

        epoch_train_loss = running_loss / max(total_samples, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            epoch_val_loss = criterion(val_logits, y_val_t).item()

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        scheduler.step(epoch_val_loss)

        if epoch_val_loss < best_val_loss - 1e-4:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOPPING_PATIENCE:
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model, train_losses, val_losses, best_epoch


def predict_proba_mlp(
    model: DefectMLP, X: np.ndarray, device: torch.device
) -> np.ndarray:
    """Eğitilmiş PyTorch modelinden olasılık tahminleri (sigmoid) üretir."""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32, device=device)
        logits = model(X_t)
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs


def run_experiment_1_cv(
    X: np.ndarray, y: np.ndarray, device: torch.device
) -> Tuple[List[Dict], Dict]:
    """
    Deney 1: 5-Katlı Tabakalı Çapraz Doğrulama (5-Fold Stratified CV)
    Farklı YSA mimarilerini ve Lojistik Regresyon baseline modelini aynı bölmelerde karşılaştırır.
    """
    print("\n[2/5] Deney 1 Başlıyor: 5-Katlı Tabakalı Çapraz Doğrulama (Mimari & Baseline Karşılaştırması)...")

    architectures = [
        {"name": "YSA [4]", "hidden_dims": [4], "dropout": 0.0, "batchnorm": True},
        {"name": "YSA [8]", "hidden_dims": [8], "dropout": 0.0, "batchnorm": True},
        {"name": "YSA [16]", "hidden_dims": [16], "dropout": 0.0, "batchnorm": True},
        {"name": "YSA [32]", "hidden_dims": [32], "dropout": 0.10, "batchnorm": True},
        {"name": "YSA [32-16 + Dropout]", "hidden_dims": [32, 16], "dropout": 0.25, "batchnorm": True},
        {"name": "YSA [64-32 + Dropout]", "hidden_dims": [64, 32], "dropout": 0.30, "batchnorm": True},
    ]

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(X, y))

    # --- Baseline: Lojistik Regresyon (class_weight='balanced') ---
    lr_fold_metrics = []
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        X_tr_raw, y_tr = X[train_idx], y[train_idx]
        X_va_raw, y_va = X[val_idx], y[val_idx]

        X_tr_s, [X_va_s], _, _ = preprocess_fit_transform(X_tr_raw, [X_va_raw])

        lr = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=SEED
        )
        lr.fit(X_tr_s, y_tr)
        y_prob = lr.predict_proba(X_va_s)[:, 1]
        lr_fold_metrics.append(compute_metrics(y_va, y_prob))

    baseline_summary = {
        "name": "Lojistik Regresyon (Baseline)",
        "param_count": int(X.shape[1] + 1),
        "cv_metrics": {
            m: {
                "mean": float(np.mean([fm[m] for fm in lr_fold_metrics])),
                "std": float(np.std([fm[m] for fm in lr_fold_metrics], ddof=1)),
            }
            for m in lr_fold_metrics[0].keys()
        },
    }
    print(
        f"    {baseline_summary['name']:<26} | Param: {baseline_summary['param_count']:<5} | "
        f"F1: {baseline_summary['cv_metrics']['f1']['mean']:.4f} ± {baseline_summary['cv_metrics']['f1']['std']:.4f} | "
        f"MCC: {baseline_summary['cv_metrics']['mcc']['mean']:.4f} ± {baseline_summary['cv_metrics']['mcc']['std']:.4f} | "
        f"AUC: {baseline_summary['cv_metrics']['roc_auc']['mean']:.4f}"
    )

    # --- YSA Mimarileri ---
    ysa_results = []
    for arch in architectures:
        fold_metrics = []
        temp_model = DefectMLP(
            input_dim=X.shape[1],
            hidden_dims=arch["hidden_dims"],
            dropout_rate=arch["dropout"],
            use_batchnorm=arch["batchnorm"],
        )
        param_count = count_parameters(temp_model)

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            X_tr_full, y_tr_full = X[train_idx], y[train_idx]
            X_va_raw, y_va = X[val_idx], y[val_idx]

            # CV doğrulama katmanına sızıntı olmaması için Early Stopping iç bölme ile yapılır
            X_tr_sub, X_es_val, y_tr_sub, y_es_val = train_test_split(
                X_tr_full,
                y_tr_full,
                test_size=VAL_RATIO_INTERNAL,
                stratify=y_tr_full,
                random_state=SEED + fold_idx,
            )

            X_tr_s, [X_es_s, X_va_s], _, _ = preprocess_fit_transform(
                X_tr_sub, [X_es_val, X_va_raw]
            )

            model, _, _, _ = train_pytorch_mlp(
                X_train=X_tr_s,
                y_train=y_tr_sub,
                X_val=X_es_s,
                y_val=y_es_val,
                hidden_dims=arch["hidden_dims"],
                dropout_rate=arch["dropout"],
                use_batchnorm=arch["batchnorm"],
                device=device,
                seed=SEED + fold_idx,
            )

            y_prob = predict_proba_mlp(model, X_va_s, device)
            fold_metrics.append(compute_metrics(y_va, y_prob))

        summary = {
            "name": arch["name"],
            "hidden_dims": arch["hidden_dims"],
            "dropout": arch["dropout"],
            "batchnorm": arch["batchnorm"],
            "param_count": int(param_count),
            "cv_metrics": {
                m: {
                    "mean": float(np.mean([fm[m] for fm in fold_metrics])),
                    "std": float(np.std([fm[m] for fm in fold_metrics], ddof=1)),
                }
                for m in fold_metrics[0].keys()
            },
        }
        ysa_results.append(summary)
        print(
            f"    {summary['name']:<26} | Param: {summary['param_count']:<5} | "
            f"F1: {summary['cv_metrics']['f1']['mean']:.4f} ± {summary['cv_metrics']['f1']['std']:.4f} | "
            f"MCC: {summary['cv_metrics']['mcc']['mean']:.4f} ± {summary['cv_metrics']['mcc']['std']:.4f} | "
            f"AUC: {summary['cv_metrics']['roc_auc']['mean']:.4f}"
        )

    return ysa_results, baseline_summary


def generate_academic_plots(
    ysa_results: List[Dict],
    baseline_summary: Dict,
    cm_test: np.ndarray,
    train_losses: List[float],
    val_losses: List[float],
    best_epoch: int,
    y_test: np.ndarray,
    ysa_test_probs: np.ndarray,
    lr_test_probs: np.ndarray,
    best_arch_name: str,
) -> None:
    """
    Akademik A1/A2 poster için 300 DPI, Türkçe etiketli 4 adet yüksek çözünürlüklü PNG üretir.
    """
    print("\n[4/5] 300 DPI Akademik Poster Grafikleri üretiliyor...")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    # ------------------------------------------------------------------
    # Şekil 1: Mimari Karşılaştırma (CV F1 ve CV MCC + Hata Çubukları + Baseline)
    # ------------------------------------------------------------------
    names = [r["name"] for r in ysa_results]
    f1_means = [r["cv_metrics"]["f1"]["mean"] for r in ysa_results]
    f1_stds = [r["cv_metrics"]["f1"]["std"] for r in ysa_results]
    mcc_means = [r["cv_metrics"]["mcc"]["mean"] for r in ysa_results]
    mcc_stds = [r["cv_metrics"]["mcc"]["std"] for r in ysa_results]

    lr_f1 = baseline_summary["cv_metrics"]["f1"]["mean"]
    lr_mcc = baseline_summary["cv_metrics"]["mcc"]["mean"]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bars1 = ax.bar(
        x - width / 2,
        f1_means,
        width,
        yerr=f1_stds,
        capsize=4,
        label="YSA F1-Skoru (Ort. ± SS)",
        color="#1f4e79",
        edgecolor="#0f2942",
        linewidth=0.8,
        error_kw={"elinewidth": 1.2, "ecolor": "#0f2942"},
    )
    bars2 = ax.bar(
        x + width / 2,
        mcc_means,
        width,
        yerr=mcc_stds,
        capsize=4,
        label="YSA MCC (Ort. ± SS)",
        color="#2e8b57",
        edgecolor="#174d30",
        linewidth=0.8,
        error_kw={"elinewidth": 1.2, "ecolor": "#174d30"},
    )

    ax.axhline(
        lr_f1,
        color="#c0392b",
        linestyle="--",
        linewidth=1.8,
        label=f"Lojistik Regresyon Baseline F1 ({lr_f1:.3f})",
    )
    ax.axhline(
        lr_mcc,
        color="#e67e22",
        linestyle=":",
        linewidth=2.0,
        label=f"Lojistik Regresyon Baseline MCC ({lr_mcc:.3f})",
    )

    for bar, val in zip(bars1, f1_means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.012,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1f4e79",
        )
    for bar, val in zip(bars2, mcc_means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.012,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e6b43",
        )

    ax.set_title("5-Katlı Çapraz Doğrulama: YSA Mimarileri vs Lojistik Regresyon (NASA KC1)")
    ax.set_ylabel("Skor Değeri")
    ax.set_xlabel("Sinir Ağı Mimarisi")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    y_max = max(max(f1_means) + max(f1_stds), lr_f1) + 0.12
    ax.set_ylim(0.0, min(1.0, max(0.75, y_max)))
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "fig1_mimari_karsilastirma.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Şekil 2: Karışıklık Matrisi (Final Test Seti)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    total = cm_test.sum()
    row_sums = cm_test.sum(axis=1, keepdims=True)
    annot_labels = np.empty_like(cm_test, dtype=object)
    for i in range(2):
        for j in range(2):
            count = cm_test[i, j]
            pct_row = 100.0 * count / max(row_sums[i, 0], 1)
            pct_tot = 100.0 * count / max(total, 1)
            annot_labels[i, j] = f"{count}\n(Sınıf: %{pct_row:.1f})\n(Genel: %{pct_tot:.1f})"

    sns.heatmap(
        cm_test,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="white",
        xticklabels=["Temiz (0)", "Hatalı / Riskli (1)"],
        yticklabels=["Temiz (0)", "Hatalı / Riskli (1)"],
        annot_kws={"size": 10.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Final Test Seti Karışıklık Matrisi ({best_arch_name})")
    ax.set_xlabel("Tahmin Edilen Sınıf")
    ax.set_ylabel("Gerçek Sınıf")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "fig2_karisiklik_matrisi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Şekil 3: Eğitim ve Doğrulama Kayıp Eğrisi
    # ------------------------------------------------------------------
    epochs = np.arange(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(
        epochs,
        train_losses,
        label="Eğitim Kaybı (Train Loss)",
        color="#1f4e79",
        linewidth=2.2,
    )
    ax.plot(
        epochs,
        val_losses,
        label="Doğrulama Kaybı (Validation Loss)",
        color="#d35400",
        linewidth=2.2,
    )
    ax.axvline(
        best_epoch,
        color="#27ae60",
        linestyle="--",
        linewidth=1.6,
        label=f"En İyi Model (Early Stopping - Epoch {best_epoch})",
    )
    ax.scatter(
        [best_epoch],
        [val_losses[best_epoch - 1]],
        color="#27ae60",
        zorder=5,
        s=55,
    )

    ax.set_title(f"Eğitim ve Doğrulama Kayıp Eğrisi ({best_arch_name})")
    ax.set_xlabel("Epoch Sayısı")
    ax.set_ylabel("Ağırlıklı BCE Kaybı (BCEWithLogitsLoss)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "fig3_egitim_kayip_egrisi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Şekil 4: ROC-AUC Eğrisi (En İyi YSA vs Lojistik Regresyon)
    # ------------------------------------------------------------------
    fpr_ysa, tpr_ysa, _ = roc_curve(y_test, ysa_test_probs)
    auc_ysa = roc_auc_score(y_test, ysa_test_probs)

    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_test_probs)
    auc_lr = roc_auc_score(y_test, lr_test_probs)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    ax.plot(
        fpr_ysa,
        tpr_ysa,
        color="#1f4e79",
        linewidth=2.4,
        label=f"{best_arch_name} (ROC-AUC = {auc_ysa:.4f})",
    )
    ax.plot(
        fpr_lr,
        tpr_lr,
        color="#c0392b",
        linestyle="--",
        linewidth=2.0,
        label=f"Lojistik Regresyon Baseline (ROC-AUC = {auc_lr:.4f})",
    )
    ax.plot(
        [0, 1],
        [0, 1],
        color="#7f8c8d",
        linestyle=":",
        linewidth=1.5,
        label="Rastgele Sınıflandırıcı (AUC = 0.5000)",
    )
    ax.fill_between(fpr_ysa, tpr_ysa, alpha=0.10, color="#1f4e79")

    ax.set_title("Final Test Seti ROC Eğrisi Karşılaştırması (NASA KC1)")
    ax.set_xlabel("Yanlış Pozitif Oranı (False Positive Rate)")
    ax.set_ylabel("Doğru Pozitif Oranı (True Positive Rate / Recall)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "fig4_roc_egrisi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"    Grafikler kaydedildi: {PLOTS_DIR}")


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("NASA KC1 YAZILIM HATA TAHMİNİ - SIFIRDAN PYTORCH YSA DENEY SÜRECİ")
    print(f"Çalışma Cihazı: {device}")
    print("=" * 72)

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Veri Setini Yükle
    df_X, y, feature_names = load_kc1_dataset()
    X_np = df_X.to_numpy(dtype=np.float64)

    # 2. Deney 1: 5-Fold Stratified CV
    ysa_cv_results, baseline_cv_summary = run_experiment_1_cv(X_np, y, device)

    # En iyi YSA mimarisini CV MCC (eşitlikte CV F1) skoruna göre seç
    best_arch = max(
        ysa_cv_results,
        key=lambda r: (r["cv_metrics"]["mcc"]["mean"], r["cv_metrics"]["f1"]["mean"]),
    )
    print(
        f"\n>>> Deney 1 Kazanan YSA Mimarisi: {best_arch['name']} "
        f"(CV F1={best_arch['cv_metrics']['f1']['mean']:.4f}, "
        f"CV MCC={best_arch['cv_metrics']['mcc']['mean']:.4f})"
    )

    # 3. Deney 2: Final %80 Eğitim / %20 Test Ayrımı
    print("\n[3/5] Deney 2 Başlıyor: Final %80 Eğitim / %20 Test Değerlendirmesi...")
    X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
        X_np, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )

    # Early stopping ve kayıp eğrisi için %80 eğitim setinden %15 doğrulama bölmesi ayır
    X_train_sub, X_val_sub, y_train_sub, y_val_sub = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VAL_RATIO_INTERNAL,
        stratify=y_train_full,
        random_state=SEED,
    )

    # Veri sızıntısız ön işleme (yalnızca X_train_sub'a fit!)
    X_train_s, [X_val_s, X_test_s], imputer, scaler = preprocess_fit_transform(
        X_train_sub, [X_val_sub, X_test_raw]
    )

    # En iyi YSA mimarisini eğit
    best_model, train_losses, val_losses, best_epoch = train_pytorch_mlp(
        X_train=X_train_s,
        y_train=y_train_sub,
        X_val=X_val_s,
        y_val=y_val_sub,
        hidden_dims=best_arch["hidden_dims"],
        dropout_rate=best_arch["dropout"],
        use_batchnorm=best_arch["batchnorm"],
        device=device,
        seed=SEED,
    )

    ysa_test_probs = predict_proba_mlp(best_model, X_test_s, device)
    ysa_test_preds = (ysa_test_probs >= 0.5).astype(np.int64)
    ysa_test_metrics = compute_metrics(y_test, ysa_test_probs)
    cm_test = confusion_matrix(y_test, ysa_test_preds)

    # Aynı eğitim/test ayrımında Lojistik Regresyon Baseline testi
    lr_final = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=SEED
    )
    lr_final.fit(X_train_s, y_train_sub)
    lr_test_probs = lr_final.predict_proba(X_test_s)[:, 1]
    lr_test_metrics = compute_metrics(y_test, lr_test_probs)

    print("\n" + get_architecture_summary(best_model))
    print(f"\nFinal Test Seti Sonuçları (n={len(y_test)}, Hatalı={int(y_test.sum())}, Temiz={int(len(y_test)-y_test.sum())}):")
    print(
        f"  En İyi YSA ({best_arch['name']}) -> "
        f"Acc: {ysa_test_metrics['accuracy']:.4f} | "
        f"Prec: {ysa_test_metrics['precision']:.4f} | "
        f"Rec: {ysa_test_metrics['recall']:.4f} | "
        f"F1: {ysa_test_metrics['f1']:.4f} | "
        f"MCC: {ysa_test_metrics['mcc']:.4f} | "
        f"ROC-AUC: {ysa_test_metrics['roc_auc']:.4f}"
    )
    print(
        f"  Lojistik Regresyon Baseline     -> "
        f"Acc: {lr_test_metrics['accuracy']:.4f} | "
        f"Prec: {lr_test_metrics['precision']:.4f} | "
        f"Rec: {lr_test_metrics['recall']:.4f} | "
        f"F1: {lr_test_metrics['f1']:.4f} | "
        f"MCC: {lr_test_metrics['mcc']:.4f} | "
        f"ROC-AUC: {lr_test_metrics['roc_auc']:.4f}"
    )
    print(f"  Karışıklık Matrisi (TN, FP / FN, TP):\n{cm_test}")

    # 4. Grafikleri Üret
    generate_academic_plots(
        ysa_results=ysa_cv_results,
        baseline_summary=baseline_cv_summary,
        cm_test=cm_test,
        train_losses=train_losses,
        val_losses=val_losses,
        best_epoch=best_epoch,
        y_test=y_test,
        ysa_test_probs=ysa_test_probs,
        lr_test_probs=lr_test_probs,
        best_arch_name=best_arch["name"],
    )

    # 5. Model, Ön İşleme Nesneleri, Meta Veriler ve Sunum Örnek CSV'lerini Kaydet
    print("\n[5/5] Model dosyaları ve sunum örnek test verileri kaydediliyor...")

    checkpoint = {
        "model_state_dict": best_model.state_dict(),
        "input_dim": best_model.input_dim,
        "hidden_dims": best_model.hidden_dims,
        "dropout_rate": best_model.dropout_rate,
        "use_batchnorm": best_model.use_batchnorm,
        "model_name": best_arch["name"],
        "param_count": count_parameters(best_model),
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, SAVED_MODELS_DIR / "best_model.pth")
    joblib.dump(scaler, SAVED_MODELS_DIR / "scaler.pkl")
    joblib.dump(imputer, SAVED_MODELS_DIR / "imputer.pkl")

    with open(SAVED_MODELS_DIR / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)

    # Özellik istatistikleri (Streamlit arayüzündeki varsayılan/min/max değerler için)
    feature_stats = {}
    for col in feature_names:
        series = df_X[col].dropna()
        feature_stats[col] = {
            "median": float(series.median()),
            "mean": float(series.mean()),
            "min": float(series.min()),
            "max": float(series.max()),
            "p95": float(series.quantile(0.95)),
        }

    n_pos_train = int(y_train_sub.sum())
    n_neg_train = int(len(y_train_sub) - n_pos_train)

    experiment_summary = {
        "dataset": {
            "name": "NASA KC1 (OpenML v1)",
            "total_samples": int(len(y)),
            "num_features": int(len(feature_names)),
            "clean_count": int(len(y) - y.sum()),
            "defect_count": int(y.sum()),
            "defect_ratio_pct": round(100.0 * float(y.sum()) / len(y), 2),
            "missing_values": int(df_X.isna().sum().sum()),
            "train_sub_samples": int(len(y_train_sub)),
            "val_sub_samples": int(len(y_val_sub)),
            "test_samples": int(len(y_test)),
            "test_defect_count": int(y_test.sum()),
            "test_clean_count": int(len(y_test) - y_test.sum()),
            "pos_weight_used": round(n_neg_train / max(n_pos_train, 1), 4),
        },
        "hyperparameters": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "optimizer": "AdamW",
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=8)",
            "loss_function": "BCEWithLogitsLoss(pos_weight)",
            "cv_folds": N_FOLDS,
        },
        "cv_baseline": baseline_cv_summary,
        "cv_ysa_results": ysa_cv_results,
        "best_architecture": {
            "name": best_arch["name"],
            "hidden_dims": best_arch["hidden_dims"],
            "dropout": best_arch["dropout"],
            "batchnorm": best_arch["batchnorm"],
            "param_count": best_arch["param_count"],
            "best_epoch": best_epoch,
            "total_epochs_run": len(train_losses),
            "architecture_summary": get_architecture_summary(best_model),
        },
        "final_test_ysa": ysa_test_metrics,
        "final_test_baseline": lr_test_metrics,
        "confusion_matrix_test": cm_test.tolist(),
        "feature_stats": feature_stats,
    }

    with open(SAVED_MODELS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, ensure_ascii=False, indent=2)

    # Canlı sunum için test setinden 10 örnek (3 hatalı + 7 temiz dengeli rastgele seçim)
    df_test_full = pd.DataFrame(X_test_raw, columns=feature_names)
    df_test_full["defects"] = y_test

    rng = np.random.RandomState(SEED)
    pos_indices = df_test_full.index[df_test_full["defects"] == 1].to_numpy()
    neg_indices = df_test_full.index[df_test_full["defects"] == 0].to_numpy()

    n_sample_pos = min(3, len(pos_indices))
    n_sample_neg = 10 - n_sample_pos
    chosen_pos = rng.choice(pos_indices, size=n_sample_pos, replace=False)
    chosen_neg = rng.choice(neg_indices, size=n_sample_neg, replace=False)
    chosen_all = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(chosen_all)

    df_sample_labeled = df_test_full.loc[chosen_all].reset_index(drop=True)
    df_sample_unlabeled = df_sample_labeled.drop(columns=["defects"])

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    df_sample_unlabeled.to_csv(SAMPLES_DIR / "ornek_test_verisi.csv", index=False)
    df_sample_labeled.to_csv(SAMPLES_DIR / "ornek_test_verisi_etiketli.csv", index=False)

    print(f"    Model kaydedildi       : {SAVED_MODELS_DIR / 'best_model.pth'}")
    print(f"    Ön işleme kaydedildi   : scaler.pkl, imputer.pkl, feature_names.json")
    print(f"    Örnek test CSV'leri    : ornek_test_verisi.csv, ornek_test_verisi_etiketli.csv")
    print("\nTüm deney ve kayıt işlemleri başarıyla tamamlandı!")


if __name__ == "__main__":
    main()
