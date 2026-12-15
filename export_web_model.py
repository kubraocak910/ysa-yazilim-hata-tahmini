"""
Eğitilmiş PyTorch DefectMLP ağırlıklarını, SimpleImputer ve StandardScaler
parametrelerini saf JavaScript ile tarayıcıda birebir çalışacak şekilde
web_demo/model_data.json dosyasına aktarır ve sayısal eşitliği doğrular.
"""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from model import DefectMLP


def main() -> None:
    base = Path(__file__).resolve().parent
    saved = base / "saved_models"
    web_dir = base / "web_demo"
    web_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(saved / "best_model.pth", map_location="cpu", weights_only=False)
    scaler = joblib.load(saved / "scaler.pkl")
    imputer = joblib.load(saved / "imputer.pkl")

    with open(saved / "feature_names.json", "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    with open(saved / "experiment_results.json", "r", encoding="utf-8") as f:
        exp_results = json.load(f)

    model = DefectMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=checkpoint["hidden_dims"],
        dropout_rate=checkpoint["dropout_rate"],
        use_batchnorm=checkpoint["use_batchnorm"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Katman ağırlıklarını sırayla çıkar (Linear -> BatchNorm1d -> ReLU -> Linear)
    layers_export = []
    for layer in model.network:
        if isinstance(layer, torch.nn.Linear):
            layers_export.append(
                {
                    "type": "linear",
                    "weight": layer.weight.detach().cpu().numpy().tolist(),
                    "bias": layer.bias.detach().cpu().numpy().tolist(),
                }
            )
        elif isinstance(layer, torch.nn.BatchNorm1d):
            layers_export.append(
                {
                    "type": "batchnorm1d",
                    "weight": layer.weight.detach().cpu().numpy().tolist(),
                    "bias": layer.bias.detach().cpu().numpy().tolist(),
                    "running_mean": layer.running_mean.detach().cpu().numpy().tolist(),
                    "running_var": layer.running_var.detach().cpu().numpy().tolist(),
                    "eps": float(layer.eps),
                }
            )
        elif isinstance(layer, torch.nn.ReLU):
            layers_export.append({"type": "relu"})

    df_samples = pd.read_csv(base / "ornek_veriler" / "ornek_test_verisi_etiketli.csv")

    # PyTorch vs Saf Matematik doğrulaması
    X_raw = df_samples[feature_names].to_numpy(dtype=np.float64)
    X_s = scaler.transform(imputer.transform(X_raw))
    with torch.no_grad():
        pt_probs = torch.sigmoid(model(torch.tensor(X_s, dtype=torch.float32))).numpy()

    # Manuel ileri yayılım kontrolü
    manual_probs = []
    for row in X_raw:
        x = np.where(np.isnan(row), imputer.statistics_, row)
        x = (x - scaler.mean_) / scaler.scale_
        for lyr in layers_export:
            if lyr["type"] == "linear":
                x = np.dot(np.array(lyr["weight"]), x) + np.array(lyr["bias"])
            elif lyr["type"] == "batchnorm1d":
                x = (x - np.array(lyr["running_mean"])) / np.sqrt(
                    np.array(lyr["running_var"]) + lyr["eps"]
                )
                x = x * np.array(lyr["weight"]) + np.array(lyr["bias"])
            elif lyr["type"] == "relu":
                x = np.maximum(0.0, x)
        manual_probs.append(float(1.0 / (1.0 + np.exp(-x[0]))))

    max_diff = float(np.max(np.abs(pt_probs - np.array(manual_probs))))
    assert max_diff < 1e-5, f"Ağırlık aktarım farkı yüksek: {max_diff}"
    print(f"PyTorch <-> Web JS matematik doğrulaması BAŞARILI (max fark: {max_diff:.2e})")

    payload = {
        "model_name": checkpoint["model_name"],
        "param_count": checkpoint["param_count"],
        "hidden_dims": checkpoint["hidden_dims"],
        "best_epoch": checkpoint["best_epoch"],
        "feature_names": feature_names,
        "imputer_medians": imputer.statistics_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "layers": layers_export,
        "sample_modules": df_samples.to_dict(orient="records"),
        "experiment_results": exp_results,
    }

    with open(web_dir / "model_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    # Statik varlıkları web_demo içine kopyala
    if (base / "poster" / "baibu_logo.png").exists():
        shutil.copy2(base / "poster" / "baibu_logo.png", web_dir / "baibu_logo.png")
    for csv_name in ("ornek_test_verisi.csv", "ornek_test_verisi_etiketli.csv"):
        src_csv = base / "ornek_veriler" / csv_name
        if src_csv.exists():
            shutil.copy2(src_csv, web_dir / csv_name)

    plots_dst = web_dir / "poster_grafikler"
    plots_dst.mkdir(parents=True, exist_ok=True)
    for png in (base / "poster" / "poster_grafikler").glob("*.png"):
        shutil.copy2(png, plots_dst / png.name)

    print(f"Web demosu hazırlandı: {web_dir}")


if __name__ == "__main__":
    main()
