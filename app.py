"""
Yazılım Modülü Hata Riski Tahmin Sistemi (NASA KC1)
Canlı Sunum Web Arayüzü (Streamlit GUI)

Çalıştırma:
    streamlit run app.py
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from model import DefectMLP, get_architecture_summary


# ==============================================================================
# SAYFA YAPILANDIRMASI VE SABİTLER
# ==============================================================================
st.set_page_config(
    page_title="Yazılım Modülü Hata Riski Tahmin Sistemi (NASA KC1)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
PLOTS_DIR = BASE_DIR / "poster" / "poster_grafikler"
SAMPLE_LABELED_CSV = BASE_DIR / "ornek_veriler" / "ornek_test_verisi_etiketli.csv"

# Temel kod metrikleri için Türkçe açıklamalar
FEATURE_LABELS_TR: Dict[str, str] = {
    "loc": "Kod Satırı Sayısı (loc)",
    "v(g)": "Döngüsel Karmaşıklık - McCabe (v(g))",
    "ev(g)": "Temel Karmaşıklık (ev(g))",
    "iv(g)": "Tasarım Karmaşıklığı (iv(g))",
    "n": "Halstead Toplam Operatör+Operand (n)",
    "v": "Halstead Hacmi (v)",
    "l": "Halstead Program Uzunluğu (l)",
    "d": "Halstead Zorluk Derecesi (d)",
    "i": "Halstead Zeka İçeriği (i)",
    "e": "Halstead Eforu (e)",
    "b": "Halstead Tahmini Hata Sayısı (b)",
    "t": "Halstead Zaman Tahmini (t)",
    "lOCode": "Yürütülebilir Kod Satırı (lOCode)",
    "lOComment": "Yorum Satırı Sayısı (lOComment)",
    "lOBlank": "Boş Satır Sayısı (lOBlank)",
    "locCodeAndComment": "Kod+Yorum Satırı (locCodeAndComment)",
    "uniq_Op": "Benzersiz Operatör Sayısı (uniq_Op)",
    "uniq_Opnd": "Benzersiz Operand Sayısı (uniq_Opnd)",
    "total_Op": "Toplam Operatör Sayısı (total_Op)",
    "total_Opnd": "Toplam Operand Sayısı (total_Opnd)",
    "branchCount": "Dallanma Sayısı (branchCount)",
}

PRIMARY_FEATURES = [
    "loc",
    "v(g)",
    "ev(g)",
    "iv(g)",
    "n",
    "v",
    "d",
    "b",
    "lOCode",
    "lOComment",
    "branchCount",
]


# ==============================================================================
# GELECEK GELİŞTİRME İSKELETİ (PLACEHOLDER)
# ==============================================================================
def get_recommendation(risk_score: float, features: Dict[str, float]) -> str:
    """
    [GELECEK GELİŞTİRME İSKELETİ / PLACEHOLDER]
    Tahmin edilen hata riski olasılığına (0.0 - 1.0) ve statik kod metriklerine
    dayanarak yazılım ekibine yönelik iyileştirme/refactoring önerisi üretir.

    TODO (İleri Çalışma):
    - SHAP veya Integrated Gradients ile hangi metriğin riski artırdığını belirle.
    - Proje bazlı dinamik eşik değerleri ve otomatik kod inceleme (Code Review)
      kontrol listesi entegrasyonu ekle.
    """
    loc = features.get("loc", 0.0)
    vg = features.get("v(g)", 0.0)

    if risk_score >= 0.65:
        detail = []
        if vg > 10:
            detail.append("yüksek döngüsel karmaşıklığı (v(g)) azaltmak için fonksiyonu bölün")
        if loc > 50:
            detail.append("uzun kod bloğunu daha küçük modüllere ayırın")
        extra = f" Öncelikli aksiyon: {', '.join(detail)}." if detail else ""
        return (
            "Yüksek Hata Riski: Bu modül üretime alınmadan önce kıdemli geliştirici "
            f"kod incelemesi (Code Review) ve ek birim testleri (Unit Test) önerilir.{extra}"
        )
    elif risk_score >= 0.35:
        return (
            "Orta Hata Riski: Standart test kapsamının (branch coverage) artırılması "
            "ve sınır durumlarının (edge cases) kontrol edilmesi önerilir."
        )
    else:
        return (
            "Düşük Hata Riski: Modül metrikleri sağlıklı aralıkta görünüyor; "
            "standart CI/CD test süreci yeterlidir."
        )


# ==============================================================================
# MODEL VE ÖN İŞLEME YÜKLEME
# ==============================================================================
@st.cache_resource
def load_artifacts():
    """Eğitilmiş PyTorch modelini, ön işleme nesnelerini ve deney özetini yükler."""
    model_path = SAVED_MODELS_DIR / "best_model.pth"
    scaler_path = SAVED_MODELS_DIR / "scaler.pkl"
    imputer_path = SAVED_MODELS_DIR / "imputer.pkl"
    features_path = SAVED_MODELS_DIR / "feature_names.json"
    results_path = SAVED_MODELS_DIR / "experiment_results.json"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model dosyası bulunamadı! Lütfen önce 'python train_and_eval.py' komutunu çalıştırın."
        )

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = DefectMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=checkpoint["hidden_dims"],
        dropout_rate=checkpoint["dropout_rate"],
        use_batchnorm=checkpoint["use_batchnorm"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = joblib.load(scaler_path)
    imputer = joblib.load(imputer_path)

    with open(features_path, "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    experiment_results = {}
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            experiment_results = json.load(f)

    return model, scaler, imputer, feature_names, checkpoint, experiment_results


def predict_batch(
    df: pd.DataFrame,
    model: DefectMLP,
    scaler,
    imputer,
    feature_names: list,
) -> Tuple[np.ndarray, np.ndarray]:
    """Verilen DataFrame üzerinde ön işleme + PyTorch çıkarımı yapar."""
    X_ordered = df[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_imp = imputer.transform(X_ordered)
    X_scaled = scaler.transform(X_imp)

    with torch.no_grad():
        logits = model(torch.tensor(X_scaled, dtype=torch.float32))
        probs = torch.sigmoid(logits).numpy()

    preds = (probs >= 0.5).astype(int)
    return probs, preds


def risk_level_badge(prob: float) -> str:
    if prob >= 0.65:
        return "🔴 Yüksek Risk"
    elif prob >= 0.35:
        return "🟠 Orta Risk"
    return "🟢 Düşük Risk"


def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    candidates = ["defects", "defect", "label", "target", "y", "class"]
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def parse_binary_labels(series: pd.Series) -> Optional[np.ndarray]:
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "1": 1, "1.0": 1, "yes": 1, "false": 0, "0": 0, "0.0": 0, "no": 0})
    )
    if mapped.isna().any():
        return None
    return mapped.to_numpy(dtype=int)


# ==============================================================================
# ANA ARAYÜZ
# ==============================================================================
def main():
    st.title("🛡️ Yazılım Modülü Hata Riski Tahmin Sistemi (NASA KC1)")
    st.caption(
        "PyTorch (`torch.nn.Module`) ile sıfırdan geliştirilmiş Yapay Sinir Ağı tabanlı "
        "Yazılım Proje Yönetimi ve Kod Riski Analiz Aracı"
    )

    try:
        model, scaler, imputer, feature_names, checkpoint, exp_results = load_artifacts()
    except Exception as exc:
        st.error(f"Başlatma Hatası: {exc}")
        st.stop()

    # Yan Panel (Sidebar) Özeti
    with st.sidebar:
        st.header("📌 Sistem Özeti")
        st.markdown(f"**Aktif Model:** `{checkpoint.get('model_name', 'DefectMLP')}`")
        st.markdown(f"**Gizli Katmanlar:** `{checkpoint['hidden_dims']}`")
        st.markdown(f"**Dropout Oranı:** `{checkpoint['dropout_rate']}`")
        st.markdown(f"**Toplam Parametre:** `{checkpoint.get('param_count', 0):,}`")

        if exp_results:
            test_m = exp_results.get("final_test_ysa", {})
            st.divider()
            st.subheader("Final Test Performansı")
            c1, c2 = st.columns(2)
            c1.metric("F1-Skoru", f"{test_m.get('f1', 0):.3f}")
            c2.metric("MCC", f"{test_m.get('mcc', 0):.3f}")
            c3, c4 = st.columns(2)
            c3.metric("ROC-AUC", f"{test_m.get('roc_auc', 0):.3f}")
            c4.metric("Recall", f"{test_m.get('recall', 0):.3f}")

        st.divider()
        st.info(
            "💡 **Canlı Sunum İpucu:** Mod 1'de proje klasöründeki "
            "`ornek_test_verisi.csv` veya `ornek_test_verisi_etiketli.csv` "
            "dosyasını yükleyerek anlık test yapabilirsiniz."
        )

    tab1, tab2, tab3 = st.tabs(
        [
            "📂 Mod 1: Toplu CSV Analizi",
            "🎛️ Mod 2: Tekli Modül Testi",
            "🧠 Model Özeti ve Deney Sonuçları",
        ]
    )

    # ==========================================================================
    # MOD 1: TOPLU CSV YÜKLEME
    # ==========================================================================
    with tab1:
        st.subheader("Toplu Yazılım Modülü Risk Tahmini (.csv)")
        st.write(
            "NASA KC1 formatındaki 21 statik kod metriğini içeren herhangi bir `.csv` "
            "dosyasını yükleyin. Dosyada gerçek etiket sütunu (`defects`) varsa anlık "
            "F1-Skoru ve MCC metrikleri otomatik hesaplanır."
        )

        uploaded_file = st.file_uploader(
            "CSV Dosyası Yükleyin", type=["csv"], key="batch_csv_uploader"
        )

        if uploaded_file is not None:
            try:
                df_in = pd.read_csv(uploaded_file)
            except Exception as e:
                st.error(f"CSV okunurken hata oluştu: {e}")
                df_in = None

            if df_in is not None:
                missing_cols = [c for c in feature_names if c not in df_in.columns]
                if missing_cols:
                    st.error(
                        f"Yüklenen CSV dosyasında eksik özellik sütunları var: `{missing_cols}`"
                    )
                else:
                    probs, preds = predict_batch(df_in, model, scaler, imputer, feature_names)

                    df_out = pd.DataFrame(
                        {
                            "Modül No": np.arange(1, len(df_in) + 1),
                            "Kod Satırı (loc)": df_in["loc"].values,
                            "Karmaşıklık (v(g))": df_in["v(g)"].values,
                            "Risk Olasılığı (%)": np.round(probs * 100.0, 2),
                            "Tahmin": [
                                "Hatalı / Riskli (1)" if p == 1 else "Temiz (0)" for p in preds
                            ],
                            "Risk Seviyesi": [risk_level_badge(p) for p in probs],
                        }
                    )

                    label_col = detect_label_column(df_in)
                    y_true = parse_binary_labels(df_in[label_col]) if label_col else None

                    if y_true is not None:
                        df_out["Gerçek Etiket"] = [
                            "Hatalı (1)" if y == 1 else "Temiz (0)" for y in y_true
                        ]
                        df_out["Doğru mu?"] = [
                            "✅" if yt == yp else "❌" for yt, yp in zip(y_true, preds)
                        ]

                    # Özet Metrik Kartları
                    n_total = len(df_in)
                    n_risky = int(preds.sum())
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Toplam Analiz Edilen Modül", n_total)
                    m2.metric("Riskli Tahmin Edilen", f"{n_risky} (%{100*n_risky/max(n_total,1):.1f})")
                    m3.metric("Ortalama Hata Riski", f"%{100*float(np.mean(probs)):.1f}")

                    # Gerçek etiket varsa canlı performans metrikleri
                    if y_true is not None:
                        st.success(
                            f"Gerçek etiket sütunu (`{label_col}`) algılandı! Anlık değerlendirme metrikleri:"
                        )
                        k1, k2, k3, k4, k5 = st.columns(5)
                        k1.metric("F1-Skoru", f"{f1_score(y_true, preds, zero_division=0):.4f}")
                        k2.metric("MCC", f"{matthews_corrcoef(y_true, preds):.4f}")
                        k3.metric("Precision", f"{precision_score(y_true, preds, zero_division=0):.4f}")
                        k4.metric("Recall", f"{recall_score(y_true, preds, zero_division=0):.4f}")
                        if len(np.unique(y_true)) == 2:
                            k5.metric("ROC-AUC", f"{roc_auc_score(y_true, probs):.4f}")
                        else:
                            k5.metric("Accuracy", f"{accuracy_score(y_true, preds):.4f}")

                        cm = confusion_matrix(y_true, preds, labels=[0, 1])
                        with st.expander("Karışıklık Matrisi (Yüklenen Veri)"):
                            cm_df = pd.DataFrame(
                                cm,
                                index=["Gerçek: Temiz (0)", "Gerçek: Hatalı (1)"],
                                columns=["Tahmin: Temiz (0)", "Tahmin: Hatalı (1)"],
                            )
                            st.dataframe(cm_df, width="stretch")

                    st.dataframe(df_out, width="stretch", hide_index=True)

                    csv_bytes = df_out.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 Tahmin Sonuçlarını CSV Olarak İndir",
                        data=csv_bytes,
                        file_name="hata_riski_tahmin_sonuclari.csv",
                        mime="text/csv",
                    )

    # ==========================================================================
    # MOD 2: TEKLİ MANUEL / RASTGELE VERİ TESTİ
    # ==========================================================================
    with tab2:
        st.subheader("Tekli Yazılım Modülü Risk Analizi")
        feature_stats = exp_results.get("feature_stats", {})

        # Session state varsayılanlarını hazırla
        if "single_inputs" not in st.session_state:
            st.session_state.single_inputs = {
                col: float(feature_stats.get(col, {}).get("median", 0.0))
                for col in feature_names
            }
            st.session_state.sample_true_label = None

        col_btn1, col_btn2 = st.columns([1.4, 2.6])
        with col_btn1:
            if st.button("🎲 Rastgele Gerçek Modül Getir", width="stretch"):
                if SAMPLE_LABELED_CSV.exists():
                    df_samples = pd.read_csv(SAMPLE_LABELED_CSV)
                    row = df_samples.sample(n=1).iloc[0]
                    for col in feature_names:
                        st.session_state.single_inputs[col] = float(row[col])
                    st.session_state.sample_true_label = int(row["defects"])
                    st.toast("Test setinden rastgele gerçek bir yazılım modülü yüklendi!", icon="🎲")
                else:
                    st.warning("`ornek_test_verisi_etiketli.csv` bulunamadı.")
        with col_btn2:
            show_true = st.checkbox(
                "Gerçek Etiketi Göster (Rastgele Modül Doğrulaması)", value=False
            )

        st.markdown("#### Temel Kod Metrikleri")
        input_values: Dict[str, float] = {}

        cols_primary = st.columns(3)
        for idx, col in enumerate(PRIMARY_FEATURES):
            if col not in feature_names:
                continue
            label = FEATURE_LABELS_TR.get(col, col)
            val = float(st.session_state.single_inputs.get(col, 0.0))
            with cols_primary[idx % 3]:
                input_values[col] = st.number_input(
                    label=label,
                    min_value=0.0,
                    value=max(0.0, val),
                    step=1.0 if col in {"loc", "v(g)", "ev(g)", "iv(g)", "lOCode", "lOComment", "branchCount"} else 0.5,
                    format="%.2f",
                    key=f"inp_{col}",
                )

        remaining_features = [c for c in feature_names if c not in PRIMARY_FEATURES]
        with st.expander("Diğer Halstead ve Operatör/Operand Metrikleri (Opsiyonel)"):
            cols_rem = st.columns(3)
            for idx, col in enumerate(remaining_features):
                label = FEATURE_LABELS_TR.get(col, col)
                val = float(st.session_state.single_inputs.get(col, 0.0))
                with cols_rem[idx % 3]:
                    input_values[col] = st.number_input(
                        label=label,
                        min_value=0.0,
                        value=max(0.0, val),
                        step=0.5,
                        format="%.2f",
                        key=f"inp_{col}",
                    )

        if st.button("🔍 Hata Riskini Tahmin Et", type="primary", width="stretch"):
            df_single = pd.DataFrame([input_values])[feature_names]
            probs, preds = predict_batch(df_single, model, scaler, imputer, feature_names)
            prob = float(probs[0])
            pred = int(preds[0])

            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Hata Riski Olasılığı", f"%{prob * 100:.2f}")
            r2.metric("Risk Kategorisi", risk_level_badge(prob))
            r3.metric("Model Kararı", "Hatalı / Riskli (1)" if pred == 1 else "Temiz (0)")

            st.progress(min(max(prob, 0.0), 1.0), text=f"Risk Skoru: %{prob * 100:.1f}")

            rec_text = get_recommendation(prob, input_values)
            if prob >= 0.65:
                st.error(f"**Öneri:** {rec_text}")
            elif prob >= 0.35:
                st.warning(f"**Öneri:** {rec_text}")
            else:
                st.success(f"**Öneri:** {rec_text}")

            if show_true and st.session_state.sample_true_label is not None:
                lbl_str = (
                    "Hatalı (1)" if st.session_state.sample_true_label == 1 else "Temiz (0)"
                )
                st.info(f"📌 **Seçilen Rastgele Modülün Gerçek NASA KC1 Etiketi:** {lbl_str}")

    # ==========================================================================
    # MOD 3: MODEL ÖZETİ VE DENEY SONUÇLARI
    # ==========================================================================
    with tab3:
        st.subheader("Sıfırdan Kurulan PyTorch Sinir Ağı Mimarisi")
        st.code(get_architecture_summary(model), language="text")

        if exp_results:
            st.subheader("Deney 1: 5-Katlı Çapraz Doğrulama Karşılaştırması")
            rows = []
            bl = exp_results["cv_baseline"]
            rows.append(
                {
                    "Model": bl["name"],
                    "Parametre Sayısı": bl["param_count"],
                    "CV F1 (Ort ± SS)": f"{bl['cv_metrics']['f1']['mean']:.4f} ± {bl['cv_metrics']['f1']['std']:.4f}",
                    "CV MCC (Ort ± SS)": f"{bl['cv_metrics']['mcc']['mean']:.4f} ± {bl['cv_metrics']['mcc']['std']:.4f}",
                    "CV ROC-AUC": f"{bl['cv_metrics']['roc_auc']['mean']:.4f}",
                }
            )
            for r in exp_results["cv_ysa_results"]:
                rows.append(
                    {
                        "Model": r["name"],
                        "Parametre Sayısı": r["param_count"],
                        "CV F1 (Ort ± SS)": f"{r['cv_metrics']['f1']['mean']:.4f} ± {r['cv_metrics']['f1']['std']:.4f}",
                        "CV MCC (Ort ± SS)": f"{r['cv_metrics']['mcc']['mean']:.4f} ± {r['cv_metrics']['mcc']['std']:.4f}",
                        "CV ROC-AUC": f"{r['cv_metrics']['roc_auc']['mean']:.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            st.subheader("Deney 2: Final %20 Test Seti Metrikleri")
            ysa_t = exp_results["final_test_ysa"]
            lr_t = exp_results["final_test_baseline"]
            df_test_cmp = pd.DataFrame(
                [
                    {
                        "Model": f"En İyi YSA ({exp_results['best_architecture']['name']})",
                        "Accuracy": round(ysa_t["accuracy"], 4),
                        "Precision": round(ysa_t["precision"], 4),
                        "Recall": round(ysa_t["recall"], 4),
                        "F1-Score": round(ysa_t["f1"], 4),
                        "MCC": round(ysa_t["mcc"], 4),
                        "ROC-AUC": round(ysa_t["roc_auc"], 4),
                    },
                    {
                        "Model": "Lojistik Regresyon (Baseline)",
                        "Accuracy": round(lr_t["accuracy"], 4),
                        "Precision": round(lr_t["precision"], 4),
                        "Recall": round(lr_t["recall"], 4),
                        "F1-Score": round(lr_t["f1"], 4),
                        "MCC": round(lr_t["mcc"], 4),
                        "ROC-AUC": round(lr_t["roc_auc"], 4),
                    },
                ]
            )
            st.dataframe(df_test_cmp, width="stretch", hide_index=True)

            # Üretilen akademik grafiklerin önizlemesi
            plot_files = [
                ("fig1_mimari_karsilastirma.png", "Mimari Karşılaştırma (5-Fold CV)"),
                ("fig2_karisiklik_matrisi.png", "Final Test Karışıklık Matrisi"),
                ("fig3_egitim_kayip_egrisi.png", "Eğitim vs Doğrulama Kayıp Eğrisi"),
                ("fig4_roc_egrisi.png", "ROC-AUC Eğrisi"),
            ]
            existing_plots = [(PLOTS_DIR / fname, title) for fname, title in plot_files if (PLOTS_DIR / fname).exists()]
            if existing_plots:
                st.subheader("Akademik Deney Grafikleri")
                p_cols = st.columns(2)
                for idx, (ppath, ptitle) in enumerate(existing_plots):
                    with p_cols[idx % 2]:
                        st.image(str(ppath), caption=ptitle, width="stretch")


if __name__ == "__main__":
    main()
