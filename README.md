# 🛡️ Yazılım Modülü Hata Riski Tahmin Sistemi (NASA KC1)

Bolu Abant İzzet Baysal Üniversitesi — Bilgisayar Mühendisliği Bölümü **Yapay Sinir Ağları** dersi proje çalışması.

- **Öğrenciler:** Hatice Kübra OCAK, İmge Su ÇAKMAK
- **Ders Sorumlusu:** Ümit Şentürk
- **Canlı Web Uygulaması (Firebase Hosting):** https://yapay-sinir-aglari-projesi.web.app

---

## 🎯 Proje Özeti
Bu projede, hazır `MLPClassifier` veya önceden eğitilmiş modeller kullanmadan **PyTorch (`torch.nn.Module`)** ile sıfırdan geliştirilmiş esnek bir Çok Katmanlı Algılayıcı (`DefectMLP`) kullanılarak **NASA KC1** yazılım veri setindeki 2.109 C++ modülünün hata riski tahmin edilmiştir.

- **Sınıf Dengesizliği Yönetimi:** %84,54 Temiz / %15,46 Hatalı dağılımı için `BCEWithLogitsLoss(pos_weight=5.455)`.
- **Veri Sızıntısı Önleme:** `SimpleImputer(median)` ve `StandardScaler` yalnızca eğitim alt kümesine `fit` edilir.
- **Deney 1 (5-Katlı Tabakalı Çapraz Doğrulama):** 6 YSA mimarisi (`[4]`, `[8]`, `[16]`, `[32]`, `[32-16+DO]`, `[64-32+DO]`) ve Lojistik Regresyon (`class_weight='balanced'`) aynı bölmelerde kıyaslanmıştır.
- **Kazanan Mimari:** Tek gizli katmanlı **`YSA [16]`** (401 parametre) — **CV F1: `0.4483 ± 0.0168`**, **CV MCC: `0.3438 ± 0.0235`**, **CV ROC-AUC: `0.8059`**.
- **Deney 2 (Final %20 Test, `n=422`):** **Recall: `%66.15` (43/65 hatalı modül)**, **F1: `0.4195`**, **MCC: `0.2989`**, **ROC-AUC: `0.7868`**.

---

## 📁 Proje Yapısı
```text
├── model.py                 # Sıfırdan PyTorch DefectMLP mimarisi
├── train_and_eval.py        # Deney 1 (5-Fold CV), Deney 2 (Final Test) ve 300 DPI grafik üretimi
├── app.py                   # Canlı sunum Streamlit web arayüzü
├── export_web_model.py      # PyTorch ağırlıklarını Firebase statik web uygulamasına aktarma
├── requirements.txt         # Python bağımlılıkları
├── saved_models/            # best_model.pth, scaler.pkl, imputer.pkl, experiment_results.json
├── poster/                  # A2 poster.html, PDF çıktısı, poster_icerik.md ve 300 DPI grafikler
├── web_demo/                # Firebase Hosting üzerinde çalışan sıfır-backend canlı web uygulaması
├── ornek_veriler/           # Canlı test için 10 gerçek modüllük örnek CSV dosyaları
└── paylasim/                # Takım rehberi ve sunum metni
```

---

## 🚀 Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt

# 1. Eğitimi ve deneyleri baştan çalıştırmak için (opsiyonel, eğitilmiş model saved_models/ içinde hazırdır):
python train_and_eval.py

# 2. Yerel Streamlit arayüzünü başlatmak için:
streamlit run app.py
```
