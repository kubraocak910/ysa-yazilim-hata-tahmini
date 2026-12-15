# A1/A2 AKADEMİK POSTER İÇERİK METNİ
*(Bu dosya, `train_and_eval.py` deney çıktılarından elde edilen %100 GERÇEK sayısal sonuçlarla hazırlanmıştır.)*

---

## Vurucu Ana Başlık
**Sıfırdan Tasarlanan Kompakt Yapay Sinir Ağı ile Dengesiz Yazılım Kod Metriklerinden Erken Hata Tahmini: NASA KC1 Üzerinde Kapasite ve Referans Model Analizi**

**Alt Başlık:** *Yalnızca 401 parametreli tek gizli katmanlı PyTorch MLP mimarisi, 5-katlı çapraz doğrulamada hem daha derin sinir ağlarını hem de Lojistik Regresyon referans modelini geride bırakarak 0.8059 ROC-AUC ve 0.3438 MCC skoruna ulaşmıştır.*

---

## 1. Giriş
Modern yazılım proje yönetiminde hataların (defect) geliştirme yaşam döngüsünün erken aşamalarında tespit edilmesi, bakım maliyetlerini ve teslimat gecikmelerini azaltmanın en kritik yoludur. Üretim ortamına geçtikten sonra fark edilen bir yazılım hatasının düzeltme maliyeti, kodlama veya birim test aşamasında tespit edilen bir hataya kıyasla katlanarak artmaktadır. Statik kod metriklerinden (kod satırı sayısı, McCabe döngüsel karmaşıklığı, Halstead hacim/zorluk ölçütleri vb.) yararlanan **Yazılım Hata Tahmini (Software Defect Prediction - SDP)** sistemleri, test ve kod inceleme (Code Review) kaynaklarının en riskli modüllere önceliklendirilmesini sağlar.

Ancak gerçek dünya yazılım depolarında hatalı modüller azınlıktadır. Bu çalışmada kullanılan **NASA KC1** veri setinde modüllerin yalnızca **%15.46'sı (326/2109)** hatalıdır. Bu ciddi sınıf dengesizliği (class imbalance), geleneksel doğruluk (Accuracy) metriğini yanıltıcı hale getirir: tüm modüllere "temiz" diyen işlevsiz bir model bile %84.54 doğruluk elde edebilir. Bu nedenle dengesiz veri problemini doğrudan kayıp fonksiyonu düzeyinde yöneten ve F1-Skoru ile Matthews Korelasyon Katsayısı (MCC) gibi dengeli metriklerle değerlendirilen sinir ağı yaklaşımlarına ihtiyaç vardır.

---

## 2. Amaç
Bu çalışmanın temel amaçları şunlardır:
1. Hazır sınıflandırıcılar veya önceden eğitilmiş modeller kullanmadan, **PyTorch (`torch.nn.Module`)** ile katman katman sıfırdan esnek bir Çok Katmanlı Algılayıcı (`DefectMLP`) mimarisi geliştirmek.
2. Sınıf dengesizliğini `BCEWithLogitsLoss(pos_weight=...)` ile yönetmek ve veri sızıntısını (data leakage) tamamen önleyen katı bir ön işleme boru hattı kurmak.
3. **5-Katlı Tabakalı Çapraz Doğrulama (5-Fold Stratified CV)** ile 6 farklı YSA mimarisinin kapasite/genelleme dengesini incelemek ve klasik bir doğrusal referans modeli olan **Lojistik Regresyon (`class_weight='balanced'`)** ile aynı bölmelerde adil biçimde karşılaştırmak.
4. En iyi modeli %80 Eğitim / %20 Test ayrımında doğrulayarak canlı sunumda yeni modülleri analiz edebilen etkileşimli bir web arayüzü (Streamlit) geliştirmek.

---

## 3. Yöntem

### 3.1 Veri Seti Özeti (NASA KC1)
- **Kaynak:** OpenML (`kc1`, v1) — NASA'nın C++ ile geliştirilen uzay aracı yer sistemine ait statik kod metrikleri.
- **Boyut:** **2.109** yazılım modülü, **21** sayısal statik kod metriği (McCabe karmaşıklık metrikleri, Halstead yazılım bilimi metrikleri, satır ve dallanma sayıları).
- **Sınıf Dağılımı:** **1.783** Temiz modül (%84.54, sınıf `0`) ve **326** Hatalı/Riskli modül (%15.46, sınıf `1`). Eksik değer sayısı: `0`.

### 3.2 Veri Sızıntısız Ön İşleme ve Sınıf Ağırlıklandırma
- Her çapraz doğrulama katmanında ve final test ayrımında `SimpleImputer(strategy="median")` ve `StandardScaler()` **yalnızca eğitim alt kümesine `fit`**, doğrulama ve test kümelerine ise yalnızca `transform` olarak uygulanmıştır.
- Sınıf dengesizliği için kayıp fonksiyonunda `pos_weight = N_neg / N_pos` ağırlığı yalnızca ilgili eğitim setinden hesaplanmıştır (Final eğitim setinde `pos_weight = 5.455`).

### 3.3 Sıfırdan Kurulan YSA Mimarisi (`DefectMLP`)
En iyi çapraz doğrulama performansını veren **YSA [16]** mimarisinin katman şeması:

```text
Giriş Katmanı (21 Statik Kod Metriği)
        │
        ▼
Tam Bağlantılı Katman: Linear(21 → 16)  [Kaiming/He Başlatma]
        │
        ▼
Yığın Normalizasyonu: BatchNorm1d(16)
        │
        ▼
Aktivasyon Fonksiyonu: ReLU()
        │
        ▼
Çıkış Katmanı: Linear(16 → 1)           [Xavier Başlatma → Ham Logit]
        │
        ▼
Sigmoid Aktivasyonu (Çıkarım Aşamasında Risk Olasılığı: [0, 1])

Toplam Eğitilebilir Parametre Sayısı: 401
```

### 3.4 Kayıp Fonksiyonu, Optimizasyon ve Deney Tasarımı
- **Kayıp Fonksiyonu:** `BCEWithLogitsLoss(pos_weight=5.455)`
- **Optimizatör ve Zamanlayıcı:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `ReduceLROnPlateau(factor=0.5, patience=8)`, gradyan kırpma (`max_norm = 5.0`).
- **Eğitim Kontrolü:** Batch boyutu `64`, maksimum `120` epoch, `20` epoch sabırlı Erken Durdurma (Early Stopping). Final eğitimde en iyi doğrulama kaybı **21. epoch**'ta elde edilmiş, eğitim **41. epoch**'ta durdurulmuştur.
- **Deney 1 (Mimari/Kapasite Analizi):** 5-Katlı Tabakalı CV ile 6 YSA mimarisi (`[4]`, `[8]`, `[16]`, `[32]`, `[32-16 + Dropout 0.25]`, `[64-32 + Dropout 0.30]`) ve Lojistik Regresyon baseline karşılaştırılmıştır (Erken durdurma için eğitim katmanı içinden %15 iç doğrulama ayrılmıştır).
- **Deney 2 (Final Test):** %80 Eğitim (`1.433` eğitim + `254` doğrulama) / %20 Test (`422` modül: `357` temiz, `65` hatalı) ayrımıyla nihai performans ölçülmüştür.

---

## 4. Bulgular

### 4.1 Deney 1 (5-Katlı Çapraz Doğrulama) ve Deney 2 (Final Test) Karşılaştırma Tablosu

| Model | Parametre Sayısı | CV F1 (±SD) | CV MCC (±SD) | Test F1 | Test MCC | ROC-AUC (CV / Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lojistik Regresyon (Baseline) | 22 | 0.4397 (±0.0230) | 0.3275 (±0.0335) | **0.4410** | **0.3267** | 0.8024 / **0.7922** |
| YSA [4] | 101 | 0.4361 (±0.0208) | 0.3267 (±0.0305) | — | — | 0.7954 / — |
| YSA [8] | 201 | 0.4280 (±0.0252) | 0.3175 (±0.0433) | — | — | 0.8000 / — |
| **YSA [16] (En İyi YSA)** | **401** | **0.4483 (±0.0168)** | **0.3438 (±0.0235)** | 0.4195 | 0.2989 | **0.8059** / 0.7868 |
| YSA [32] | 801 | 0.4463 (±0.0245) | 0.3410 (±0.0377) | — | — | 0.8023 / — |
| YSA [32-16 + Dropout] | 1.345 | 0.4316 (±0.0180) | 0.3298 (±0.0300) | — | — | 0.8020 / — |
| YSA [64-32 + Dropout] | 3.713 | 0.4320 (±0.0234) | 0.3292 (±0.0353) | — | — | 0.8002 / — |

**En İyi YSA (`YSA [16]`) Final Test Seti Detaylı Metrikleri (`n = 422`):**
- **Accuracy:** `0.7180` | **Precision:** `0.3071` | **Recall (Duyarlılık):** `0.6615` | **F1-Skoru:** `0.4195` | **MCC:** `0.2989` | **ROC-AUC:** `0.7868`
- **Karışıklık Matrisi:** `TN = 260`, `FP = 97`, `FN = 22`, `TP = 43`

### 4.2 Poster Grafik Yerleşim Rehberi (`poster_grafikler/` — 300 DPI)
- **`fig1_mimari_karsilastirma.png` → Bulgular (Üst Sol / Ana Görsel):** 6 farklı YSA mimarisinin 5-katlı CV F1 ve MCC ortalamalarını hata çubuklarıyla (±SD) gösterir; Lojistik Regresyon baseline değerleri kesikli referans çizgileriyle çizilmiştir. `YSA [16]`'nın hem en yüksek ortalama hem de en düşük standart sapmayla öne çıktığını vurgular.
- **`fig2_karisiklik_matrisi.png` → Bulgular (Orta Sol):** Final test setindeki 422 modül için sınıf bazlı ve genel yüzdelerle Karışıklık Matrisini sunar (`65` hatalı modülün `43`'ü — %66.2'si — başarıyla yakalanmıştır).
- **`fig3_egitim_kayip_egrisi.png` → Yöntem veya Bulgular (Sağ Üst):** Eğitim ve doğrulama kayıplarının epoch boyunca değişimini ve Early Stopping ile seçilen en iyi noktayı (`Epoch 21`) göstererek aşırı öğrenmenin (overfitting) kontrol altına alındığını kanıtlar.
- **`fig4_roc_egrisi.png` → Bulgular (Sağ Alt):** `YSA [16]` (`AUC = 0.7868`) ve Lojistik Regresyon (`AUC = 0.7922`) modellerinin final test setindeki ayırt etme gücünü rastgele sınıflandırıcıya (`AUC = 0.5000`) karşı görselleştirir.

---

## 5. Tartışma

### 5.1 Neden Sadece Accuracy Değil, F1 ve MCC?
NASA KC1 veri setinde temiz modüller %84.54 oranındadır. Bu nedenle sadece doğruluk (Accuracy) metriğine odaklanmak, azınlık sınıfı olan hatalı modülleri gözden kaçıran modelleri ödüllendirir. **MCC**, karışıklık matrisinin dört hücresini (`TP, TN, FP, FN`) dengeli biçimde dikkate alan en güvenilir ikili sınıflandırma ölçütüdür. Sınıf ağırlıklandırma (`pos_weight = 5.455`) sayesinde `YSA [16]` doğrulukta %71.80'de kalsa da **Recall = %66.15** (CV'de **%74.54**) düzeyine ulaşarak hatalı modüllerin büyük çoğunluğunu yakalayabilmiştir.

### 5.2 YSA vs. Lojistik Regresyon ve Kapasite Analizi
- **5-Katlı Çapraz Doğrulamada YSA Üstünlüğü:** `YSA [16]` (401 parametre), Lojistik Regresyon baseline'ına kıyasla daha yüksek ortalama CV F1 (`0.4483` vs `0.4397`), daha yüksek CV MCC (`0.3438` vs `0.3275`), daha yüksek CV ROC-AUC (`0.8059` vs `0.8024`) ve daha düşük katmanlar arası varyans (`±0.0168` F1 SD) sergilemiştir.
- **Derinleşmenin Etkisi:** 2 katmanlı büyük ağlarda (`YSA [32-16]` — 1.345 parametre; `YSA [64-32]` — 3.713 parametre) Dropout kullanılmasına rağmen 2.109 örneklik tablosal veride kapasite fazlası nedeniyle Precision düşmüş ve genel F1/MCC skoru tek katmanlı `YSA [16]`'nın gerisinde kalmıştır.
- **Final Test Ayrımı Yorumu:** Tek bir %20 test bölmesinde (`n=422`, yalnızca `65` hatalı modül) Lojistik Regresyon (`F1=0.4410`, `MCC=0.3267`), `YSA [16]`'nın (`F1=0.4195`, `MCC=0.2989`) az farkla önünde yer almıştır. Bu durum, statik kod metriklerinin (özellikle `loc`, `v(g)` ve Halstead hacmi) hata olasılığıyla güçlü doğrusal/monotonik ilişki taşıdığını ve küçük dengesiz veri setlerinde tek bir test ayrımının örnekleme varyansına duyarlı olduğunu göstermektedir.

### 5.3 Hata Analizi ve Kısıtlar
Final test setindeki karışıklık matrisinde (`TN=260, FP=97, FN=22, TP=43`) **97 Yanlış Pozitif (FP)** ve **22 Yanlış Negatif (FN)** görülmektedir. Yazılım proje yönetimi açısından bakıldığında, **FP** (temiz bir modülün ekstra kod incelemesine girmesi) görece düşük maliyetli bir güvenlik önlemidir; oysa **FN** (hatalı bir modülün üretime kaçması) çok daha maliyetlidir. Modelin Recall'ı yüksek tutarak FN'yi 22'de sınırlandırması pratik mühendislik hedefleriyle uyumludur.
**Kısıtlar:** Çalışma yalnızca statik kod metriklerini kullanmaktadır; kod değişiklik geçmişi (git commit sıklığı, geliştirici deneyimi) gibi süreç metrikleri dahil edilmemiştir. Karar eşiği varsayılan `0.50` olarak bırakılmıştır; projeye özel maliyet matrisine göre eşik optimizasyonu (threshold tuning) yapılarak Precision/Recall dengesi daha da iyileştirilebilir.

---

## 6. Sonuç
- **Sıfırdan PyTorch YSA:** `torch.nn.Module` ile sıfırdan geliştirilen ve sınıf ağırlıklı `BCEWithLogitsLoss` ile eğitilen kompakt **YSA [16]** (401 parametre), 5-katlı çapraz doğrulamada tüm adaylar arasında en yüksek **F1 (0.4483 ± 0.0168)**, **MCC (0.3438 ± 0.0235)** ve **ROC-AUC (0.8059)** skorlarını elde etmiştir.
- **Kompakt Mimari Avantajı:** Küçük ve dengesiz tablosal yazılım metriklerinde (2.109 modül), aşırı parametreli derin ağlar yerine dengeli kapasiteye sahip kompakt bir YSA + BatchNorm + Early Stopping kombinasyonu daha kararlı genelleme sağlamıştır.
- **Dengesiz Veri Yönetimi:** Sınıf ağırlıklandırma sayesinde hatalı modüllerin 5-katlı CV'de **%74.54**'ü, final test setinde ise **%66.15**'i (`43/65`) erken aşamada tespit edilebilmiştir.
- **Canlı Kullanıma Hazır Sistem:** Eğitilen model ve veri sızıntısız ön işleme hattı, hem toplu CSV analizi hem de tekli modül risk tahmini yapabilen Türkçe bir **Streamlit** karar destek arayüzüne dönüştürülmüştür.

---

## 7. Kaynaklar
1. **NASA KC1 Veri Seti (PROMISE Repository):** Sayyad Shirabad, J. & Menzies, T. J. (2005). *The PROMISE Repository of Software Engineering Databases*. School of Information Technology and Engineering, University of Ottawa, Canada. OpenML `kc1` (v1).
2. **Yazılım Hata Tahmini ve Statik Metrikler:** Menzies, T., Greenwald, J., & Frank, A. (2007). *Data Mining Static Code Attributes to Learn Defect Predictors*. IEEE Transactions on Software Engineering, 33(1), 2–13.
3. **PyTorch Çerçevesi:** Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. Advances in Neural Information Processing Systems (NeurIPS 2019), 32.
4. **Geri Yayılım (Backpropagation) ve YSA Temelleri:** Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*. Nature, 323(6088), 533–536.
5. **Dengesiz Sınıflandırmada MCC:** Chicco, D., & Jurman, G. (2020). *The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation*. BMC Genomics, 21(1), 6.
6. **Kod Karmaşıklığı Metrikleri:** McCabe, T. J. (1976). *A Complexity Measure*. IEEE Transactions on Software Engineering, SE-2(4), 308–320; Halstead, M. H. (1977). *Elements of Software Science*. Elsevier.
