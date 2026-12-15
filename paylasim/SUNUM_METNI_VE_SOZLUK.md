# 🎤 Poster Sunum Metni, Terimler Sözlüğü ve Hoca Soru-Cevap Rehberi

Bu rehber, posterdeki **her bölümü akıcı şekilde sunabilmen**, posterdeki **her teknik terimi hiç bilmeyen birine bile anlatabilecek kadar net anlaman** ve hocanın sorabileceği **tüm sorulara kendinden emin cevap verebilmen** için hazırlandı.

---

## BÖLÜM 1: POSTERİN BÖLÜM BÖLÜM KONUŞMA METNİ (Yaklaşık 3,5 Dakika)
*(İmge Su ile iki kişi sunacaksanız: 1–3. bölümleri biri, 4–6. bölümleri ve canlı demoyu diğeri anlatabilir.)*

### 🔹 Açılış ve Başlık (15 sn)
> "Merhaba hocam, hoş geldiniz. Ben Hatice Kübra Ocak, takım arkadaşım İmge Su Çakmak ile birlikte **NASA KC1 veri seti üzerinde, sıfırdan PyTorch ile geliştirdiğimiz Yapay Sinir Ağı tabanlı Yazılım Hata Tahmini** projemizi sunacağız. Başlığımızda özetlediğimiz gibi temel bulgumuz şu: *Dengesiz kod metriklerinde büyük ve derin ağlar yerine, 401 parametreli kompakt bir YSA en iyi genelleme performansını veriyor.*"

### 🔹 1. Giriş & 2. Amaç (35 sn)
> "Yazılım projelerinde bir hatayı kod yazarken veya test aşamasında yakalamak, ürün çıktıktan sonra düzeltmekten çok daha ucuzdur. Bizim sistemimiz, bir yazılım dosyasının kod satırı sayısı ve karmaşıklığı gibi statik metriklerine bakarak o dosyanın hatalı olma riskini önceden tahmin ediyor.
>
> Kullandığımız gerçek **NASA KC1** veri setinde 2.109 yazılım modülü var ama bunların sadece **%15,46'sı (326 tanesi) hatalı**, geri kalan **%84,54'ü temiz**. Yani veri ciddi şekilde **dengesiz**. Bu yüzden amacımız, hazır sınıflandırıcı kullanmadan PyTorch ile sıfırdan bir sinir ağı yazmak, farklı nöron/katman kapasitelerini karşılaştırmak ve sonucumuzu doğrusal bir referans model olan **Lojistik Regresyon** ile adil şekilde kıyaslamaktı."

### 🔹 3. Yöntem — Şekil 1'i Göstererek (45 sn)
> "Şekil 1'de gördüğünüz gibi giriş katmanımızda 21 statik kod metriği var. Gizli katmanlarda farklı genişlik ve derinlikleri denedik; en iyi sonucu **16 nöronlu tek gizli katman + BatchNorm + ReLU** yapısı verdi, toplam sadece **401 parametre**.
>
> Metodolojide özellikle iki şeye çok dikkat ettik:
> 1. **Veri sızıntısını (data leakage) sıfıra indirdik:** Eksik veri doldurma (`SimpleImputer`) ve standartlaştırma (`StandardScaler`) işlemlerini **sadece eğitim verisine** uygulayıp doğrulama ve test setlerine aktardık.
> 2. **Dengesiz veriyi kayıp fonksiyonunda yönettik:** `BCEWithLogitsLoss` içinde `pos_weight = 5,455` kullandık. Yani model hatalı bir modülü kaçırırsa yaklaşık 5,5 kat daha fazla ceza ödüyor.
>
> Deney 1'de 6 farklı YSA mimarisini ve Lojistik Regresyonu aynı **5-Katlı Tabakalı Çapraz Doğrulama** bölmelerinde yarıştırdık. Deney 2'de kazanan modeli %80 eğitim / %20 hiç görmediği test verisinde sınadık."

### 🔹 4. Bulgular — Şekil 2, 3, 4 ve Tablo 1'i Göstererek (60 sn)
> "Bulgularımıza baktığımızda:
> - **Şekil 2 ve Tablo 1:** 5-katlı çapraz doğrulamada en yüksek **F1-Skoru (0,4483)**, en yüksek **MCC (0,3438)** ve en yüksek **ROC-AUC (0,8059)** skoruna en düşük standart sapmayla **YSA [16]** ulaştı. Hem 2 katmanlı büyük ağları (1.345 ve 3.713 parametreli) hem de Lojistik Regresyonu (kesikli çizgiler) geride bıraktı.
> - **Şekil 3 (Soldaki Karışıklık Matrisi):** Finalde hiç görmediği 422 test modülünün 65'i hatalıydı; modelimiz bunların **43'ünü (%66,2 Recall)** başarıyla yakaladı, 22'sini kaçırdı.
> - **Şekil 3 (Sağdaki Kayıp Eğrisi):** Eğitim ve doğrulama kaybı paralel şekilde düştü, **21. epoch'ta** en iyi doğrulama noktasına ulaşıldı ve Early Stopping ile aşırı öğrenme (overfitting) engellendi.
> - **Şekil 4 (ROC Eğrisi):** Modelimizin ayırt etme gücü test setinde **0,7868 ROC-AUC** ile rastgele sınıflandırıcının (0,50) çok üzerinde."

### 🔹 5. Tartışma & 6. Sonuç (35 sn)
> "Tartışmada özellikle şunu vurguluyoruz: Veri %84,5 temiz olduğu için sadece Accuracy'ye baksaydık her şeye 'temiz' diyen boş bir model bile %84,5 alırdı ama hiç hata yakalayamazdı. Biz F1 ve MCC ile dengeli ölçüm yaptık. Ayrıca testte 97 yanlış pozitif (FP), 22 yanlış negatif (FN) oluştu; yazılım yönetiminde temiz bir kodu fazladan gözden geçirmek (FP), hatalı bir kodu üretime kaçırmaktan (FN) çok daha ucuzdur.
>
> Sonuç olarak, 2.109 modüllü tablosal kod verisinde **401 parametreli kompakt YSA [16]** hem daha derin ağlardan hem de doğrusal modelden daha kararlı genelleme sağladı."

### 🔹 8. Canlı Demo Kapanışı (15 sn)
> "Ayrıca modelimizi sadece kağıtta bırakmadık; sağ alttaki QR kodu okutarak telefonunuzdan veya buradaki ekrandan **yapay-sinir-aglari-projesi.web.app** adresine girip hem toplu CSV yükleyerek hem tekli modül metrikleriyle oynayarak PyTorch modelimizi canlı test edebilirsiniz. Dinlediğiniz için teşekkür ederiz, sorularınızı alabiliriz."

---

## BÖLÜM 2: POSTERDEKİ HER TERİMİN BASİT SÖZLÜĞÜ ("Sıfırdan Anlatım")

### 📌 Veri ve Kod Metrikleri
- **NASA KC1 Veri Seti:** NASA'nın gerçek uzay aracı yer sistemi için C++ ile yazdığı 2.109 kod parçasının (modülünün) istatistikleri ve hangisinde hata çıktığının kaydı.
- **Statik Kod Metriği:** Kodu çalıştırmadan, sadece kodun metnine bakarak ölçülen sayılar (kaç satır, kaç `if/for` var gibi).
- **`loc` (Lines of Code):** Bir modüldeki toplam kod satırı sayısı. Kod uzadıkça hata ihtimali genelde artar.
- **McCabe Döngüsel Karmaşıklık `v(g)`:** Kodun içinde kaç farklı karar yolu (`if`, `else`, `for`, `while`, `switch`) olduğunu ölçer. `v(g)` ne kadar büyükse kod o kadar dallı budaklı ve hata yapmaya müsaittir.
- **Halstead Metrikleri (`n`, `v`, `d`, `b` vb.):** Kodda kullanılan benzersiz operatör (`+`, `=`, `if`) ve değişken (operand) sayılarına göre kodun "hacmini", "anlaşılma zorluğunu" ve "tahmini hata sayısını" hesaplayan klasik yazılım mühendisliği formülleridir.
- **Dengesiz Veri (Imbalanced Data):** Sınıflardan birinin çok fazla (%84,54 Temiz), diğerinin çok az (%15,46 Hatalı) olması. Model az olan sınıfı görmezden gelmeye meyilli olur.

### 📌 Ön İşleme ve Veri Sızıntısı
- **Veri Sızıntısı (Data Leakage):** Test setindeki bilgilerin (örneğin ortalama, standart sapma) yanlışlıkla eğitim aşamasına karışması. Sınav sorularını önceden görmek gibidir — sonuçlar yapay olarak yüksek çıkar. Biz bunu kesinlikle önledik.
- **`SimpleImputer(median)`:** Veride boş (eksik) hücre varsa o sütunun ortanca (medyan) değeriyle doldurur. Sadece eğitim setinden öğrenilir.
- **`StandardScaler`:** Her özelliği ortalaması `0`, standart sapması `1` olacak şekilde ölçekler (`(x - ortalama) / std`). Çünkü `loc` 100 iken başka bir metrik `0,05` olabilir; ölçekleme yapılmazsa sinir ağı büyük sayılara gereksiz fazla önem verir.

### 📌 Yapay Sinir Ağı (PyTorch) Terimleri
- **`torch.nn.Module` (Sıfırdan Yazım):** Hazır `MLPClassifier()` gibi tek satırlık kara kutu kullanmak yerine, sinir ağının her katmanını ve ileri yayılım (`forward`) fonksiyonunu PyTorch ile elimizle kodladık.
- **Parametre Sayısı (`401` nereden geliyor?):**
  - 1. Katman `Linear(21 → 16)`: `21 × 16 = 336` ağırlık + `16` bias = **352**
  - `BatchNorm1d(16)`: `16` ölçek + `16` kaydırma = **32**
  - Çıkış Katmanı `Linear(16 → 1)`: `16 × 1 = 16` ağırlık + `1` bias = **17**
  - **Toplam:** `352 + 32 + 17 = 401` parametre! *(Hoca bunu sorarsa hesabını tak diye söyleyebilirsin, bayılır!)*
- **`BatchNorm1d`:** Gizli katmandan çıkan değerleri her mini-yığında normalize ederek eğitimi hızlandırır ve kararlı hale getirir.
- **`ReLU` Aktivasyonu:** Negatif sayıları `0` yapan, pozitifleri aynen geçiren fonksiyon (`max(0, x)`). Sinir ağına doğrusal olmayan ilişkileri öğrenme gücü verir.
- **`Dropout`:** Eğitim sırasında rastgele bazı nöronları geçici olarak kapatır (örneğin %25'ini) ki ağ veriyi ezberlemesin. Biz 2 katmanlı büyük ağlarda kullandık.
- **Kaiming (He) / Xavier Başlatma:** Ağın başlangıç ağırlıklarını rastgele ama matematiksel olarak doğru ölçekte başlatma yöntemi (ReLU katmanları için Kaiming, çıkış katmanı için Xavier).
- **Logit ve Sigmoid:** Çıkış katmanının ürettiği ham sayıya **logit** denir (`-∞` ile `+∞` arası). Bunu `0` ile `1` arasında bir olasılığa (örneğin `%78 risk`) çeviren fonksiyona **Sigmoid** denir.
- **`BCEWithLogitsLoss(pos_weight=5.455)`:** İkili sınıflandırmada kullanılan Kayıp (Hata) Fonksiyonu. `pos_weight = Temiz Sayısı / Hatalı Sayısı ≈ 5,455` sayesinde model hatalı bir modülü kaçırırsa ~5,5 kat ağır ceza alır.
- **`AdamW` & `Weight Decay`:** Ağırlıkları güncelleyen modern optimizasyon algoritması. `lr = 1e-3` adım büyüklüğüdür; `weight_decay = 1e-4` ağırlıkların aşırı büyümesini engelleyip ezberlemeyi azaltır.
- **`ReduceLROnPlateau`:** Doğrulama hatası 8 epoch boyunca düşmezse öğrenme oranını yarıya (`0,5` katına) indirip daha hassas adım atmasını sağlar.
- **Epoch & Batch Size (`64`):** Tüm eğitim verisinin modelden 1 kez geçmesine **1 Epoch**, verinin her adımda 64'erli paketler halinde işlenmesine **Batch Size** denir.
- **Early Stopping (Erken Durdurma):** Doğrulama kaybı 20 epoch boyunca iyileşmezse eğitimi durdurup en iyi olduğu anın (**Epoch 21**) ağırlıklarını geri yükler. Aşırı öğrenmeyi (overfitting) engeller.

### 📌 Deney Tasarımı ve Değerlendirme Metrikleri
- **5-Katlı Tabakalı Çapraz Doğrulama (5-Fold Stratified CV):** Veri, her parçada hatalı oranı aynı (%15,46) olacak şekilde 5 eşit parçaya bölünür. Model 5 kez eğitilir: her seferinde 4 parça eğitim, 1 parça test olur. Sonunda 5 skorun **ortalaması ± standart sapması (±SS)** raporlanır. Şansa bağlı tek bölme yanılmasını engeller.
- **Lojistik Regresyon (Baseline / Referans Model):** Gizli katmanı olmayan en basit doğrusal sınıflandırıcı. *"Sinir ağı kurduğumuza değdi mi?"* sorusunu bilimsel olarak ölçmek için kıyaslama noktası olarak kullanılır.
- **Karışıklık Matrisi (Confusion Matrix):**
  - **TP (True Positive = 43):** Gerçekten hatalı olan ve modelin doğru yakaladığı modüller.
  - **TN (True Negative = 260):** Gerçekten temiz olan ve modelin temiz dediği modüller.
  - **FP (False Positive = 97):** Temiz olduğu halde modelin "riskli" dediği (yanlış alarm) modüller.
  - **FN (False Negative = 22):** Hatalı olduğu halde modelin "temiz" deyip kaçırdığı modüller.
- **Accuracy (Doğruluk):** `(TP + TN) / Toplam`. Dengesiz veride yanıltıcıdır!
- **Precision (Kesinlik):** Modelin "hatalı" dediklerinin yüzde kaçı gerçekten hatalı? (`TP / (TP + FP) = 43 / 140 = %30,7`).
- **Recall (Duyarlılık):** Gerçekten hatalı olanların yüzde kaçını yakalayabildik? (`TP / (TP + FN) = 43 / 65 = %66,2`). Yazılım hata tahmininde en kritik metriklerden biridir.
- **F1-Skoru:** Precision ve Recall'un harmonik ortalamasıdır; ikisi arasında denge kurar.
- **MCC (Matthews Korelasyon Katsayısı):** `-1` ile `+1` arası değer alır (`0` = rastgele tahmin, `+1` = mükemmel). Karışıklık matrisindeki **dört kutuyu birden** (`TP, TN, FP, FN`) dikkate aldığı için dengesiz veride en güvenilir tek metriktir.
- **ROC-AUC:** Modelin farklı olasılık eşiklerinde hatalı modüllere temiz modüllerden daha yüksek risk puanı verme başarısı (`0,50` = yazı tura, `1,00` = kusursuz). Bizim modelimiz **0,8059 (CV)** ve **0,7868 (Test)** ile güçlü ayırt etme başarısı göstermiştir.

---

## BÖLÜM 3: HOCANIN SORABİLECEĞİ ZOR SORULAR VE NET CEVAPLAR

1. **Soru: "Test setinde Lojistik Regresyon (F1: 0,441) sizin YSA'dan (F1: 0,419) biraz yüksek çıkmış, neden?"**
   - **Cevap:** "Çok güzel bir nokta hocam. 5-katlı çapraz doğrulamada (tüm 2.109 veriyi 5 farklı bölmede test ettiğimizde) `YSA [16]` hem F1 (0,4483 vs 0,4397), hem MCC (0,3438 vs 0,3275), hem ROC-AUC (0,8059 vs 0,8024) olarak Lojistik Regresyonu geçti ve daha düşük standart sapma verdi. Final test bölmesinde sadece 65 hatalı örnek var; tek bir bölmede 2-3 örneğin değişmesi F1'i oynatabiliyor. Bu da bize iki şey gösteriyor: birincisi tek test bölmesi yerine 5-katlı CV'ye güvenmek şart, ikincisi kod metriklerinde güçlü doğrusal bir ilişki olduğu için basit doğrusal model de çok güçlü bir referans."

2. **Soru: "Neden 2 katmanlı 64-32 nöronlu daha büyük ağ daha kötü sonuç verdi?"**
   - **Cevap:** "Elimizde 2.109 satırlık ve yalnızca 326 hatalı örnek içeren tablosal bir veri var. 3.713 parametreli büyük bir ağ bu boyuttaki veride kapasite fazlası (over-parameterization) yaşıyor; Dropout kullansak bile eğitim verisindeki gürültüyü ezberlemeye meyilli oluyor. 401 parametreli tek gizli katmanlı `YSA [16]` en iyi yanlılık-varyans (bias-variance) dengesini kurdu."

3. **Soru: "Accuracy %71,8 düşük değil mi?"**
   - **Cevap:** "Hayır hocam, veri %84,5 temiz olduğu için hiçbir şey öğrenmeyip her şeye 'temiz' diyen bir model %84,5 Accuracy alır ama Recall'ı %0 olur. Biz `pos_weight=5,455` ile azınlık sınıfı öne çıkardık; Accuracy %71,8'de kalsa da 65 hatalı modülün 43'ünü (%66,2 Recall; CV'de %74,5) yakaladık."

4. **Soru: "97 tane Yanlış Pozitif (FP) çok fazla değil mi?"**
   - **Cevap:** "Yazılım mühendisliği maliyeti açısından bakıldığında FP, temiz bir modülün ekstra bir kod incelemesinden (Code Review) geçmesi demektir — maliyeti düşüktür. FN ise hatalı bir modülün üretime kaçmasıdır — maliyeti çok yüksektir. Yine de istenirse `0,50` karar eşiği yukarı çekilerek (örneğin `0,60` yapılarak) FP azaltılabilir, ancak bu Recall'dan bir miktar ödün verir."

5. **Soru: "Web sitesi (Firebase) Python olmadan PyTorch modelini nasıl çalıştırıyor?"**
   - **Cevap:** "Eğittiğimiz `YSA [16]` modeli sadece 401 ağırlıktan oluşuyor. `export_web_model.py` scriptimizle `best_model.pth` ağırlıklarını, `SimpleImputer` medyanlarını ve `StandardScaler` ortalama/standart sapmalarını JSON'a aktardık ve ileri yayılım (`Linear → BatchNorm → ReLU → Linear → Sigmoid`) işlemini tarayıcıda birebir çalıştırdık. PyTorch ile tarayıcı çıktısı arasındaki maksimum fark `3.07e-8`, yani matematiksel olarak birebir aynı."

6. **Soru: "Bu projeyi ileride nasıl geliştirirdiniz?"**
   - **Cevap:** "Üç somut adımımız var: (1) Sadece statik kod metrikleri değil, git commit sıklığı ve geliştirici sayısı gibi süreç metriklerini eklemek, (2) SHAP ile her modülün *neden* riskli çıktığını açıklanabilir (XAI) hale getirmek, (3) Proje maliyetine göre karar eşiğini (threshold tuning) optimize etmek."
