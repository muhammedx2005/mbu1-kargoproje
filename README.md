<div align="center">

<img src="assets/banner.jpeg" alt="KargoZeka AI Banner" width="100%" />

# 📦 KargoZeka AI
### Konum & Zaman Tabanlı E-Ticaret Kargo Gecikme Tahmin, Risk Haritası ve Karar Destek Platformu

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-EB6E1F?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SciPy](https://img.shields.io/badge/SciPy-t--Test-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org/)
[![Leaflet](https://img.shields.io/badge/Leaflet.js-OpenStreetMap-199900?style=for-the-badge&logo=leaflet&logoColor=white)](https://leafletjs.com/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-Dashboard-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![Pytest](https://img.shields.io/badge/Pytest-Passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org/)

**7 ayrı gerçek ilişkisel e-ticaret tablosunu** birleştirerek siparişlerin teslimat gecikme riskini kargo depodan çıkmadan önce tahmin eden; **12 aylık zaman kaydırıcılı (Time-Slider) coğrafi risk haritası**, **Eyalet × Ay zamansal ısı haritası**, **tek tıkla alternatif yakın depo önerisi**, **resmi TreeSHAP açıklamaları**, **What-If simülasyonu** ve **canlı LLM destekli KargoBot AI asistanı** sunan uçtan uca lojistik karar destek platformu.

[İş Problemi](#is-problemi) • [Sistem Mimarisi](#sistem-mimarisi) • [Veri & EDA](#veri-eda) • [Model Sonuçları](#model-sonuclari) • [Ekran Görüntüleri](#ekran-goruntuleri) • [Web Paneli](#web-paneli) • [Kurulum](#kurulum)

</div>

---

<a id="is-problemi"></a>
## 🎯 Hedef Kullanıcı, İş Problemi ve Temel Göstergeler

- **Hedef Kullanıcı:** E-ticaret ve kargo şirketlerinin lojistik operasyon ve sevkiyat planlama ekipleri.
- **Çözülen Problem:** Geç teslim edilen kargoların müşteri memnuniyetini düşürmesini ve operasyon maliyetlerini artırmasını sevkiyat öncesinde öngörememek; mevsimsel ve bölgesel darboğazları yıllık ortalamalar içinde gözden kaçırmak.
- **Sunulan Çözüm:** Coğrafi ve zamansal (12 aylık animasyonlu) risk haritası, teslimat adresine daha yakın alternatif depo önerisi (ör. riski %74,9'dan %24,1'e düşüren yerel depo yönlendirmesi) ve şeffaf TreeSHAP karar destek ekranı.

| Veri Hacmi | Coğrafi & Zamansal Kapsam | Gerçek Gecikme Oranı | Şampiyon Model | Doğrulama Yöntemi | Açıklanabilirlik & Çözüm |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **96.470** Gerçek Sipariş *(7 İlişkisel CSV)* | **27 Eyalet** • **12 Ay** Zaman Haritası + **12 Koridor** | **%8,11** *(Ort. Mesafe: 599,9 km)* | **XGBoost** *(Gecikme Cezalı)* | **5-Fold Stratified CV** + %20 Test *(19.294)* | **TreeSHAP** + Alternatif Depo & What-If |

---

<a id="sistem-mimarisi"></a>
## 🏗️ Sistem Mimarisi

```mermaid
flowchart LR
    A[("7 İlişkisel Olist CSV<br/>(Orders, Items, Products,<br/>Payments, Customers,<br/>Sellers, Geolocation)")] --> B["Veri Temizleme &<br/>18 Özellik Mühendisliği<br/>(Haversine, Desi, Hız)"]
    B --> C["İstatistiksel, Coğrafi & Zamansal EDA<br/>(27 Eyalet × 12 Ay Risk Haritası,<br/>Koridorlar & SciPy t-Testi)"]
    B --> D["Model Eğitimi & Optimizasyon<br/>(RandomizedSearchCV +<br/>5-Fold Stratified CV)"]
    D --> E["5 Makine Öğrenmesi Modeli<br/>(Şampiyon: Optimize XGBoost)"]
    E --> F["FastAPI REST API<br/>(Zamansal Harita + Alternatif Depo +<br/>TreeSHAP + What-If + KargoBot)"]
    F --> G["6 Sekmeli Web Paneli<br/>(Leaflet Time-Slider + Isı Haritası +<br/>Tailwind CSS + Chart.js)"]
```

---

<a id="veri-eda"></a>
## 🗄️ 7 Tablolu İlişkisel Veri Mimarisi & Coğrafi/Zamansal EDA

Tek bir düz tablo yerine [Kaggle Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) veri setindeki **7 farklı ilişkisel tablo** ortak anahtarlarla birleştirilmiştir:

| CSV Dosyası | Ortak Anahtar | Üretilen Bilgiler | Neden Zorunlu? |
| :--- | :--- | :--- | :--- |
| `olist_orders_dataset.csv` | `order_id` | Tahmini teslim süresi, onay süresi, ay, hafta sonu, gecikme etiketi | Zaman çizelgesi ve gerçek gecikme hedef etiketi buradadır. |
| `olist_order_items_dataset.csv` | `order_id`, `product_id`, `seller_id` | Ürün sayısı, sipariş tutarı, kargo ücreti, satıcı hazırlık limiti | Mali büyüklük, kargo bedeli ve ürün/satıcı köprüsüdür. |
| `olist_products_dataset.csv` | `product_id` | Ürün ağırlığı (g), hacim (cm³), lojistik desi ağırlığı | Ağır ve büyük hacimli paketlerin aktarma riskini yakalar. |
| `olist_order_payments_dataset.csv` | `order_id` | Taksit sayısı, ödeme tipi (Kredi Kartı / Boleto vb.) | Ödeme onay kanalının teslimat hızına etkisini ölçer. |
| `olist_customers_dataset.csv` | `customer_id`, `zip_code` | Alıcı eyaleti ve posta kodu | Teslimat bölgesini ve varış koordinatını belirler. |
| `olist_sellers_dataset.csv` | `seller_id`, `zip_code` | Satıcı eyaleti ve şehirler arası gönderim bayrağı | Çıkış deposunu ve eyaletler arası geçişi belirler. |
| `olist_geolocation_dataset.csv` | `zip_code_prefix` | Haversine mesafe (km), günlük gerekli hız, 27 eyalet koordinatı | Enlem-boylamdan gerçek kuş uçuşu mesafeyi ve risk haritasını üretir. |

<details>
<summary><b>📐 Türetilen 18 Mühendislik Özelliğini ve Formülleri Görüntüle (Tıklayın)</b></summary>

<br/>

- **14 Temel Sipariş Özelliği:** `mesafe_km` *(Haversine formülü)*, `urun_sayisi`, `toplam_fiyat`, `kargo_ucreti`, `urun_agirligi_g`, `urun_hacmi_cm3` *(En × Boy × Yükseklik)*, `kargoya_verme_limiti_gun`, `taksit_sayisi`, `kredi_karti_mi`, `tahmini_teslim_gun`, `onay_suresi_saat`, `siparis_ayi`, `hafta_sonu`, `farkli_eyalet`.
- **Otomatik Hesaplanan 4 Lojistik Oran (Para Biriminden Bağımsız):**
  - **Günlük Gerekli Hız (`gunluk_gerekli_hiz_km`):** `mesafe_km / tahmini_teslim_gun`
  - **Lojistik Desi Ağırlığı (`desi_agirlik`):** `urun_hacmi_cm3 / 3000`
  - **Kargo / Fiyat Oranı (`kargo_fiyat_orani`):** `kargo_ucreti / toplam_fiyat`
  - **Km Başına Kargo (`km_basina_kargo`):** `kargo_ucreti / mesafe_km`

</details>

### 📊 Veri Kalitesi, İstatistiksel Doğrulama ve Veri Sızıntısı Koruması

- **Coğrafi & Zamansal Risk Analizi:** 1.000.163 ham GPS kaydından 27 eyaletin medyan koordinatları, 10 ana depo merkezi, en riskli 12 şehirler arası kargo koridoru ve **12 aylık zamansal risk dağılımı** çıkarılmıştır. Yıllık ortalama %8,11 iken Şubat–Mart ve Kasım kampanya dönemlerinde gecikmelerin bölgesel olarak %25–%48 bandına sıçradığı tespit edilmiştir.
- **Eksik & Aykırı Değer Politikası:** Eksik tarihli ve iptal edilen kayıtlar elenmiş; sayısal alanlardaki **511 eksik hücre** medyan ile doldurulmuştur. Zaman sütunlarındaki hatalı uç değerler alan sınırlarıyla kırpılırken (`np.clip`), IQR yöntemiyle tespit edilen uzak mesafe (7.502), ağır paket (13.702) ve yüksek kargo (9.694) kayıtları gerçek lojistik risk sinyali taşıdığı için ağaç tabanlı modellerde bilinçli olarak korunmuştur.
- **SciPy Bağımsız Örneklem Welch t-Testi:** Geciken kargoların ortalama mesafesi **737,8 km**, zamanında ulaşanların ise **587,8 km** olarak ölçülmüştür. Yapılan istatistiksel test sonucunda **`t = 18,73` ve `p < 0,001`** elde edilerek mesafe farkının istatistiksel olarak anlamlı olduğu doğrulanmıştır.
- **Veri Sızıntısı (Data Leakage) Önleme:** Teslimat sonrasında oluşan müşteri yorumları (`olist_order_reviews_dataset.csv`) ve kargoya veriliş tarihi (`order_delivered_carrier_date`) modele dahil edilmemiştir.

---

<a id="model-sonuclari"></a>
## 🏆 Model Karşılaştırma Sonuçları

Gerçek kayıtlarda gecikme oranı **%8,11** olduğu için standart algoritmalar çoğunluk sınıfını ezberleyip gecikmelerin neredeyse tamamını kaçırmaktadır. Şampiyon **XGBoost (Gecikme Cezalı)** modeli `RandomizedSearchCV` hiperparametre optimizasyonu ve dengeli sınıf ağırlığı (`scale_pos_weight: 4.0–5.0`) ile eğitilerek **19.294 test siparişi** üzerinde en yüksek dengeli performansı sağlamıştır:

| Algoritma | Accuracy | Precision | Recall *(Yakalama)* | F1-Score | Test ROC-AUC | 5-Fold CV AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🥇 XGBoost (Gecikme Cezalı - Optimize)** | **%88,0** | **%29,8** | **%35,5** | **%32,4** | **%77,1** | **%77,2 (±0,6)** |
| XGBoost (Standart) | %92,0 | %66,2 | %2,9 | %5,5 | %77,4 | %77,3 (±0,7) |
| Random Forest | %91,9 | %58,3 | %1,3 | %2,6 | %76,8 | %76,5 (±0,5) |
| MLP Yapay Sinir Ağı | %91,8 | %42,0 | %3,2 | %5,9 | %74,8 | %74,7 (±0,7) |
| Logistic Regression | %91,9 | %0,0 | %0,0 | %0,0 | %67,3 | %67,6 (±0,6) |

> **💡 Kritik Bulgu:** Dengeli gecikme cezası ile geciken kargoları yakalama oranı (Recall) **%2,9'dan %35,5'e**, F1-Score ise **%5,5'ten %32,4'e** yükselmiştir. Ayrıca Test ROC-AUC (**%77,1**) ile 5-Fold CV ortalamasının (**%77,2 ± 0,6**) örtüşmesi modelin ezberleme (overfitting) yapmadığını kanıtlar.

---

<a id="ekran-goruntuleri"></a>
## 📸 Uygulama Ekran Görüntüleri ve Rapor Görselleri

| Coğrafi & Zamansal Risk Haritası | Canlı Operasyon & Alternatif Depo Önerisi |
| :---: | :---: |
| ![Coğrafi Risk Haritası](assets/harita.png) | ![Operasyon Haritası](assets/operasyon.png) |

| Zamansal Risk Isı Haritası (12 Eyalet × 12 Ay) | 7 Tablolu ER Veri İlişki Şeması |
| :---: | :---: |
| ![Zamansal Risk Isı Haritası](assets/zamansal_harita.png) | ![7 Tablolu ER Veri Şeması](assets/er_sema.png) |

---

<a id="web-paneli"></a>
## 🖥️ 6 Sekmeli Web Kontrol Paneli

| Sekme / Modül | Sunulan Yetenekler |
| :--- | :--- |
| **1. Genel Bakış & Harita** | **Leaflet.js + OpenStreetMap** tabanlı Brezilya coğrafi ve **12 aylık zamansal risk haritası** *(Ay Kaydırıcısı + "Zamanı Oynat" animasyonu)*, tıklanabilir **12 Eyalet × 12 Ay Zamansal Risk Isı Haritası**, aya göre güncellenen koridor listesi, EDA grafikleri, SciPy t-testi ve **Aktif Model Özet Şeridi** |
| **2. Operasyon Haritası** | Harita üzerinden tıklayarak çıkış deposu ve varış noktası seçimi, canlı renkli rota çizimi, **Alternatif Yakın Depo Önerileri** (*Haritada Gör* / *Bu Depodan Çıkar*), What-If simülasyonu, sade risk nedenleri, açılır **TreeSHAP & 5 Model Teknik Detay**, hazır müşteri mesajı, PDF rapor ve Türkçe sesli özet |
| **3. Toplu CSV Analizi** | Hazır 20 siparişlik veri seti (`data/ornek_siparisler.csv`) veya kullanıcı CSV'si ile canlı eşik kaydırıcısı, arama/sıralama/filtreleme, tek tıkla **Haritada Aç** aktarımı ve CSV indirme |
| **4. Modeller & ROC** | Tıklanabilir 5-Fold CV karşılaştırma tablosu, aktif modeli vurgulayan ROC eğrisi, senkronize **2x2 Hata Matrisi**, eşik optimizasyon eğrisi ve özellik önem sıralaması |
| **5. Tahmin Geçmişi** | Oturum boyunca analiz edilen rotaların zaman damgalı kaydı ve tek tıkla CSV dışa aktarımı |
| **6. Akademik & Şema** | Hedef kullanıcı ve iş problemi kartları, **7 Tablolu Görsel ER İlişki Şeması (SVG)**, tablo birleştirme gerekçeleri, matematiksel formüller ve veri sızıntısı önleme politikası |
| **⚙️ Küresel Model Seçici & Sistem Ayarları** | Sayfa yenilemeden tüm sekmeleri güncelleyen üst model seçici, **4 renk teması** *(Klasik Kehribar, Gece Mavisi, Zümrüt Grafit, Projeksiyon Dostu Kurumsal Açık)*, **Sunum / Büyük Yazı Modu**, hazır operasyonel risk profilleri, SHAP özellik sayısı ve sesli okuma hız ayarları |
| **🤖 KargoBot AI Asistanı** | `.env` üzerinden bağlanan canlı **Groq LLM** ile ekrandaki rota, alternatif depo ve SHAP verilerini yorumlayan; API/internet olmadığında otomatik yerel asistana geçen hibrit sohbet botu |

---

## 📁 Proje Klasör Yapısı

```text
mbu1-proje/
├── assets/
│   ├── banner.jpeg               # Proje kapak görseli
│   ├── harita.png                # 1. Sekme — Coğrafi ve zamansal risk haritası ekran görüntüsü
│   ├── operasyon.png             # 2. Sekme — Canlı rota & alternatif depo ekran görüntüsü
│   ├── zamansal_harita.png       # 1. Sekme — 12 Eyalet × 12 Ay zamansal risk ısı haritası
│   └── er_sema.png               # 6. Sekme — 7 tablolu ER şeması ekran görüntüsü
├── data/
│   └── ornek_siparisler.csv      # 20 siparişlik hazır test şablonu
├── models/
│   ├── eda_ozet.json             # EDA, korelasyon, SciPy testi, coğrafi ve aylık zamansal harita özeti
│   └── metrikler.json            # Model metrikleri, ROC ve 5-Fold CV raporları
├── notebooks/
│   └── kesif.ipynb               # Pandas, SciPy, Matplotlib ve Seaborn EDA + harita defteri
├── src/
│   ├── __init__.py               # Paket giriş dosyası
│   ├── veri.py                   # 7 CSV birleştirme, 18 özellik, EDA ve coğrafi/zamansal harita verisi
│   ├── model.py                  # RandomizedSearchCV optimizasyonu, 5 model ve 5-Fold CV
│   └── utils.py                  # Zamanlayıcı dekoratörü
├── tests/
│   └── test_veri.py              # Pytest birim testleri
├── web/
│   └── index.html                # 6 sekmeli coğrafi/zamansal haritalı karar destek paneli ve KargoBot
├── app.py                        # FastAPI sunucusu, zamansal harita, alternatif depo, TreeSHAP ve KargoBot
├── baslat.bat                    # Tek tıkla sunucu başlatma betiği
├── main.py                       # Veri işleme ve model eğitim akışı
└── requirements.txt              # Gerekli Python paketleri
```

---

<a id="kurulum"></a>
## 🚀 Kurulum ve Çalıştırma

1. **Gerekli kütüphaneleri yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Veri setini hazırlayın:**
   Kaggle üzerinden [`olistbr/brazilian-ecommerce`](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) veri setini indirip CSV dosyalarını `data/` klasörüne yerleştirin.

3. ***(İsteğe bağlı)* Canlı KargoBot LLM anahtarını ekleyin:**
   Proje kök dizininde `.env` dosyası oluşturup API anahtarınızı tanımlayın *(tanımlanmazsa yerel yedek asistan otomatik devreye girer)*:
   ```text
   GROQ_API_KEY=gsk_anahtariniz
   ```

4. **Modelleri hiperparametre optimizasyonu ve 5-Fold CV ile eğitin:**
   ```bash
   python main.py
   ```

5. **Web kontrol panelini başlatın:**
   `baslat.bat` dosyasına çift tıklayarak veya terminalden aşağıdaki komutu çalıştırarak tarayıcıda `http://127.0.0.1:8000` adresini açın:
   ```bash
   python app.py
   ```

6. **Birim testlerini çalıştırın:**
   ```bash
   pytest -v
   ```