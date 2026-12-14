# KargoZeka AI — E-Ticaret Kargo Gecikme Tahmin ve Karar Destek Sistemi

**KargoZeka AI**, 7 ayrı gerçek ilişkisel e-ticaret veri tablosunu (Kaggle Olist Brazilian E-Commerce) birleştirerek siparişlerin teslimat gecikme riskini henüz kargo çıkmadan tahmin eden, açıklanabilir yapay zekâ (TreeSHAP), What-If simülasyonu ve canlı LLM destekli asistan içeren uçtan uca bir makine öğrenmesi web platformudur.

## Öne Çıkan Özellikler

- **7 İlişkisel Veri Seti Birleştirme:** `orders`, `order_items`, `products`, `order_payments`, `customers`, `sellers` ve `geolocation` tabloları ortak anahtarlarla birleştirilerek **96.470 gerçek sipariş** işlenir.
- **18 Mühendislik Özelliği & İstatistiksel EDA:** Enlem-boylam üzerinden **Haversine kuş uçuşu mesafe (km)**, günlük gerekli hız (km/gün), lojistik desi ağırlığı, km başına kargo maliyeti, ödeme türü ve satıcı hazırlık limiti türetilir; eksik değerler, IQR aykırı değer analizi, Pearson korelasyonu ve **SciPy Welch t-testi** ile doğrulanır.
- **Hiperparametre Optimizasyonu, Dengesiz Veri Çözümü & 5-Fold CV:** %8.11 gecikme oranına sahip dengesiz veride şampiyon XGBoost modeli `RandomizedSearchCV` ve dengeli gecikme cezası (`scale_pos_weight`) ile optimize edilir; 5 algoritma **Stratified 5-Fold Cross Validation** ve **%80/%20 Stratified Test** ayrımıyla doğrulanır.
- **Yedekli Groq LLM Destekli KargoBot AI Asistanı:** `.env` üzerinden bağlanan canlı Groq API ile ekrandaki tahmin, SHAP etkenleri ve model metrikleri hakkında doğal Türkçe soru-cevap sunar; internet veya API anahtarı olmadığında otomatik olarak yerel yedek (fallback) asistana geçer.
- **6 Sekmeli FastAPI Web Kontrol Paneli:**
  1. **Genel Bakış & EDA:** Aylık, eyalet, mesafe, ödeme türü, korelasyon grafikleri, veri kalitesi özeti ve SciPy t-testi.
  2. **Canlı Tahmin, TreeSHAP & What-If:** Yarım daire risk göstergesi, canlı rota akışı, 5 modelin anlık kıyaslaması, resmi **TreeSHAP** etki analizi, **What-If risk düşürme simülatörü**, PDF karar raporu ve sesli özet.
  3. **Toplu CSV Analizi:** Canlı karar eşiği kaydırıcısı, risk dağılım grafiği ve toplu CSV rapor indirme.
  4. **Modeller, ROC & Matris:** 5-Fold CV tablosu, AUC puanlı ROC eğrisi, seçilebilir 2x2 Hata Matrisi ve Karar Eşiği optimizasyon eğrisi.
  5. **Tahmin Geçmişi:** Oturum bazlı canlı analiz kayıtları.
  6. **Akademik & Veri Mimarisi:** 7 tablo ilişki haritası, formüller ve veri sızıntısı önleme politikası.

## Model Karşılaştırma Sonuçları (19.294 Test Siparişi)

| Algoritma | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Gecikme Cezalı - Optimize)** | **%88.0** | **%29.8** | **%35.5** | **%32.4** | **%77.1** | **%77.2 (±0.6)** |
| XGBoost (Standart) | %92.0 | %66.2 | %2.9 | %5.5 | %77.4 | %77.3 (±0.7) |
| Random Forest | %91.9 | %58.3 | %1.3 | %2.6 | %76.8 | %76.5 (±0.5) |
| MLP Yapay Sinir Ağı | %91.8 | %42.0 | %3.2 | %5.9 | %74.8 | %74.7 (±0.7) |
| Logistic Regression | %91.9 | %0.0 | %0.0 | %0.0 | %67.3 | %67.6 (±0.6) |

## Proje Klasör Yapısı

```text
mbu1-proje/
├── data/
│   └── ornek_siparisler.csv      # 20 siparişlik hazır test şablonu
├── models/
│   ├── eda_ozet.json             # EDA, korelasyon ve SciPy istatistik özeti
│   └── metrikler.json            # Model metrikleri, ROC ve 5-Fold CV raporları
├── notebooks/
│   └── kesif.ipynb               # Seaborn, Matplotlib ve SciPy EDA defteri
├── src/
│   ├── __init__.py               # Paket giriş dosyası
│   ├── veri.py                   # 7 CSV birleştirme, 18 özellik ve istatistiksel EDA
│   ├── model.py                  # RandomizedSearchCV optimizasyonu, 5 model ve 5-Fold CV
│   └── utils.py                  # Zamanlayıcı dekoratörü
├── tests/
│   └── test_veri.py              # Pytest birim testleri
├── web/
│   └── index.html                # 6 sekmeli SaaS kontrol paneli ve KargoBot arayüzü
├── app.py                        # FastAPI sunucusu, TreeSHAP, What-If ve Groq/Yerel KargoBot
├── baslat.bat                    # Tek tıkla sunucu başlatma betiği
├── main.py                       # Veri işleme ve model eğitim akışı
└── requirements.txt              # Gerekli Python paketleri
```

## Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
2. Kaggle üzerinden [`olistbr/brazilian-ecommerce`](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) veri setini indirip CSV dosyalarını `data/` klasörüne yerleştirin.
3. *(İsteğe bağlı)* Canlı KargoBot LLM yanıtları için proje kökünde `.env` dosyası oluşturup API anahtarınızı ekleyin (tanımlanmazsa yerel KargoBot otomatik çalışır):
   ```text
   GROQ_API_KEY=gsk_anahtariniz
   ```
4. Modelleri hiperparametre optimizasyonu ve 5-Fold CV ile eğitip kaydedin:
   ```bash
   python main.py
   ```
5. Web kontrol panelini başlatın (`baslat.bat` dosyasına çift tıklayarak veya terminalden) ve tarayıcıda `http://127.0.0.1:8000` adresini açın:
   ```bash
   python app.py
   ```
6. Birim testlerini çalıştırın:
   ```bash
   pytest -v
   ```