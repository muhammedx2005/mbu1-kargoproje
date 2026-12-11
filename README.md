# KargoZeka AI — E-Ticaret Kargo Gecikme Tahmin ve Karar Destek Sistemi

**KargoZeka AI**, 7 ayrı gerçek ilişkisel e-ticaret veri tablosunu (Kaggle Olist Brazilian E-Commerce) birleştirerek siparişlerin teslimat gecikme riskini henüz kargo çıkmadan tahmin eden uçtan uca bir makine öğrenmesi ve web uygulamasıdır.

## Öne Çıkan Özellikler

* **7 İlişkisel Veri Seti Birleştirme:** `orders`, `order_items`, `products`, `order_payments`, `customers`, `sellers` ve `geolocation` tabloları ortak anahtarlarla birleştirilerek **96.470 gerçek sipariş** işlenir.
* **18 Mühendislik Özelliği (Feature Engineering):** Enlem-boylam üzerinden **Haversine kuş uçuşu mesafe (km)**, günlük gerekli hız (km/gün), lojistik desi ağırlığı, km başına kargo maliyeti, ödeme türü ve satıcı hazırlık limiti gibi özellikler türetilir.
* **Dengesiz Veri Çözümü & 5-Katlı Çapraz Doğrulama:** %8.11 gecikme oranına sahip dengesiz veride maliyet duyarlı öğrenme (`scale_pos_weight` ve `class_weight="balanced"`) uygulanır; 5 model **Stratified 5-Fold Cross Validation** ve **%80/%20 Stratified Test** ayrımıyla doğrulanır.
* **6 Sekmeli FastAPI Web Kontrol Paneli:**
  1. **Genel Bakış & EDA:** Aylık, eyalet, mesafe ve ödeme türü bazlı gerçek gecikme analizleri.
  2. **Canlı Tahmin & XAI:** Yarım daire risk göstergesi, 5 modelin anlık kıyaslaması, 18 özelliklik etki analizi ve sesli özet.
  3. **Toplu CSV Analizi:** Canlı karar eşiği kaydırıcısı, risk dağılım grafiği ve toplu CSV rapor indirme.
  4. **Modeller, ROC & Matris:** 5-Fold CV tablosu, AUC puanlı ROC eğrisi, seçilebilir 2x2 Hata Matrisi ve Karar Eşiği optimizasyon eğrisi.
  5. **Tahmin Geçmişi:** Oturum bazlı canlı analiz kayıtları.
  6. **Akademik & Veri Mimarisi:** 7 tablo ilişki haritası, formüller ve veri sızıntısı önleme politikası.

## Proje Klasör Yapısı

```text
mbu1-proje/
├── data/
│   └── ornek_siparisler.csv      # 20 siparişlik hazır test şablonu
├── models/
│   ├── eda_ozet.json             # EDA istatistik özeti
│   └── metrikler.json            # Model metrikleri, ROC ve 5-Fold CV raporları
├── src/
│   ├── veri.py                   # 7 CSV birleştirme ve 18 özellik mühendisliği
│   ├── model.py                  # 5 model, Stratified 5-Fold CV ve kayıt
│   └── utils.py                  # Zamanlayıcı dekoratörü
├── tests/
│   └── test_veri.py              # Pytest birim testleri
├── web/
│   └── index.html                # 6 sekmeli SaaS kontrol paneli
├── app.py                        # FastAPI web sunucusu ve REST API
├── main.py                       # Veri işleme ve model eğitim akışı
└── requirements.txt              # Gerekli Python paketleri
```

## Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
2. Kaggle üzerinden [`olistbr/brazilian-ecommerce`](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) veri setini indirip CSV dosyalarını `data/` klasörüne yerleştirin.
3. Modelleri 5-Fold CV ile eğitip kaydedin:
   ```bash
   python main.py
   ```
4. Web kontrol panelini başlatın ve tarayıcıda `http://127.0.0.1:8000` adresini açın:
   ```bash
   python app.py
   ```
5. Birim testlerini çalıştırın:
   ```bash
   pytest -v
   ```