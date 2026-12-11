"""KargoZeka AI — Veri İşleme ve Model Eğitim Giriş Noktası."""

from src.model import KargoModelYoneticisi
from src.veri import (
    eda_ozetini_kaydet,
    egitim_test_bol,
    verileri_yukle_ve_birlestir,
    veriyi_temizle_ve_hazirla,
)


def main() -> None:
    """7 Olist tablosunu birleştirir, 18 özellik üretir ve 5 modeli 5-Fold CV ile eğitir."""
    print("=" * 64)
    print("KARGOZEKA AI — 7 İLİŞKİSEL OLIST TABLOSU & MODEL EĞİTİMİ")
    print("=" * 64)

    df = verileri_yukle_ve_birlestir()
    X, y, eda_ozet = veriyi_temizle_ve_hazirla(df)
    eda_ozetini_kaydet(eda_ozet)

    print(
        f"[BİLGİ] Sipariş: {eda_ozet['toplam_siparis']:,} | "
        f"Özellik: {eda_ozet['ozellik_sayisi']} | "
        f"Gecikme: %{eda_ozet['gecikme_orani']} | "
        f"Ort. Mesafe: {eda_ozet['ort_mesafe_km']} km"
    )

    X_train, X_test, y_train, y_test = egitim_test_bol(X, y)

    yonetici = KargoModelYoneticisi()
    en_iyi_ad, sonuclar = yonetici.egit_ve_kiyasla(X_train, X_test, y_train, y_test)
    yonetici.kaydet()

    print("\n--- SONUÇ TABLOSU ---")
    for ad, m in sonuclar.items():
        yildiz = " ★" if ad == en_iyi_ad else ""
        print(
            f"{ad:28s} | Recall: %{m['recall']*100:5.1f} | "
            f"ROC-AUC: %{m['roc_auc']*100:5.1f} | 5-Fold CV: %{m['cv_auc_mean']*100:5.1f}{yildiz}"
        )


if __name__ == "__main__":
    main()