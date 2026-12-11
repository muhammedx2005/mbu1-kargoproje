"""Olist E-Ticaret Kargo Gecikme Tahmini - Ana Çalıştırma Dosyası."""

from src.model import KargoModelYoneticisi
from src.veri import (
    eda_ozetini_kaydet,
    egitim_test_bol,
    verileri_yukle_ve_birlestir,
    veriyi_temizle_ve_hazirla,
)


def main() -> None:
    """7 gerçek CSV dosyasını birleştirir, modelleri eğitir ve raporları kaydeder."""
    print("=" * 66)
    print("E-TİCARET KARGO GECİKME TAHMİN SİSTEMİ (7 GERÇEK OLIST TABLOSU)")
    print("=" * 66)

    df = verileri_yukle_ve_birlestir()
    X, y, eda_ozet = veriyi_temizle_ve_hazirla(df)
    eda_ozetini_kaydet(eda_ozet)

    print(f"[BİLGİ] Sipariş sayısı: {eda_ozet['toplam_siparis']} | Özellik sayısı: {eda_ozet['ozellik_sayisi']}")
    print(f"[BİLGİ] Gecikme oranı: %{eda_ozet['gecikme_orani']} | Ort. Mesafe: {eda_ozet['ort_mesafe_km']} km")

    X_train, X_test, y_train, y_test = egitim_test_bol(X, y)

    yonetici = KargoModelYoneticisi(rastgele_tohum=42)
    en_iyi_ad, sonuclar = yonetici.egit_ve_kiyasla(X_train, X_test, y_train, y_test)

    print("\n--- MODEL KARŞILAŞTIRMA TABLOSU (DENGELENMİŞ) ---")
    print(f"{'Model':<24} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'AUC':>7}")
    print("-" * 64)
    for ad, m in sonuclar.items():
        print(
            f"{ad:<24} {m['accuracy']:>7.4f} {m['precision']:>7.4f} "
            f"{m['recall']:>7.4f} {m['f1_score']:>7.4f} {m['roc_auc']:>7.4f}"
        )

    print(f"\n[SONUÇ] En İyi Model: {en_iyi_ad}")
    print(f"[HATA MATRİSİ] {sonuclar[en_iyi_ad]['confusion_matrix']}")

    yonetici.kaydet()


if __name__ == "__main__":
    main()