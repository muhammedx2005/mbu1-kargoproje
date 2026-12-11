"""KargoZeka AI veri boru hattı, 18 özellik ve model çıktıları için birim testleri."""

import json
from pathlib import Path

from src.veri import (
    egitim_test_bol,
    verileri_yukle_ve_birlestir,
    veriyi_temizle_ve_hazirla,
)


def test_yedi_tablo_birlestirme_ve_on_sekiz_ozellik() -> None:
    """7 Olist CSV tablosunun birleşip eksiksiz 18 özellik ürettiğini doğrular."""
    df = verileri_yukle_ve_birlestir()
    assert len(df) > 90000

    X, y, eda = veriyi_temizle_ve_hazirla(df)
    assert X.shape[1] == 18
    assert X.isna().sum().sum() == 0
    assert set(y.unique()).issubset({0, 1})
    assert eda["birlestirilen_tablo_sayisi"] == 7
    assert eda["ozellik_sayisi"] == 18


def test_stratified_egitim_test_bolunmesi() -> None:
    """Verinin sınıf dengesi korunarak %80 eğitim / %20 test bölündüğünü doğrular."""
    df = verileri_yukle_ve_birlestir()
    X, y, _ = veriyi_temizle_ve_hazirla(df)

    X_train, X_test, y_train, y_test = egitim_test_bol(X, y, test_orani=0.2)
    assert len(X_train) + len(X_test) == len(X)
    assert abs((len(X_test) / len(X)) - 0.2) < 0.01
    assert abs(float(y_train.mean()) - float(y_test.mean())) < 0.005


def test_kayitli_model_ve_rapor_dosyalari() -> None:
    """Eğitilen modellerin, 5-Fold CV skorlarının ve EDA özetinin varlığını doğrular."""
    models_dir = Path("models")
    assert (models_dir / "tum_modeller.pkl").exists()
    assert (models_dir / "metrikler.json").exists()
    assert (models_dir / "eda_ozet.json").exists()

    rapor = json.loads((models_dir / "metrikler.json").read_text(encoding="utf-8"))
    assert "en_iyi_model" in rapor
    assert len(rapor["ozellik_sutunlari"]) == 18
    sampiyon = rapor["modeller"][rapor["en_iyi_model"]]
    assert sampiyon["roc_auc"] > 0.70
    assert "cv_auc_mean" in sampiyon