"""7 bağlantılı gerçek Olist E-Ticaret CSV dosyasından 18 özellik üretimi ve EDA."""

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import zamanlayici


DATA_DIR = Path("data")
MODELS_DIR = Path("models")


def _haversine_km(
    lat1: pd.Series,
    lon1: pd.Series,
    lat2: pd.Series,
    lon2: pd.Series,
) -> np.ndarray:
    """İki enlem-boylam noktası arasındaki gerçek kuş uçuşu mesafeyi km cinsinden hesaplar."""
    dunya_yaricapi_km = 6371.0
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * dunya_yaricapi_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@zamanlayici
def verileri_yukle_ve_birlestir(veri_klasoru: Path = DATA_DIR) -> pd.DataFrame:
    """7 ayrı gerçek Olist CSV dosyasını ortak anahtarlarla birleştirir."""
    orders = pd.read_csv(veri_klasoru / "olist_orders_dataset.csv")
    items = pd.read_csv(veri_klasoru / "olist_order_items_dataset.csv")
    products = pd.read_csv(veri_klasoru / "olist_products_dataset.csv")
    customers = pd.read_csv(veri_klasoru / "olist_customers_dataset.csv")
    sellers = pd.read_csv(veri_klasoru / "olist_sellers_dataset.csv")
    payments = pd.read_csv(veri_klasoru / "olist_order_payments_dataset.csv")
    geo = pd.read_csv(veri_klasoru / "olist_geolocation_dataset.csv")

    tablo_satirlari = {
        "olist_orders_dataset.csv": int(len(orders)),
        "olist_order_items_dataset.csv": int(len(items)),
        "olist_products_dataset.csv": int(len(products)),
        "olist_customers_dataset.csv": int(len(customers)),
        "olist_sellers_dataset.csv": int(len(sellers)),
        "olist_order_payments_dataset.csv": int(len(payments)),
        "olist_geolocation_dataset.csv": int(len(geo)),
    }

    orders = orders[orders["order_status"] == "delivered"].copy()
    orders = orders.dropna(
        subset=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    )

    geo_ozet = (
        geo.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(lat=("geolocation_lat", "mean"), lng=("geolocation_lng", "mean"))
    )

    items_ozet = (
        items.groupby("order_id", as_index=False)
        .agg(
            urun_sayisi=("order_item_id", "count"),
            toplam_fiyat=("price", "sum"),
            kargo_ucreti=("freight_value", "sum"),
            product_id=("product_id", "first"),
            seller_id=("seller_id", "first"),
            shipping_limit_date=("shipping_limit_date", "first"),
        )
    )

    pay_ozet = (
        payments.groupby("order_id", as_index=False)
        .agg(
            taksit_sayisi=("payment_installments", "max"),
            odeme_tutari=("payment_value", "sum"),
            odeme_tipi=("payment_type", "first"),
        )
    )

    musteri_geo = customers[
        ["customer_id", "customer_state", "customer_zip_code_prefix"]
    ].merge(
        geo_ozet.rename(columns={"lat": "c_lat", "lng": "c_lng"}),
        left_on="customer_zip_code_prefix",
        right_on="geolocation_zip_code_prefix",
        how="left",
    )

    satici_geo = sellers[
        ["seller_id", "seller_state", "seller_zip_code_prefix"]
    ].merge(
        geo_ozet.rename(columns={"lat": "s_lat", "lng": "s_lng"}),
        left_on="seller_zip_code_prefix",
        right_on="geolocation_zip_code_prefix",
        how="left",
    )

    df = (
        orders
        .merge(items_ozet, on="order_id", how="inner")
        .merge(products, on="product_id", how="left")
        .merge(pay_ozet, on="order_id", how="left")
        .merge(
            musteri_geo[["customer_id", "customer_state", "c_lat", "c_lng"]],
            on="customer_id",
            how="left",
        )
        .merge(
            satici_geo[["seller_id", "seller_state", "s_lat", "s_lng"]],
            on="seller_id",
            how="left",
        )
    )
    df.attrs["tablo_satirlari"] = tablo_satirlari
    return df


def veriyi_temizle_ve_hazirla(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """7 tablodan 18 mühendislik özelliği türetir ve kapsamlı EDA özetini üretir."""
    veri = df.copy()
    tablo_satirlari = df.attrs.get("tablo_satirlari", {})

    satin_alma = pd.to_datetime(veri["order_purchase_timestamp"])
    onay = pd.to_datetime(veri["order_approved_at"]).fillna(satin_alma)
    teslim = pd.to_datetime(veri["order_delivered_customer_date"])
    tahmini = pd.to_datetime(veri["order_estimated_delivery_date"])
    kargo_limit = pd.to_datetime(veri["shipping_limit_date"]).fillna(
        satin_alma + pd.Timedelta(days=5)
    )

    y = (teslim > tahmini).astype(int)

    mesafe_serisi = pd.Series(
        _haversine_km(veri["c_lat"], veri["c_lng"], veri["s_lat"], veri["s_lng"]),
        index=veri.index,
    )
    mesafe_serisi = mesafe_serisi.fillna(mesafe_serisi.median())

    hacim_serisi = (
        veri["product_length_cm"]
        * veri["product_height_cm"]
        * veri["product_width_cm"]
    )
    hacim_serisi = hacim_serisi.fillna(hacim_serisi.median())

    tahmini_gun = np.clip((tahmini - satin_alma).dt.days, 1, 120)
    kargo_limit_gun = np.clip(
        (kargo_limit - satin_alma).dt.total_seconds() / 86400.0, 1.0, 60.0
    )
    onay_saat = np.clip(
        (onay - satin_alma).dt.total_seconds() / 3600.0, 0.0, 240.0
    )

    kargo_fiyat_orani = veri["kargo_ucreti"] / np.maximum(veri["toplam_fiyat"], 1.0)
    km_basina_kargo = veri["kargo_ucreti"] / np.maximum(mesafe_serisi, 1.0)
    gunluk_gerekli_hiz = mesafe_serisi / np.maximum(tahmini_gun, 1.0)
    desi_agirlik = hacim_serisi / 3000.0
    kredi_karti_mi = (
        veri["odeme_tipi"].fillna("credit_card") == "credit_card"
    ).astype(int)

    ozellikler = pd.DataFrame({
        "mesafe_km": mesafe_serisi,
        "gunluk_gerekli_hiz_km": gunluk_gerekli_hiz,
        "urun_sayisi": veri["urun_sayisi"],
        "toplam_fiyat": veri["toplam_fiyat"],
        "kargo_ucreti": veri["kargo_ucreti"],
        "kargo_fiyat_orani": kargo_fiyat_orani,
        "km_basina_kargo": km_basina_kargo,
        "urun_agirligi_g": veri["product_weight_g"],
        "urun_hacmi_cm3": hacim_serisi,
        "desi_agirlik": desi_agirlik,
        "kargoya_verme_limiti_gun": kargo_limit_gun,
        "taksit_sayisi": veri["taksit_sayisi"],
        "kredi_karti_mi": kredi_karti_mi,
        "tahmini_teslim_gun": tahmini_gun,
        "onay_suresi_saat": onay_saat,
        "siparis_ayi": satin_alma.dt.month,
        "hafta_sonu": (satin_alma.dt.day_of_week >= 5).astype(int),
        "farkli_eyalet": (veri["customer_state"] != veri["seller_state"]).astype(int),
    })

    for sutun in ozellikler.columns:
        if ozellikler[sutun].isna().any():
            ozellikler[sutun] = ozellikler[sutun].fillna(ozellikler[sutun].median())

    gecikme_df = pd.DataFrame({
        "ay": satin_alma.dt.month,
        "eyalet": veri["customer_state"].fillna("Bilinmiyor"),
        "gecikti": y,
        "mesafe_km": ozellikler["mesafe_km"],
        "odeme_tipi": veri["odeme_tipi"].fillna("other"),
        "gercek_teslim_gun": (teslim - satin_alma).dt.days,
    })

    aylik = gecikme_df.groupby("ay")["gecikti"].mean().mul(100).round(2).to_dict()

    en_cok_eyaletler = gecikme_df["eyalet"].value_counts().head(10).index.tolist()
    eyalet_bazli = (
        gecikme_df[gecikme_df["eyalet"].isin(en_cok_eyaletler)]
        .groupby("eyalet")["gecikti"]
        .mean()
        .mul(100)
        .round(2)
        .sort_values(ascending=False)
        .to_dict()
    )

    mesafe_aralik = pd.cut(
        gecikme_df["mesafe_km"],
        bins=[-1, 250, 500, 1000, 2000, 20000],
        labels=["0-250 km", "250-500 km", "500-1000 km", "1000-2000 km", "2000+ km"],
    )
    mesafe_bazli = (
        gecikme_df.groupby(mesafe_aralik, observed=False)["gecikti"]
        .mean()
        .mul(100)
        .round(2)
        .to_dict()
    )

    odeme_esleme = {
        "credit_card": "Kredi Kartı",
        "boleto": "Banka Fişi (Boleto)",
        "voucher": "Kupon (Voucher)",
        "debit_card": "Banka Kartı",
    }
    gecikme_df["odeme_tr"] = gecikme_df["odeme_tipi"].map(odeme_esleme).fillna("Diğer")
    odeme_bazli = (
        gecikme_df[gecikme_df["odeme_tr"] != "Diğer"]
        .groupby("odeme_tr")["gecikti"]
        .mean()
        .mul(100)
        .round(2)
        .sort_values(ascending=False)
        .to_dict()
    )

    eda_ozet = {
        "toplam_siparis": int(len(ozellikler)),
        "gecikme_orani": round(float(y.mean() * 100), 2),
        "ort_mesafe_km": round(float(ozellikler["mesafe_km"].mean()), 1),
        "ort_teslim_gun": round(float(gecikme_df["gercek_teslim_gun"].mean()), 1),
        "birlestirilen_tablo_sayisi": 7,
        "ozellik_sayisi": int(ozellikler.shape[1]),
        "aylik_gecikme": {str(k): v for k, v in sorted(aylik.items())},
        "eyalet_gecikme": eyalet_bazli,
        "mesafe_gecikme": {str(k): float(v) for k, v in mesafe_bazli.items()},
        "odeme_gecikme": {str(k): float(v) for k, v in odeme_bazli.items()},
        "tablo_satirlari": tablo_satirlari,
    }

    return ozellikler, y, eda_ozet


def eda_ozetini_kaydet(eda_ozet: Dict, hedef_klasor: Path = MODELS_DIR) -> None:
    """Dashboard EDA ve Akademik sekmesi için istatistik özetini JSON olarak kaydeder."""
    hedef_klasor.mkdir(parents=True, exist_ok=True)
    with open(hedef_klasor / "eda_ozet.json", "w", encoding="utf-8") as f:
        json.dump(eda_ozet, f, ensure_ascii=False, indent=2)


def egitim_test_bol(
    X: pd.DataFrame,
    y: pd.Series,
    test_orani: float = 0.2,
    rastgele_tohum: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Veriyi sınıf dengesini koruyarak eğitim ve test olarak ayırır."""
    return train_test_split(
        X,
        y,
        test_size=test_orani,
        random_state=rastgele_tohum,
        stratify=y,
    )