"""7 bağlantılı gerçek Olist E-Ticaret CSV dosyasından 18 özellik üretimi, EDA ve coğrafi/zamansal harita özeti."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.utils import zamanlayici


DATA_DIR = Path("data")
MODELS_DIR = Path("models")

EYALET_ISIMLERI: Dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AM": "Amazonas",
    "AP": "Amapá",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal (Brasília)",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "PB": "Paraíba",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "PR": "Paraná",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondônia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "São Paulo",
    "TO": "Tocantins",
}

VARSAYILAN_EYALET_KOORD: Dict[str, Tuple[float, float]] = {
    "AC": (-9.97, -67.81),
    "AL": (-9.65, -35.73),
    "AM": (-3.12, -60.02),
    "AP": (0.03, -51.07),
    "BA": (-12.97, -38.50),
    "CE": (-3.73, -38.52),
    "DF": (-15.79, -47.88),
    "ES": (-20.32, -40.34),
    "GO": (-16.68, -49.26),
    "MA": (-2.53, -44.30),
    "MG": (-19.92, -43.94),
    "MS": (-20.47, -54.62),
    "MT": (-15.60, -56.10),
    "PA": (-1.45, -48.50),
    "PB": (-7.12, -34.86),
    "PE": (-8.05, -34.88),
    "PI": (-5.09, -42.80),
    "PR": (-25.43, -49.27),
    "RJ": (-22.91, -43.17),
    "RN": (-5.79, -35.21),
    "RO": (-8.76, -63.90),
    "RR": (2.82, -60.67),
    "RS": (-30.03, -51.23),
    "SC": (-27.60, -48.55),
    "SE": (-10.95, -37.07),
    "SP": (-23.55, -46.63),
    "TO": (-10.18, -48.33),
}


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


def _cografi_harita_ozeti_uret(
    veri: pd.DataFrame,
    y: pd.Series,
    mesafe_serisi: pd.Series,
    gercek_teslim_gun: pd.Series,
) -> Dict[str, Any]:
    """Veri setindeki gerçek eyalet koordinatları, gecikme oranları, koridorlar ve aylık zamansal harita verisini çıkarır."""
    ay_serisi = pd.to_datetime(veri["order_purchase_timestamp"]).dt.month
    harita_df = pd.DataFrame({
        "alici_eyalet": veri["customer_state"].fillna("SP"),
        "satici_eyalet": veri["seller_state"].fillna("SP"),
        "c_lat": veri["c_lat"].where(veri["c_lat"].between(-34.0, 6.0)),
        "c_lng": veri["c_lng"].where(veri["c_lng"].between(-74.0, -34.0)),
        "gecikti": y.values,
        "mesafe_km": mesafe_serisi.values,
        "teslim_gun": gercek_teslim_gun.values,
        "ay": ay_serisi.values,
    })

    satici_adetleri = harita_df["satici_eyalet"].value_counts().to_dict()

    eyalet_grup = harita_df.groupby("alici_eyalet").agg(
        siparis_sayisi=("gecikti", "count"),
        gecikme_orani=("gecikti", "mean"),
        ort_mesafe_km=("mesafe_km", "mean"),
        ort_teslim_gun=("teslim_gun", "mean"),
        lat=("c_lat", "median"),
        lng=("c_lng", "median"),
    )

    eyaletler: List[Dict[str, Any]] = []
    koord_harita: Dict[str, Tuple[float, float]] = {}

    for kod, satir in eyalet_grup.iterrows():
        kod_str = str(kod)
        vars_lat, vars_lng = VARSAYILAN_EYALET_KOORD.get(kod_str, (-15.79, -47.88))
        lat_val = vars_lat if pd.isna(satir["lat"]) else round(float(satir["lat"]), 4)
        lng_val = vars_lng if pd.isna(satir["lng"]) else round(float(satir["lng"]), 4)
        koord_harita[kod_str] = (lat_val, lng_val)

        satici_sayisi = int(satici_adetleri.get(kod_str, 0))
        eyaletler.append({
            "kod": kod_str,
            "ad": EYALET_ISIMLERI.get(kod_str, kod_str),
            "lat": lat_val,
            "lng": lng_val,
            "siparis_sayisi": int(satir["siparis_sayisi"]),
            "satici_siparis_sayisi": satici_sayisi,
            "gecikme_orani": round(float(satir["gecikme_orani"]) * 100.0, 2),
            "ort_mesafe_km": round(float(satir["ort_mesafe_km"]), 1),
            "ort_teslim_gun": round(float(satir["ort_teslim_gun"]), 1),
        })

    eyaletler.sort(key=lambda x: x["siparis_sayisi"], reverse=True)

    depo_merkezleri = sorted(
        [e for e in eyaletler if e["satici_siparis_sayisi"] >= 200],
        key=lambda x: x["satici_siparis_sayisi"],
        reverse=True,
    )[:10]

    depo_kodlari = {d["kod"] for d in depo_merkezleri}
    for e in eyaletler:
        e["depo_hub"] = e["kod"] in depo_kodlari

    sehirler_arasi = harita_df[harita_df["satici_eyalet"] != harita_df["alici_eyalet"]]
    koridor_grup = (
        sehirler_arasi.groupby(["satici_eyalet", "alici_eyalet"])
        .agg(
            siparis_sayisi=("gecikti", "count"),
            gecikme_orani=("gecikti", "mean"),
            ort_mesafe_km=("mesafe_km", "mean"),
        )
        .reset_index()
    )
    yogun_koridorlar = koridor_grup[koridor_grup["siparis_sayisi"] >= 250].sort_values(
        by="gecikme_orani", ascending=False
    )

    koridorlar: List[Dict[str, Any]] = []
    for _, ksatir in yogun_koridorlar.head(12).iterrows():
        c_kod = str(ksatir["satici_eyalet"])
        v_kod = str(ksatir["alici_eyalet"])
        c_lat, c_lng = koord_harita.get(c_kod, VARSAYILAN_EYALET_KOORD.get(c_kod, (-23.55, -46.63)))
        v_lat, v_lng = koord_harita.get(v_kod, VARSAYILAN_EYALET_KOORD.get(v_kod, (-12.97, -38.50)))
        koridorlar.append({
            "cikis": c_kod,
            "varis": v_kod,
            "cikis_ad": EYALET_ISIMLERI.get(c_kod, c_kod),
            "varis_ad": EYALET_ISIMLERI.get(v_kod, v_kod),
            "cikis_lat": c_lat,
            "cikis_lng": c_lng,
            "varis_lat": v_lat,
            "varis_lng": v_lng,
            "siparis_sayisi": int(ksatir["siparis_sayisi"]),
            "gecikme_orani": round(float(ksatir["gecikme_orani"]) * 100.0, 2),
            "ort_mesafe_km": round(float(ksatir["ort_mesafe_km"]), 1),
        })

    aylik_eyaletler: Dict[str, List[Dict[str, Any]]] = {}
    aylik_koridorlar: Dict[str, List[Dict[str, Any]]] = {}
    aylik_ozet: Dict[str, Dict[str, Any]] = {}

    for ay_no in range(1, 13):
        ay_str = str(ay_no)
        ay_df = harita_df[harita_df["ay"] == ay_no]
        if ay_df.empty:
            aylik_eyaletler[ay_str] = []
            aylik_koridorlar[ay_str] = []
            aylik_ozet[ay_str] = {"siparis_sayisi": 0, "gecikme_orani": 0.0}
            continue

        aylik_ozet[ay_str] = {
            "siparis_sayisi": int(len(ay_df)),
            "gecikme_orani": round(float(ay_df["gecikti"].mean()) * 100.0, 2),
        }

        ay_eyalet_grup = ay_df.groupby("alici_eyalet").agg(
            siparis_sayisi=("gecikti", "count"),
            gecikme_orani=("gecikti", "mean"),
            ort_mesafe_km=("mesafe_km", "mean"),
            ort_teslim_gun=("teslim_gun", "mean"),
        )
        ay_eyalet_liste: List[Dict[str, Any]] = []
        for kod, satir in ay_eyalet_grup.iterrows():
            kod_str = str(kod)
            lat_val, lng_val = koord_harita.get(
                kod_str, VARSAYILAN_EYALET_KOORD.get(kod_str, (-15.79, -47.88))
            )
            ay_eyalet_liste.append({
                "kod": kod_str,
                "ad": EYALET_ISIMLERI.get(kod_str, kod_str),
                "lat": lat_val,
                "lng": lng_val,
                "siparis_sayisi": int(satir["siparis_sayisi"]),
                "gecikme_orani": round(float(satir["gecikme_orani"]) * 100.0, 2),
                "ort_mesafe_km": round(float(satir["ort_mesafe_km"]), 1),
                "ort_teslim_gun": round(float(satir["ort_teslim_gun"]), 1),
                "depo_hub": kod_str in depo_kodlari,
            })
        ay_eyalet_liste.sort(key=lambda x: x["siparis_sayisi"], reverse=True)
        aylik_eyaletler[ay_str] = ay_eyalet_liste

        ay_sa = ay_df[ay_df["satici_eyalet"] != ay_df["alici_eyalet"]]
        ay_kor_liste: List[Dict[str, Any]] = []
        if not ay_sa.empty:
            ay_kor_grup = (
                ay_sa.groupby(["satici_eyalet", "alici_eyalet"])
                .agg(
                    siparis_sayisi=("gecikti", "count"),
                    gecikme_orani=("gecikti", "mean"),
                    ort_mesafe_km=("mesafe_km", "mean"),
                )
                .reset_index()
            )
            yogun_ay_kor = ay_kor_grup[ay_kor_grup["siparis_sayisi"] >= 25]
            if yogun_ay_kor.empty:
                yogun_ay_kor = ay_kor_grup
            yogun_ay_kor = yogun_ay_kor.sort_values(by="gecikme_orani", ascending=False)
            for _, ksatir in yogun_ay_kor.head(10).iterrows():
                c_kod = str(ksatir["satici_eyalet"])
                v_kod = str(ksatir["alici_eyalet"])
                c_lat, c_lng = koord_harita.get(c_kod, VARSAYILAN_EYALET_KOORD.get(c_kod, (-23.55, -46.63)))
                v_lat, v_lng = koord_harita.get(v_kod, VARSAYILAN_EYALET_KOORD.get(v_kod, (-12.97, -38.50)))
                ay_kor_liste.append({
                    "cikis": c_kod,
                    "varis": v_kod,
                    "cikis_ad": EYALET_ISIMLERI.get(c_kod, c_kod),
                    "varis_ad": EYALET_ISIMLERI.get(v_kod, v_kod),
                    "cikis_lat": c_lat,
                    "cikis_lng": c_lng,
                    "varis_lat": v_lat,
                    "varis_lng": v_lng,
                    "siparis_sayisi": int(ksatir["siparis_sayisi"]),
                    "gecikme_orani": round(float(ksatir["gecikme_orani"]) * 100.0, 2),
                    "ort_mesafe_km": round(float(ksatir["ort_mesafe_km"]), 1),
                })
        aylik_koridorlar[ay_str] = ay_kor_liste

    en_yogun_12 = [e["kod"] for e in eyaletler[:12]]
    zamansal_degerler: List[List[Any]] = []
    for kod in en_yogun_12:
        satir_oranlari: List[Any] = []
        for ay_no in range(1, 13):
            alt = harita_df[(harita_df["alici_eyalet"] == kod) & (harita_df["ay"] == ay_no)]
            satir_oranlari.append(
                round(float(alt["gecikti"].mean()) * 100.0, 2) if len(alt) > 0 else None
            )
        zamansal_degerler.append(satir_oranlari)

    return {
        "eyaletler": eyaletler,
        "depo_merkezleri": depo_merkezleri,
        "koridorlar": koridorlar,
        "aylik_eyaletler": aylik_eyaletler,
        "aylik_koridorlar": aylik_koridorlar,
        "aylik_ozet": aylik_ozet,
        "zamansal_matris": {
            "eyaletler": en_yogun_12,
            "aylar": list(range(1, 13)),
            "degerler": zamansal_degerler,
        },
    }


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
    """7 tablodan 18 mühendislik özelliği türetir ve kapsamlı EDA + coğrafi/zamansal harita özetini üretir."""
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
    eksik_mesafe = int(mesafe_serisi.isna().sum())
    mesafe_serisi = mesafe_serisi.fillna(mesafe_serisi.median())

    hacim_serisi = (
        veri["product_length_cm"]
        * veri["product_height_cm"]
        * veri["product_width_cm"]
    )
    eksik_hacim = int(hacim_serisi.isna().sum())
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

    eksik_doldurulan = eksik_mesafe + eksik_hacim
    for sutun in ozellikler.columns:
        eksik_adet = int(ozellikler[sutun].isna().sum())
        if eksik_adet > 0:
            eksik_doldurulan += eksik_adet
            ozellikler[sutun] = ozellikler[sutun].fillna(ozellikler[sutun].median())

    aykiri_ozet = {}
    for s_ad, etiket in [
        ("mesafe_km", "Mesafe (km)"),
        ("urun_agirligi_g", "Ürün Ağırlığı (g)"),
        ("kargo_ucreti", "Kargo Ücreti"),
    ]:
        q1 = ozellikler[s_ad].quantile(0.25)
        q3 = ozellikler[s_ad].quantile(0.75)
        iqr = q3 - q1
        ust_sinir = q3 + 1.5 * iqr
        aykiri_ozet[etiket] = int((ozellikler[s_ad] > ust_sinir).sum())

    korelasyon_etiket = {
        "mesafe_km": "Mesafe (km)",
        "gunluk_gerekli_hiz_km": "Günlük Gerekli Hız",
        "urun_sayisi": "Ürün Sayısı",
        "toplam_fiyat": "Toplam Fiyat",
        "kargo_ucreti": "Kargo Ücreti",
        "kargo_fiyat_orani": "Kargo / Fiyat Oranı",
        "km_basina_kargo": "Km Başına Kargo",
        "urun_agirligi_g": "Ürün Ağırlığı",
        "urun_hacmi_cm3": "Ürün Hacmi",
        "desi_agirlik": "Desi Ağırlığı",
        "kargoya_verme_limiti_gun": "Hazırlık Limiti",
        "taksit_sayisi": "Taksit Sayısı",
        "kredi_karti_mi": "Kredi Kartı",
        "tahmini_teslim_gun": "Tahmini Teslim Günü",
        "onay_suresi_saat": "Onay Süresi (Saat)",
        "siparis_ayi": "Sipariş Ayı",
        "hafta_sonu": "Hafta Sonu",
        "farkli_eyalet": "Şehirler Arası",
    }
    kor_serisi = ozellikler.corrwith(y).dropna()
    en_guclu_kor = (
        kor_serisi.reindex(kor_serisi.abs().sort_values(ascending=False).index)
        .head(8)
        .round(3)
    )
    korelasyonlar = {
        korelasyon_etiket.get(k, k): float(v) for k, v in en_guclu_kor.items()
    }

    geciken_mesafe = ozellikler.loc[y == 1, "mesafe_km"]
    zamaninda_mesafe = ozellikler.loc[y == 0, "mesafe_km"]
    if len(geciken_mesafe) >= 2 and len(zamaninda_mesafe) >= 2:
        t_stat, p_val = stats.ttest_ind(
            geciken_mesafe, zamaninda_mesafe, equal_var=False
        )
        t_deger = 0.0 if np.isnan(t_stat) else round(float(t_stat), 2)
        p_deger = 1.0 if np.isnan(p_val) else float(p_val)
    else:
        t_deger, p_deger = 0.0, 1.0

    geciken_ort = round(float(geciken_mesafe.mean()), 1) if len(geciken_mesafe) else 0.0
    zamaninda_ort = (
        round(float(zamaninda_mesafe.mean()), 1) if len(zamaninda_mesafe) else 0.0
    )

    gercek_teslim_gun = (teslim - satin_alma).dt.days
    gecikme_df = pd.DataFrame({
        "ay": satin_alma.dt.month,
        "eyalet": veri["customer_state"].fillna("Bilinmiyor"),
        "gecikti": y,
        "mesafe_km": ozellikler["mesafe_km"],
        "odeme_tipi": veri["odeme_tipi"].fillna("other"),
        "gercek_teslim_gun": gercek_teslim_gun,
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

    cografi_harita = _cografi_harita_ozeti_uret(
        veri=veri,
        y=y,
        mesafe_serisi=ozellikler["mesafe_km"],
        gercek_teslim_gun=gercek_teslim_gun,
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
        "korelasyonlar": korelasyonlar,
        "veri_kalitesi": {
            "medyan_doldurulan_hucre": eksik_doldurulan,
            "aykiri_tespit": aykiri_ozet,
            "zaman_kirpma_sutunlari": "Tahmini Süre (1-120 gün), Hazırlık (1-60 gün), Onay (0-240 saat)",
        },
        "istatistik_testi": {
            "t_istatistigi": t_deger,
            "p_degeri": p_deger,
            "geciken_ort_mesafe": geciken_ort,
            "zamaninda_ort_mesafe": zamaninda_ort,
        },
        "tablo_satirlari": tablo_satirlari,
        "cografi_harita": cografi_harita,
    }

    return ozellikler, y, eda_ozet


def eda_ozetini_kaydet(eda_ozet: Dict, hedef_klasor: Path = MODELS_DIR) -> None:
    """Dashboard EDA, Harita ve Akademik sekmesi için istatistik özetini JSON olarak kaydeder."""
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