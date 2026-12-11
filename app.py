"""KargoZeka AI - Çok Modelli, Açıklanabilir ve Akademik Lojistik Risk Platformu."""

from datetime import datetime
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel


DATA_DIR = Path("data")
MODELS_DIR = Path("models")
WEB_DIR = Path("web")

app = FastAPI(title="KargoZeka AI - Lojistik Gecikme Tahmin Platformu")

tum_modeller: Dict[str, Any] = joblib.load(MODELS_DIR / "tum_modeller.pkl")
with open(MODELS_DIR / "metrikler.json", "r", encoding="utf-8") as f:
    metrik_raporu: Dict[str, Any] = json.load(f)
with open(MODELS_DIR / "eda_ozet.json", "r", encoding="utf-8") as f:
    eda_ozeti: Dict[str, Any] = json.load(f)

varsayilan_model_adi: str = metrik_raporu["en_iyi_model"]
tahmin_gecmisi: List[Dict[str, Any]] = []

OZELLIK_ETIKETLERI: Dict[str, str] = {
    "mesafe_km": "Alıcı-Satıcı Mesafesi (km)",
    "gunluk_gerekli_hiz_km": "Günlük Gerekli Hız (km/gün)",
    "urun_sayisi": "Siparişteki Ürün Sayısı",
    "toplam_fiyat": "Sipariş Tutarı (BRL)",
    "kargo_ucreti": "Kargo Ücreti (BRL)",
    "kargo_fiyat_orani": "Kargo / Fiyat Oranı",
    "km_basina_kargo": "Km Başına Kargo Maliyeti",
    "urun_agirligi_g": "Ürün Ağırlığı (g)",
    "urun_hacmi_cm3": "Ürün Hacmi (cm³)",
    "desi_agirlik": "Lojistik Desi Ağırlığı",
    "kargoya_verme_limiti_gun": "Satıcı Kargo Hazırlık Limiti (Gün)",
    "taksit_sayisi": "Taksit Sayısı",
    "kredi_karti_mi": "Ödeme Türü (Kredi Kartı)",
    "tahmini_teslim_gun": "Tahmini Teslim Süresi (Gün)",
    "onay_suresi_saat": "Ödeme Onay Süresi (Saat)",
    "siparis_ayi": "Sipariş Ayı",
    "hafta_sonu": "Hafta Sonu Siparişi",
    "farkli_eyalet": "Şehirler Arası Gönderim",
}


class SiparisVerisi(BaseModel):
    """Canlı tahmin formu şeması (14 ana girdi + 4 otomatik türetilen özellik)."""

    mesafe_km: float
    urun_sayisi: int
    toplam_fiyat: float
    kargo_ucreti: float
    urun_agirligi_g: float
    urun_hacmi_cm3: float
    kargoya_verme_limiti_gun: float = 5.0
    taksit_sayisi: int
    kredi_karti_mi: int = 1
    tahmini_teslim_gun: int
    onay_suresi_saat: float
    siparis_ayi: int
    hafta_sonu: int
    farkli_eyalet: int
    esik_degeri: float = 50.0
    model_adi: str = ""


class TopluCsvIstegi(BaseModel):
    """Toplu CSV analizi için metin taşıyıcı şema."""

    csv_icerik: str
    esik_degeri: float = 50.0
    model_adi: str = ""


def _aktif_model_al(model_adi: str) -> tuple[str, Any]:
    """İstenen modeli veya varsayılan şampiyon modeli döndürür."""
    if model_adi and model_adi in tum_modeller:
        return model_adi, tum_modeller[model_adi]
    return varsayilan_model_adi, tum_modeller[varsayilan_model_adi]


def _girdi_hazirla(veri_sozluk: Dict[str, Any]) -> Dict[str, float]:
    """4 fiziksel/lojistik türetilmiş sütunu hesaplar ve 18 sütunu sıraya dizer."""
    sutunlar = metrik_raporu["ozellik_sutunlari"]
    toplam_fiyat = max(float(veri_sozluk.get("toplam_fiyat", 100.0)), 1.0)
    kargo_ucreti = float(veri_sozluk.get("kargo_ucreti", 20.0))
    mesafe_km = max(float(veri_sozluk.get("mesafe_km", 500.0)), 1.0)
    tahmini_gun = max(float(veri_sozluk.get("tahmini_teslim_gun", 15.0)), 1.0)
    hacim_cm3 = max(float(veri_sozluk.get("urun_hacmi_cm3", 8000.0)), 100.0)

    zengin = dict(veri_sozluk)
    zengin["kargo_fiyat_orani"] = kargo_ucreti / toplam_fiyat
    zengin["km_basina_kargo"] = kargo_ucreti / mesafe_km
    zengin["gunluk_gerekli_hiz_km"] = mesafe_km / tahmini_gun
    zengin["desi_agirlik"] = hacim_cm3 / 3000.0

    istatistikler = metrik_raporu.get("ozellik_istatistikleri", {})
    hazir: Dict[str, float] = {}
    for sutun in sutunlar:
        varsayilan = istatistikler.get(sutun, {}).get("mean", 0.0)
        hazir[sutun] = float(zengin.get(sutun, varsayilan))
    return hazir


def _gercek_senaryolari_ve_20_ornek_csv_olustur() -> tuple[Dict[str, Dict[str, Any]], str]:
    """Şampiyon model üzerinde doğrulanmış 3 senaryo ve 20 siparişlik örnek CSV üretir."""
    _, sampiyon = _aktif_model_al(varsayilan_model_adi)
    sutunlar = metrik_raporu["ozellik_sutunlari"]
    adaylar: List[Dict[str, Any]] = []

    for ay in [2, 3, 5, 6, 8, 11, 12]:
        for mesafe in [80, 350, 850, 1500, 2400]:
            for tahmini_gun in [9, 13, 17, 25]:
                for farkli_eyalet in [0, 1]:
                    for onay_saat in [1, 12, 36]:
                        adaylar.append({
                            "mesafe_km": mesafe,
                            "urun_sayisi": 1 if mesafe < 1000 else 2,
                            "toplam_fiyat": 120.0 if mesafe < 1000 else 360.0,
                            "kargo_ucreti": round(12.0 + mesafe * 0.03, 1),
                            "urun_agirligi_g": 650 if mesafe < 1000 else 4200,
                            "urun_hacmi_cm3": 3200 if mesafe < 1000 else 21000,
                            "kargoya_verme_limiti_gun": 4 if tahmini_gun <= 13 else 7,
                            "taksit_sayisi": 1 if mesafe < 1000 else 6,
                            "kredi_karti_mi": 1 if onay_saat <= 12 else 0,
                            "tahmini_teslim_gun": tahmini_gun,
                            "onay_suresi_saat": onay_saat,
                            "siparis_ayi": ay,
                            "hafta_sonu": 1 if onay_saat >= 24 else 0,
                            "farkli_eyalet": farkli_eyalet,
                        })

    hazir = [_girdi_hazirla(a) for a in adaylar]
    df_aday = pd.DataFrame(hazir, columns=sutunlar)
    olasiliklar = [round(float(p) * 100.0, 1) for p in sampiyon.predict_proba(df_aday)[:, 1]]

    def hedefe_en_yakin_sec(hedef: float, haric: set[int]) -> tuple[int, Dict[str, Any]]:
        en_iyi_idx = min(
            (i for i in range(len(olasiliklar)) if i not in haric),
            key=lambda i: abs(olasiliklar[i] - hedef),
        )
        return en_iyi_idx, adaylar[en_iyi_idx]

    kullanilan: set[int] = set()
    i_yuksek, s_yuksek = hedefe_en_yakin_sec(82.0, kullanilan)
    kullanilan.add(i_yuksek)
    i_orta, s_orta = hedefe_en_yakin_sec(41.0, kullanilan)
    kullanilan.add(i_orta)
    i_normal, s_normal = hedefe_en_yakin_sec(12.0, kullanilan)
    kullanilan.add(i_normal)

    senaryolar = {"yuksek": s_yuksek, "orta": s_orta, "normal": s_normal}

    hedefler_20 = [
        88.0, 82.0, 76.0, 71.0, 65.0, 58.0,
        47.0, 44.0, 41.0, 39.0, 36.0, 34.0,
        28.0, 24.0, 20.0, 17.0, 14.0, 11.0, 9.0, 6.0,
    ]
    csv_satirlari: List[Dict[str, Any]] = []
    csv_kullanilan: set[int] = set()
    for no, hedef in enumerate(hedefler_20, start=1001):
        idx, secilen = hedefe_en_yakin_sec(hedef, csv_kullanilan)
        csv_kullanilan.add(idx)
        csv_satirlari.append({"siparis_no": f"SIP-{no}", **secilen})

    df_ornek = pd.DataFrame(csv_satirlari)
    csv_metin = df_ornek.to_csv(index=False)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "ornek_siparisler.csv").write_text(csv_metin, encoding="utf-8")

    return senaryolar, csv_metin


DOGRULANMIS_SENARYOLAR, ORNEK_CSV_METNI = _gercek_senaryolari_ve_20_ornek_csv_olustur()


def _aciklanabilir_ai_hesapla(
    secili_model: Any,
    girdi: Dict[str, float],
    gercek_olasilik: float,
) -> List[Dict[str, Any]]:
    """18 özelliğin tamamı için gerçek model olasılık etkisini hesaplar."""
    sutunlar = metrik_raporu["ozellik_sutunlari"]
    istatistikler = metrik_raporu.get("ozellik_istatistikleri", {})

    degistirilmis_satirlar: List[Dict[str, float]] = []
    incelenen_sutunlar: List[str] = []

    for sutun in sutunlar:
        if sutun not in istatistikler:
            continue
        kopya = dict(girdi)
        kopya[sutun] = istatistikler[sutun]["mean"]
        degistirilmis_satirlar.append(kopya)
        incelenen_sutunlar.append(sutun)

    df_test = pd.DataFrame(degistirilmis_satirlar, columns=sutunlar)
    baz_olasiliklar = [float(p) * 100.0 for p in secili_model.predict_proba(df_test)[:, 1]]

    etkenler: List[Dict[str, Any]] = []
    for sutun, baz_olas in zip(incelenen_sutunlar, baz_olasiliklar):
        etki = round(float(gercek_olasilik - baz_olas), 1)
        etkenler.append({
            "ozellik": OZELLIK_ETIKETLERI.get(sutun, sutun),
            "deger": round(float(girdi[sutun]), 2),
            "ortalama": round(float(istatistikler[sutun]["mean"]), 2),
            "etki": etki,
        })

    etkenler.sort(key=lambda x: abs(x["etki"]), reverse=True)
    return etkenler


def _ai_rapor_uret(
    model_adi: str,
    olasilik: float,
    seviye: str,
    etkenler: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Yapılandırılmış Türkçe karar raporu ve akıcı sesli okuma metni üretir."""
    artiran_ham = [e for e in etkenler if e["etki"] > 0.5][:3]
    azaltan_ham = [e for e in etkenler if e["etki"] < -0.5][:3]

    artiranlar = [f"{e['ozellik']}: +{e['etki']} puan (Değer: {e['deger']})" for e in artiran_ham]
    azaltanlar = [f"{e['ozellik']}: {e['etki']} puan (Değer: {e['deger']})" for e in azaltan_ham]

    if seviye == "YÜKSEK RİSK":
        aksiyon = "Depo çıkış önceliği verin, ekspres taşıma hattına alın ve müşteriye proaktif teslimat bilgisi iletin."
    elif seviye == "ORTA RİSK":
        aksiyon = "Paketleme ve aktarma merkezi geçişlerini yakından izleyin, gerekirse alternatif rota hazırlayın."
    else:
        aksiyon = "Standart sevkiyat planıyla güvenle devam edebilirsiniz, ek müdahale gerekmiyor."

    ozet = f"{model_adi} bu sipariş için %{olasilik} gecikme olasılığı hesapladı ve '{seviye}' kararı verdi."

    ses_parcalari = [f"Analiz tamamlandı. Gecikme olasılığı yüzde {olasilik} olarak hesaplandı ve sonuç {seviye.lower()}."]
    if artiran_ham:
        ses_parcalari.append(f"Riski en çok artıran etken {artiran_ham[0]['ozellik']}.")
    if azaltan_ham:
        ses_parcalari.append(f"Riski en çok düşüren etken {azaltan_ham[0]['ozellik']}.")
    ses_parcalari.append(aksiyon)

    return {
        "ozet": ozet,
        "artiranlar": artiranlar,
        "azaltanlar": azaltanlar,
        "aksiyon": aksiyon,
        "ses_metni": " ".join(ses_parcalari),
    }


def _risk_karari_ver(olasilik: float, esik: float) -> str:
    """Olasılık ve eşik değerine göre risk sınıfı döner."""
    if olasilik >= esik:
        return "YÜKSEK RİSK"
    if olasilik >= esik * 0.65:
        return "ORTA RİSK"
    return "ZAMANINDA"


@app.get("/", response_class=HTMLResponse)
def ana_sayfa() -> str:
    """6 sekmeli üst menülü kontrol panelini döndürür."""
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/metrikler")
def metrikleri_getir() -> Dict[str, Any]:
    """Model metriklerini, ROC/Eşik eğrilerini ve Türkçe özellik etiketlerini döner."""
    yanit = dict(metrik_raporu)
    yanit["ozellik_etiketleri"] = OZELLIK_ETIKETLERI
    return yanit


@app.get("/api/eda")
def eda_getir() -> Dict[str, Any]:
    """7 gerçek tablodan çıkarılan EDA özetini döner."""
    return eda_ozeti


@app.get("/api/senaryolar")
def senaryolari_getir() -> Dict[str, Dict[str, Any]]:
    """Gerçek model üzerinde doğrulanmış Yüksek / Orta / Normal senaryoları döner."""
    return DOGRULANMIS_SENARYOLAR


@app.get("/api/gecmis")
def gecmisi_getir() -> List[Dict[str, Any]]:
    """Oturum boyunca yapılan canlı tahminlerin geçmişini döner."""
    return list(reversed(tahmin_gecmisi[-50:]))


@app.delete("/api/gecmis")
def gecmisi_temizle() -> Dict[str, str]:
    """Oturumdaki tahmin geçmişini temizler."""
    tahmin_gecmisi.clear()
    return {"durum": "temizlendi"}


@app.post("/api/tahmin")
def tahmin_yap(veri: SiparisVerisi) -> Dict[str, Any]:
    """Seçili modelle + 5 modelin anlık kıyaslamasıyla tahmin ve 18 özelliklik XAI üretir."""
    secili_ad, secili_model = _aktif_model_al(veri.model_adi)
    sutunlar = metrik_raporu["ozellik_sutunlari"]
    girdi = _girdi_hazirla(veri.model_dump())

    df_girdi = pd.DataFrame([girdi], columns=sutunlar)
    olasilik = round(float(secili_model.predict_proba(df_girdi)[0][1]) * 100.0, 1)
    seviye = _risk_karari_ver(olasilik, veri.esik_degeri)
    etkenler = _aciklanabilir_ai_hesapla(secili_model, girdi, olasilik)
    ai_rapor = _ai_rapor_uret(secili_ad, olasilik, seviye, etkenler)

    tum_kiyas = [
        {
            "model": ad,
            "olasilik": round(float(m.predict_proba(df_girdi)[0][1]) * 100.0, 1),
            "secili": ad == secili_ad,
        }
        for ad, m in tum_modeller.items()
    ]

    tahmin_gecmisi.append({
        "zaman": datetime.now().strftime("%H:%M:%S"),
        "model": secili_ad,
        "mesafe_km": veri.mesafe_km,
        "toplam_fiyat": veri.toplam_fiyat,
        "tahmini_teslim_gun": veri.tahmini_teslim_gun,
        "bolge": "Şehirler Arası" if veri.farkli_eyalet == 1 else "Şehir İçi",
        "gecikme_olasiligi": olasilik,
        "risk_seviyesi": seviye,
    })

    return {
        "model_adi": secili_ad,
        "gecikme_olasiligi": olasilik,
        "risk_seviyesi": seviye,
        "ai_rapor": ai_rapor,
        "tum_model_kiyas": tum_kiyas,
        "esik_degeri": veri.esik_degeri,
        "etkenler": etkenler,
    }


@app.post("/api/toplu-tahmin")
def toplu_tahmin_yap(istek: TopluCsvIstegi) -> Dict[str, Any]:
    """Yüklenen veya hazır CSV verisini seçili model ve eşik değeriyle toplu analiz eder."""
    secili_ad, secili_model = _aktif_model_al(istek.model_adi)
    df_ham = pd.read_csv(io.StringIO(istek.csv_icerik))
    sutunlar = metrik_raporu["ozellik_sutunlari"]

    hazir_satirlar = [_girdi_hazirla(satir) for satir in df_ham.to_dict(orient="records")]
    df_model = pd.DataFrame(hazir_satirlar, columns=sutunlar)

    olasiliklar = [round(float(p) * 100.0, 1) for p in secili_model.predict_proba(df_model)[:, 1]]

    sonuclar: List[Dict[str, Any]] = []
    yuksek_sayisi = 0
    orta_sayisi = 0
    guvenli_sayisi = 0

    for idx, olas in enumerate(olasiliklar):
        seviye = _risk_karari_ver(olas, istek.esik_degeri)
        if seviye == "YÜKSEK RİSK":
            yuksek_sayisi += 1
        elif seviye == "ORTA RİSK":
            orta_sayisi += 1
        else:
            guvenli_sayisi += 1

        satir = df_ham.iloc[idx].to_dict()
        satir["gecikme_olasiligi_%"] = olas
        satir["risk_seviyesi"] = seviye
        sonuclar.append(satir)

    df_cikti = pd.DataFrame(sonuclar)
    ort_olas = round(sum(olasiliklar) / len(olasiliklar), 1) if olasiliklar else 0.0

    return {
        "model_adi": secili_ad,
        "esik_degeri": istek.esik_degeri,
        "ozet": {
            "toplam": len(sonuclar),
            "yuksek_risk": yuksek_sayisi,
            "orta_risk": orta_sayisi,
            "zamaninda": guvenli_sayisi,
            "ort_olasilik": ort_olas,
        },
        "onizleme": sonuclar[:100],
        "csv_cikti": df_cikti.to_csv(index=False),
    }


@app.get("/api/ornek-csv")
def ornek_csv_indir() -> Response:
    """20 siparişlik doğrulanmış örnek CSV dosyasını indirme olarak sunar."""
    return Response(
        content=ORNEK_CSV_METNI,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="ornek_siparisler.csv"'},
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)