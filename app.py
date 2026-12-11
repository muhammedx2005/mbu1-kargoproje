"""KargoZeka AI — FastAPI Sunucusu, TreeSHAP, What-If ve Yedekli Groq/Grok KargoBot."""

from datetime import datetime
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request

import joblib
import pandas as pd
import uvicorn
import xgboost as xgb
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel


DATA_DIR = Path("data")
MODELS_DIR = Path("models")
WEB_DIR = Path("web")


def _env_yukle() -> None:
    """Proje kökündeki .env dosyasından API anahtarlarını ek paket gerekmeden okur."""
    env_dosya = Path(".env")
    if not env_dosya.exists():
        return
    for satir in env_dosya.read_text(encoding="utf-8").splitlines():
        temiz = satir.strip()
        if not temiz or temiz.startswith("#") or "=" not in temiz:
            continue
        anahtar, deger = temiz.split("=", 1)
        anahtar = anahtar.strip()
        deger = deger.strip().strip('"').strip("'")
        if anahtar and deger and anahtar not in os.environ:
            os.environ[anahtar] = deger


_env_yukle()

app = FastAPI(title="KargoZeka AI - Akıllı Lojistik Gecikme Tahmin Platformu")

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
    "toplam_fiyat": "Sipariş Tutarı (Birim)",
    "kargo_ucreti": "Kargo Ücreti (Birim)",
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
    """Toplu CSV analizi için şema."""

    csv_icerik: str
    esik_degeri: float = 50.0
    model_adi: str = ""


class AsistanIstegi(BaseModel):
    """KargoBot AI asistanı soru şeması."""

    mesaj: str
    son_sonuc: Optional[Dict[str, Any]] = None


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
    i_yuksek, s_yuksek = hedefe_en_yakin_sec(75.0, kullanilan)
    kullanilan.add(i_yuksek)
    i_orta, s_orta = hedefe_en_yakin_sec(40.0, kullanilan)
    kullanilan.add(i_orta)
    i_normal, s_normal = hedefe_en_yakin_sec(12.0, kullanilan)
    kullanilan.add(i_normal)

    senaryolar = {"yuksek": s_yuksek, "orta": s_orta, "normal": s_normal}

    hedefler_20 = [
        82.0, 76.0, 70.0, 65.0, 60.0, 54.0,
        46.0, 42.0, 39.0, 36.0, 34.0, 32.0,
        26.0, 22.0, 18.0, 15.0, 12.0, 9.0, 7.0, 5.0,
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


def _shap_etki_hesapla(
    secili_model: Any,
    girdi: Dict[str, float],
    gercek_olasilik: float,
) -> tuple[str, List[Dict[str, Any]]]:
    """XGBoost modelleri için resmi TreeSHAP, diğer modeller için yerel etki analizi hesaplar."""
    sutunlar = metrik_raporu["ozellik_sutunlari"]
    istatistikler = metrik_raporu.get("ozellik_istatistikleri", {})

    if hasattr(secili_model, "get_booster"):
        df_tek = pd.DataFrame([girdi], columns=sutunlar)
        booster = secili_model.get_booster()
        dmat = (
            xgb.DMatrix(df_tek)
            if booster.feature_names
            else xgb.DMatrix(df_tek.to_numpy(dtype=float))
        )

        contribs = booster.predict(dmat, pred_contribs=True)[0]
        shap_degerleri = contribs[:-1]
        baz_log_odds = float(contribs[-1])
        baz_olas = 1.0 / (1.0 + math.exp(-baz_log_odds))

        etkenler: List[Dict[str, Any]] = []
        for sutun, sv in zip(sutunlar, shap_degerleri):
            sv_f = float(sv)
            tekil_olas = 1.0 / (1.0 + math.exp(-(baz_log_odds + sv_f)))
            etki_puan = round((tekil_olas - baz_olas) * 100.0, 1)
            temiz_ad = OZELLIK_ETIKETLERI.get(sutun, sutun)
            etkenler.append({
                "ozellik": f"{temiz_ad} (SHAP: {sv_f:+.3f})",
                "temiz_ad": temiz_ad,
                "deger": round(float(girdi[sutun]), 2),
                "etki": etki_puan,
                "shap": round(sv_f, 3),
            })

        etkenler.sort(key=lambda x: abs(x["etki"]), reverse=True)
        return "Resmi TreeSHAP Katkı Analizi", etkenler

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

    etkenler = []
    for sutun, baz_olas in zip(incelenen_sutunlar, baz_olasiliklar):
        etki = round(float(gercek_olasilik - baz_olas), 1)
        temiz_ad = OZELLIK_ETIKETLERI.get(sutun, sutun)
        etkenler.append({
            "ozellik": temiz_ad,
            "temiz_ad": temiz_ad,
            "deger": round(float(girdi[sutun]), 2),
            "etki": etki,
        })

    etkenler.sort(key=lambda x: abs(x["etki"]), reverse=True)
    return "Özellik Etki Analizi", etkenler


def _what_if_onerileri_uret(
    secili_model: Any,
    ham_sozluk: Dict[str, Any],
    mevcut_olasilik: float,
) -> List[Dict[str, Any]]:
    """Mevcut modelle 4 somut operasyon hamlesini anlık simüle edip risk düşüşünü hesaplar."""
    sutunlar = metrik_raporu["ozellik_sutunlari"]
    yeni_gun = min(int(ham_sozluk["tahmini_teslim_gun"]) + 6, 45)
    yakin_mesafe = min(float(ham_sozluk["mesafe_km"]), 150.0)

    senaryolar = [
        (
            f"Tahmini teslimat sözünü {yeni_gun} güne esnetmek (+6 gün)",
            {"tahmini_teslim_gun": yeni_gun},
        ),
        (
            "Ödeme onay süresini 1 saate çekmek (anında kredi kartı onayı)",
            {"onay_suresi_saat": 1.0, "kredi_karti_mi": 1},
        ),
        (
            "Satıcı kargo hazırlık limitini 2 güne indirmek",
            {"kargoya_verme_limiti_gun": 2.0},
        ),
        (
            "Bölgesel yerel depodan şehir içi (150 km) sevk etmek",
            {"farkli_eyalet": 0, "mesafe_km": yakin_mesafe},
        ),
    ]

    hazir_satirlar = [_girdi_hazirla({**ham_sozluk, **deg}) for _, deg in senaryolar]
    df_sim = pd.DataFrame(hazir_satirlar, columns=sutunlar)
    yeni_olasiliklar = [round(float(p) * 100.0, 1) for p in secili_model.predict_proba(df_sim)[:, 1]]

    oneriler: List[Dict[str, Any]] = []
    for (aciklama, degisiklik), yeni_olas in zip(senaryolar, yeni_olasiliklar):
        kazanc = round(mevcut_olasilik - yeni_olas, 1)
        if kazanc >= 1.5:
            oneriler.append({
                "aksiyon": aciklama,
                "yeni_olasilik": yeni_olas,
                "kazanc": kazanc,
                "degisiklikler": degisiklik,
            })

    oneriler.sort(key=lambda x: x["kazanc"], reverse=True)
    return oneriler[:3]


def _ai_rapor_uret(
    model_adi: str,
    olasilik: float,
    seviye: str,
    etkenler: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Yapılandırılmış Türkçe karar raporu ve akıcı sesli özet üretir."""
    artiran_ham = [e for e in etkenler if e["etki"] > 0.5][:3]
    azaltan_ham = [e for e in etkenler if e["etki"] < -0.5][:3]

    artiranlar = [f"{e['temiz_ad']}: +{e['etki']} puan" for e in artiran_ham]
    azaltanlar = [f"{e['temiz_ad']}: {e['etki']} puan" for e in azaltan_ham]

    if seviye == "YÜKSEK RİSK":
        aksiyon = "Depo çıkış önceliği verin, ekspres taşıma hattına alın ve müşteriye proaktif teslimat bilgisi iletin."
    elif seviye == "ORTA RİSK":
        aksiyon = "Paketleme ve aktarma merkezi geçişlerini yakından izleyin, gerekirse alternatif rota hazırlayın."
    else:
        aksiyon = "Standart sevkiyat planıyla güvenle devam edebilirsiniz, ek müdahale gerekmiyor."

    ozet = f"{model_adi} modeli bu sipariş için %{olasilik} gecikme olasılığı ile '{seviye}' kararı verdi."

    ses_parcalari = [f"Analiz tamamlandı. Gecikme riski yüzde {olasilik}, karar {seviye.lower()}."]
    if artiran_ham:
        ses_parcalari.append(f"Riski en çok artıran etken {artiran_ham[0]['temiz_ad']}.")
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

def _llm_api_yaniti_dene(mesaj: str, son_sonuc: Optional[Dict[str, Any]]) -> Optional[str]:
    """GROQ_API_KEY veya GROK_API_KEY tanımlıysa aktif modeli otomatik bulup canlı yanıt alır."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    grok_key = os.getenv("GROK_API_KEY", "").strip() or os.getenv("XAI_API_KEY", "").strip()

    if groq_key:
        url = "https://api.groq.com/openai/v1/chat/completions"
        api_key = groq_key
        onbellek_model = getattr(_llm_api_yaniti_dene, "aktif_model", None)
        if onbellek_model:
            model_adaylari = [onbellek_model]
        else:
            model_adaylari = []
            try:
                m_istek = urllib.request.Request(
                    "https://api.groq.com/openai/v1/models",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "User-Agent": "Mozilla/5.0",
                    },
                    method="GET",
                )
                with urllib.request.urlopen(m_istek, timeout=6) as m_yanit:
                    m_veri = json.loads(m_yanit.read().decode("utf-8"))
                yasakli = ("whisper", "tts", "guard", "playai", "orpheus", "embed", "audio", "safeguard", "allam")
                adaylar = [
                    m["id"]
                    for m in m_veri.get("data", [])
                    if m.get("id") and not any(y in m["id"].lower() for y in yasakli)
                ]
                adaylar.sort(
                    key=lambda mid: (
                        0 if "llama" in mid.lower() else 1 if "qwen" in mid.lower() else 2 if "gpt" in mid.lower() else 3 if "gemma" in mid.lower() else 4,
                        0 if any(k in mid.lower() for k in ("70b", "versatile", "instant", "instruct")) else 1,
                        mid,
                    )
                )
                model_adaylari = adaylar[:5]
            except Exception as exc:
                print(f"[KargoBot] Model listesi alınamadı: {exc}")
                model_adaylari = ["llama-3.1-8b-instant"]
    elif grok_key:
        url = "https://api.x.ai/v1/chat/completions"
        api_key = grok_key
        model_adaylari = ["grok-2-latest"]
    else:
        return None

    sampiyon = metrik_raporu["en_iyi_model"]
    sm = metrik_raporu["modeller"][sampiyon]
    baglam = (
        f"Sen KargoZeka AI platformunun Türkçe lojistik asistanı KargoBot'sun. Kısa, net ve teknik olarak doğru cevap ver. "
        f"Veri seti: 7 ilişkisel Olist CSV, {eda_ozeti['toplam_siparis']} sipariş, 18 özellik, gerçek gecikme oranı %{eda_ozeti['gecikme_orani']}. "
        f"Şampiyon model: {sampiyon} (ROC-AUC: %{round(sm['roc_auc']*100,1)}, Recall: %{round(sm['recall']*100,1)}, "
        f"Precision: %{round(sm['precision']*100,1)}, F1: %{round(sm['f1_score']*100,1)}). "
    )
    if son_sonuc:
        ilk3 = ", ".join(f"{e['temiz_ad']} ({e['etki']:+.1f} puan)" for e in son_sonuc.get("etkenler", [])[:3])
        baglam += (
            f"Kullanıcının ekrandaki son tahmini: Model={son_sonuc['model_adi']}, "
            f"Olasılık=%{son_sonuc['gecikme_olasiligi']}, Karar={son_sonuc['risk_seviyesi']}, "
            f"En etkili SHAP özellikleri: {ilk3}."
        )

    for model_id in model_adaylari:
        govde = json.dumps({
            "model": model_id,
            "messages": [
                {"role": "system", "content": baglam},
                {"role": "user", "content": mesaj},
            ],
            "temperature": 0.4,
            "max_tokens": 280,
        }).encode("utf-8")

        istek = urllib.request.Request(
            url,
            data=govde,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "Mozilla/5.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(istek, timeout=8) as yanit:
                veri = json.loads(yanit.read().decode("utf-8"))
                cevap = veri["choices"][0]["message"]["content"].strip()
                if groq_key and getattr(_llm_api_yaniti_dene, "aktif_model", None) != model_id:
                    setattr(_llm_api_yaniti_dene, "aktif_model", model_id)
                    print(f"[KargoBot] Canlı Groq modeli bağlandı: {model_id}")
                return cevap
        except Exception as exc:
            print(f"[KargoBot] {model_id} denemesi başarısız: {exc}")
            continue

    return None

def _yerel_asistan_yaniti_uret(mesaj: str, son_sonuc: Optional[Dict[str, Any]]) -> str:
    """API yoksa veya internet kesilirse yerel verilerle kesin çalışan yedek asistan."""
    m = mesaj.lower().strip()
    sampiyon = metrik_raporu["en_iyi_model"]
    sampiyon_m = metrik_raporu["modeller"][sampiyon]
    std_xgb = metrik_raporu["modeller"].get("XGBoost (Standart)", {})

    if any(k in m for k in ["merhaba", "selam", "kimsin", "ne yaparsın", "naber"]):
        return (
            "Merhaba! Ben KargoBot. Ekranda analiz ettiğin kargonun neden riskli çıktığını, "
            "SHAP etkenlerini, riski düşürme yollarını ve 5 modelin başarı skorlarını gerçek verilerle özetleyebilirim."
        )

    if any(k in m for k in ["neden", "sebep", "niye", "riskli", "etken", "açıkla", "acikla"]):
        if not son_sonuc:
            return (
                "Henüz Canlı Tahmin sekmesinde bir sipariş analiz edilmedi. "
                "Önce '2. Canlı Tahmin & SHAP' sekmesinden bir örnek seçip analiz butonuna bas, "
                "ardından bana tekrar sor; SHAP değerleriyle tek tek açıklayayım."
            )
        artiran = son_sonuc.get("ai_rapor", {}).get("artiranlar", [])
        azaltan = son_sonuc.get("ai_rapor", {}).get("azaltanlar", [])
        art_metin = ", ".join(artiran) if artiran else "belirgin bir risk artırıcı etken yok"
        aza_metin = ", ".join(azaltan) if azaltan else "belirgin bir risk azaltıcı etken yok"
        return (
            f"Son analizde {son_sonuc['model_adi']} modeli %{son_sonuc['gecikme_olasiligi']} olasılıkla "
            f"{son_sonuc['risk_seviyesi']} kararı verdi. Riski en çok artıranlar: {art_metin}. "
            f"Riski aşağı çekenler: {aza_metin}."
        )

    if any(k in m for k in ["düşür", "dusur", "öneri", "oneri", "çözüm", "cozum", "ne yapmalı", "what-if", "azalt"]):
        if not son_sonuc:
            return (
                "Kargo riskini düşürmek için en etkili 3 hamle: teslimat sözünü gerçekçi tutmak, "
                "ödeme onay süresini kısaltmak ve mümkünse aynı bölgedeki depodan sevk etmektir."
            )
        oneriler = son_sonuc.get("what_if", [])
        if not oneriler:
            return (
                f"Bu sipariş zaten %{son_sonuc['gecikme_olasiligi']} ile düşük riskli görünüyor; "
                "ekstra operasyonel müdahaleye gerek yok."
            )
        satirlar = [
            f"- {o['aksiyon']} -> riski %{o['kazanc']} puan düşürüp %{o['yeni_olasilik']} seviyesine indirir."
            for o in oneriler
        ]
        return "Bu sipariş için modelle simüle ettiğim en etkili iyileştirmeler:\n" + "\n".join(satirlar)

    if any(k in m for k in ["shap", "ağaç", "xai", "açıklanabilir"]):
        if son_sonuc and son_sonuc.get("etkenler"):
            ilk3 = son_sonuc["etkenler"][:3]
            liste = ", ".join(f"{e['temiz_ad']} ({e['etki']:+.1f} puan)" for e in ilk3)
            return (
                f"TreeSHAP, her özelliğin bu siparişin tahminine matematiksel katkısını hesaplar. "
                f"Şu anki siparişte kararı en çok belirleyen 3 özellik: {liste}."
            )
        return (
            "TreeSHAP, XGBoost karar ağaçlarının her bir özellik için olasılığı kaç puan yukarı "
            "veya aşağı çektiğini hesaplayan resmi açıklanabilir yapay zeka yöntemidir."
        )

    if any(k in m for k in ["en iyi", "şampiyon", "sampiyon", "model", "ceza", "recall", "auc", "hangi"]):
        std_rec = round(std_xgb.get("recall", 0.029) * 100, 1)
        return (
            f"Şampiyon modelimiz {sampiyon}. Hiperparametre optimizasyonuyla Test ROC-AUC skoru %{round(sampiyon_m['roc_auc']*100, 1)}, "
            f"5-Fold CV ortalaması %{round(sampiyon_m['cv_auc_mean']*100, 1)}. "
            f"Standart XGBoost gecikmelerin sadece %{std_rec}'unu yakalarken, dengeli gecikme cezası ile "
            f"Recall %{round(sampiyon_m['recall']*100, 1)} ve F1 %{round(sampiyon_m['f1_score']*100, 1)} seviyesine çıktı."
        )

    if any(k in m for k in ["veri", "tablo", "csv", "olist", "kaç sipariş", "özet", "ozet"]):
        return (
            f"Sistemde 7 gerçek ilişkisel Olist CSV tablosu ortak anahtarlarla birleştirildi. "
            f"Toplam {eda_ozeti['toplam_siparis']:,} gerçek sipariş ve 18 mühendislik özelliği var. "
            f"Gerçek gecikme oranı %{eda_ozeti['gecikme_orani']}."
        )

    return (
        "Şu konularda yardımcı olabilirim: 'Bu sipariş neden riskli?', 'Riski nasıl düşürürüm?', "
        "'En iyi model hangisi?', 'SHAP ne söylüyor?' veya 'Veri setini özetle'."
    )


@app.get("/", response_class=HTMLResponse)
def ana_sayfa() -> str:
    """Varsayılan Karanlık Mod, Ayarlar menüsü ve KargoBot asistanlı paneli döndürür."""
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/metrikler")
def metrikleri_getir() -> Dict[str, Any]:
    """Model metriklerini, 5-Fold CV sonuçlarını ve ROC eğrilerini döner."""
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


@app.post("/api/asistan")
def asistana_sor(istek: AsistanIstegi) -> Dict[str, str]:
    """Önce canlı Groq/Grok API'yi dener, anahtar yoksa veya hata olursa yerel KargoBot'a düşer."""
    canli_cevap = _llm_api_yaniti_dene(istek.mesaj, istek.son_sonuc)
    if canli_cevap:
        return {"cevap": canli_cevap}
    return {"cevap": _yerel_asistan_yaniti_uret(istek.mesaj, istek.son_sonuc)}


@app.post("/api/tahmin")
def tahmin_yap(veri: SiparisVerisi) -> Dict[str, Any]:
    """Tek bir sipariş için 5 modeli kıyaslar, TreeSHAP ve What-If reçetesini üretir."""
    secili_ad, secili_model = _aktif_model_al(veri.model_adi)
    sutunlar = metrik_raporu["ozellik_sutunlari"]
    ham_sozluk = veri.model_dump()
    girdi = _girdi_hazirla(ham_sozluk)

    df_girdi = pd.DataFrame([girdi], columns=sutunlar)
    olasilik = round(float(secili_model.predict_proba(df_girdi)[0][1]) * 100.0, 1)
    seviye = _risk_karari_ver(olasilik, veri.esik_degeri)

    xai_yontem, etkenler = _shap_etki_hesapla(secili_model, girdi, olasilik)
    what_if = _what_if_onerileri_uret(secili_model, ham_sozluk, olasilik)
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
        "tahmini_teslim_gun": veri.tahmini_teslim_gun,
        "bolge": "Şehirler Arası" if veri.farkli_eyalet == 1 else "Şehir İçi",
        "gecikme_olasiligi": olasilik,
        "risk_seviyesi": seviye,
    })

    return {
        "model_adi": secili_ad,
        "gecikme_olasiligi": olasilik,
        "risk_seviyesi": seviye,
        "girdi_ozet": {
            "mesafe_km": veri.mesafe_km,
            "tahmini_teslim_gun": veri.tahmini_teslim_gun,
            "bolge": "Şehirler Arası" if veri.farkli_eyalet == 1 else "Şehir İçi",
            "toplam_fiyat": veri.toplam_fiyat,
            "kargo_ucreti": veri.kargo_ucreti,
            "urun_agirligi_g": veri.urun_agirligi_g,
            "gunluk_hiz": round(girdi["gunluk_gerekli_hiz_km"], 1),
            "desi": round(girdi["desi_agirlik"], 2),
        },
        "ai_rapor": ai_rapor,
        "what_if": what_if,
        "tum_model_kiyas": tum_kiyas,
        "esik_degeri": veri.esik_degeri,
        "xai_yontem": xai_yontem,
        "etkenler": etkenler,
    }


@app.post("/api/toplu-tahmin")
def toplu_tahmin_yap(istek: TopluCsvIstegi) -> Dict[str, Any]:
    """Toplu CSV siparişlerini seçili model ve eşik değeriyle analiz eder."""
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