"""Kargo gecikme tahmini için Hiperparametre Optimizasyonlu ve 5-Fold CV'li model yöneticisi."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.utils import zamanlayici


MODELS_DIR = Path("models")


class KargoModelYoneticisi:
    """5 modeli Hiperparametre Optimizasyonu ve 5-Fold CV ile eğitir, kıyaslar ve kaydeder."""

    def __init__(self, rastgele_tohum: int = 42) -> None:
        """Başlangıç yapılarını hazırlar."""
        self.rastgele_tohum = rastgele_tohum
        self.modeller: Dict[str, Any] = {}
        self.sonuclar: Dict[str, Dict[str, Any]] = {}
        self.roc_egrileri: Dict[str, Dict[str, Any]] = {}
        self.esik_analizi: list[Dict[str, float]] = []
        self.en_iyi_model_adi: str = ""
        self.en_iyi_model: Any = None
        self.en_iyi_parametreler: Dict[str, Any] = {}
        self.ozellik_sutunlari: list[str] = []
        self.ozellik_istatistikleri: Dict[str, Dict[str, float]] = {}

    def _xgboost_optimize_et(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> XGBClassifier:
        """RandomizedSearchCV ile dengeli ceza ve en iyi XGBoost hiperparametrelerini bulur."""
        print("[OPT] XGBoost (Gecikme Cezalı) için hiperparametre optimizasyonu çalışıyor...")
        temel_xgb = XGBClassifier(
            eval_metric="logloss",
            random_state=self.rastgele_tohum,
            n_jobs=-1,
        )
        param_dagilimi = {
            "n_estimators": [200, 260, 320],
            "max_depth": [4, 5, 6, 7],
            "learning_rate": [0.03, 0.05, 0.07],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0],
            "scale_pos_weight": [4.0, 4.5, 5.0],
        }
        arama = RandomizedSearchCV(
            estimator=temel_xgb,
            param_distributions=param_dagilimi,
            n_iter=8,
            scoring="roc_auc",
            cv=3,
            random_state=self.rastgele_tohum,
            n_jobs=1,
        )
        arama.fit(X_train, y_train)
        self.en_iyi_parametreler = {
            k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
            for k, v in arama.best_params_.items()
        }
        print(f"[OPT] En iyi parametreler bulundu: {self.en_iyi_parametreler}")
        return arama.best_estimator_

    def _modelleri_olustur(self, optimize_xgb: XGBClassifier) -> Dict[str, Any]:
        """Optimize edilmiş şampiyon XGBoost ve diğer 4 algoritmayı oluşturur."""
        return {
            "XGBoost (Gecikme Cezalı)": optimize_xgb,
            "XGBoost (Standart)": XGBClassifier(
                n_estimators=220,
                max_depth=6,
                learning_rate=0.05,
                eval_metric="logloss",
                random_state=self.rastgele_tohum,
                n_jobs=-1,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=180,
                max_depth=12,
                random_state=self.rastgele_tohum,
                n_jobs=-1,
            ),
            "Logistic Regression": Pipeline([
                ("olcekleyici", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=1000,
                    random_state=self.rastgele_tohum,
                )),
            ]),
            "MLP Yapay Sinir Ağı": Pipeline([
                ("olcekleyici", StandardScaler()),
                ("model", MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=70,
                    early_stopping=True,
                    random_state=self.rastgele_tohum,
                )),
            ]),
        }

    @zamanlayici
    def egit_ve_kiyasla(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
    ) -> Tuple[str, Dict[str, Dict[str, Any]]]:
        """Şampiyonu optimize eder, 5-Fold CV ile tüm modelleri doğrular ve test setinde ölçer."""
        self.ozellik_sutunlari = list(X_train.columns)
        self.ozellik_istatistikleri = {
            sutun: {
                "mean": round(float(X_train[sutun].mean()), 4),
                "std": round(float(max(X_train[sutun].std(), 1e-6)), 4),
            }
            for sutun in self.ozellik_sutunlari
        }

        optimize_xgb = self._xgboost_optimize_et(X_train, y_train)
        self.modeller = self._modelleri_olustur(optimize_xgb)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.rastgele_tohum)

        sampiyon_olasiliklar: np.ndarray | None = None

        for ad, model in self.modeller.items():
            print(f"[CV] {ad} -> 5-Katlı Çapraz Doğrulama + Test çalışıyor...")
            cv_skorlar = cross_val_score(
                model,
                X_train,
                y_train,
                cv=skf,
                scoring="roc_auc",
                n_jobs=1,
            )

            model.fit(X_train, y_train)
            y_tahmin = model.predict(X_test)
            y_olasilik = model.predict_proba(X_test)[:, 1]

            hata_matrisi = confusion_matrix(y_test, y_tahmin).tolist()
            metrikler = {
                "accuracy": round(float(accuracy_score(y_test, y_tahmin)), 4),
                "precision": round(float(precision_score(y_test, y_tahmin, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_tahmin, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_tahmin, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_olasilik)), 4),
                "cv_auc_mean": round(float(cv_skorlar.mean()), 4),
                "cv_auc_std": round(float(cv_skorlar.std()), 4),
                "confusion_matrix": hata_matrisi,
            }
            self.sonuclar[ad] = metrikler

            fpr, tpr, _ = roc_curve(y_test, y_olasilik)
            indeksler = np.linspace(0, len(fpr) - 1, 35, dtype=int)
            self.roc_egrileri[ad] = {
                "fpr": [round(float(fpr[i]), 3) for i in indeksler],
                "tpr": [round(float(tpr[i]), 3) for i in indeksler],
                "auc": metrikler["roc_auc"],
            }

            if ad == "XGBoost (Gecikme Cezalı)":
                self.en_iyi_model_adi = ad
                self.en_iyi_model = model
                sampiyon_olasiliklar = y_olasilik

        self.esik_analizi = []
        if sampiyon_olasiliklar is not None:
            for esik in np.arange(0.15, 0.85, 0.05):
                tahmin_e = (sampiyon_olasiliklar >= esik).astype(int)
                self.esik_analizi.append({
                    "esik": int(round(esik * 100)),
                    "precision": round(float(precision_score(y_test, tahmin_e, zero_division=0)) * 100, 1),
                    "recall": round(float(recall_score(y_test, tahmin_e, zero_division=0)) * 100, 1),
                    "f1": round(float(f1_score(y_test, tahmin_e, zero_division=0)) * 100, 1),
                    "accuracy": round(float(accuracy_score(y_test, tahmin_e)) * 100, 1),
                })

        return self.en_iyi_model_adi, self.sonuclar

    def ozellik_onemlerini_getir(self) -> Dict[str, float]:
        """XGBoost (Gecikme Cezalı) modelinden özellik önem derecelerini çıkarır."""
        xgb_model = self.modeller["XGBoost (Gecikme Cezalı)"]
        onemler = xgb_model.feature_importances_
        eslesme = {
            sutun: round(float(deger), 4)
            for sutun, deger in zip(self.ozellik_sutunlari, onemler)
        }
        return dict(sorted(eslesme.items(), key=lambda x: x[1], reverse=True))

    def kaydet(self, hedef_klasor: Path = MODELS_DIR) -> None:
        """Tüm modelleri ve değerlendirme raporlarını diske kaydeder."""
        hedef_klasor.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.en_iyi_model, hedef_klasor / "en_iyi_model.pkl")
        joblib.dump(self.modeller, hedef_klasor / "tum_modeller.pkl")

        rapor = {
            "en_iyi_model": self.en_iyi_model_adi,
            "en_iyi_parametreler": self.en_iyi_parametreler,
            "mevcut_modeller": list(self.modeller.keys()),
            "ozellik_sutunlari": self.ozellik_sutunlari,
            "ozellik_istatistikleri": self.ozellik_istatistikleri,
            "modeller": self.sonuclar,
            "roc_egrileri": self.roc_egrileri,
            "esik_analizi": self.esik_analizi,
            "ozellik_onemleri": self.ozellik_onemlerini_getir(),
        }
        with open(hedef_klasor / "metrikler.json", "w", encoding="utf-8") as f:
            json.dump(rapor, f, ensure_ascii=False, indent=2)

        print(f"[MODEL] 5 model ve optimize şampiyon ({self.en_iyi_model_adi}) kaydedildi.")