"""Proje genelinde kullanılan yardımcı fonksiyonlar."""

import time
from functools import wraps
from typing import Callable, Any


def zamanlayici(fonksiyon: Callable) -> Callable:
    """Bir fonksiyonun çalışma süresini ölçer ve ekrana yazdırır.

    Args:
        fonksiyon: Süresi ölçülecek hedef fonksiyon.

    Returns:
        Süre ölçümü eklenmiş sarmalayıcı (wrapper) fonksiyon.
    """
    @wraps(fonksiyon)
    def sarmalayici(*args: Any, **kwargs: Any) -> Any:
        baslangic = time.perf_counter()
        sonuc = fonksiyon(*args, **kwargs)
        sure = time.perf_counter() - baslangic
        print(f"[SÜRE] {fonksiyon.__name__} -> {sure:.2f} saniye")
        return sonuc
    return sarmalayici