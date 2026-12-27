# -*- coding: utf-8 -*-
"""
data_pipeline.py
لایه داده واقعی دو افقی (۲۰۰۶ تا امروز) برای MetalsPro Quant v10
- دریافت موازی OHLCV واقعی روزهای معاملاتی (صفر درون‌یابی خطی، صفر روز تعطیل)
- منبع اصلی: Yahoo Finance (GC=F, SI=F, HG=F, DX-Y.NYB, ^VIX, CNH=X/CNY=X) با Fallback معتبر Stooq
- سری‌های تاریخی و زنده FRED (DFII10, T10YIE, T10Y2Y) بدون نشت آینده (ffill محدود حداکثر ۵ روز)
- کش پایدار آفلاین SQLite از طریق storage_journal.py (save_ohlcv_cache / load_ohlcv_cache)
- رفع کامل خطای Basis: تغییر روزانه منحصراً بین قیمت‌های هم‌جنس آتی محاسبه می‌شود
- بهینه‌سازی نرخ زنده: اجرای موازی fast_info و gold-api (فقط برای طلا و نقره)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
import io
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    from storage_journal import load_ohlcv_cache, save_ohlcv_cache
except Exception:
    load_ohlcv_cache = None
    save_ohlcv_cache = None

LONG_START_DATE = "2006-01-01"
MODERN_START_DATE = "2021-03-21"  # ۱ فروردین ۱۴۰۰

LB_TO_MT = 2204.62262
LB_TO_TOZ = 453.59237 / 31.1034768

_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]
_SPOT_API_SUPPORTED = {"XAU", "XAG"}
_CACHE_LOCK = threading.Lock()

METALS_META: Dict[str, Dict] = {
    "xau": {
        "name": "طلا جهانی (COMEX GC=F)",
        "short": "طلا",
        "ticker": "GC=F",
        "stooq": ["gc.f", "xauusd"],
        "spot_sym": "XAU",
        "unit": "$/اونس",
        "dec": 2,
        "color": "#f59e0b",
        "css": "mp-au",
    },
    "xag": {
        "name": "نقره جهانی (COMEX SI=F)",
        "short": "نقره",
        "ticker": "SI=F",
        "stooq": ["si.f", "xagusd"],
        "spot_sym": "XAG",
        "unit": "$/اونس",
        "dec": 2,
        "color": "#22d3ee",
        "css": "mp-ag",
    },
    "cu": {
        "name": "مس جهانی (COMEX HG=F)",
        "short": "مس",
        "ticker": "HG=F",
        "stooq": ["hg.f"],
        "spot_sym": "HG",
        "unit": "$/پوند",
        "dec": 4,
        "color": "#3b82f6",
        "css": "mp-cu",
    },
}

MACRO_MARKET_META: Dict[str, Dict] = {
    "dxy": {
        "tickers": ["DX-Y.NYB"],
        "stooq": ["dx.f"],
        "label": "DXY",
    },
    "vix": {
        "tickers": ["^VIX"],
        "stooq": ["^vix", "vi.f"],
        "label": "VIX",
    },
    "usdcnh": {
        "tickers": ["CNH=X", "CNY=X"],
        "stooq": ["usdcnh", "usdcny"],
        "label": "USD/CNH",
    },
}

FRED_SERIES_META: Dict[str, Dict] = {
    "tips": {
        "series_id": "DFII10",
        "source_label": "FRED (DFII10 واقعی)",
    },
    "t10yie": {
        "series_id": "T10YIE",
        "source_label": "FRED (T10YIE واقعی)",
    },
    "t10y2y": {
        "series_id": "T10Y2Y",
        "source_label": "FRED (T10Y2Y واقعی)",
    },
}


def _empty_ohlcv_df() -> pd.DataFrame:
    return pd.DataFrame(columns=_OHLCV_COLS)


def _clean_ohlcv_df(
    df: pd.DataFrame,
    is_copper: bool = False,
    allow_non_positive: bool = False,
) -> pd.DataFrame:
    """پاک‌سازی استاندارد OHLCV: حذف تعطیلات، نرمال‌سازی تاریخ، حذف ردیف‌های نامعتبر و هم‌واحدسازی مس."""
    if df is None or df.empty:
        return _empty_ohlcv_df()

    out = df.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out = out[~out.index.isna()]
    out.index = out.index.normalize()
    out = out[out.index.dayofweek < 5]
    out = out[~out.index.duplicated(keep="last")].sort_index()

    for col in _OHLCV_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    out = out.dropna(subset=["Close"])
    if not allow_non_positive:
        out = out[out["Close"] > 0]

    # تکمیل امن High/Low/Open صرفاً در صورت نبودن در منبع جایگزین (بدون درون‌یابی بین روزها)
    out["Open"] = out["Open"].fillna(out["Close"])
    out["High"] = out["High"].fillna(out[["Open", "Close"]].max(axis=1))
    out["Low"] = out["Low"].fillna(out[["Open", "Close"]].min(axis=1))
    out["Volume"] = out["Volume"].fillna(0.0)

    # هم‌واحدسازی مس: اگر قیمت بر حسب سنت بر پوند باشد (> 100)، تبدیل به دلار بر پوند
    if is_copper and len(out) > 0 and float(out["Close"].median()) > 100.0:
        for col in ("Open", "High", "Low", "Close"):
            out[col] = out[col] / 100.0

    return out[_OHLCV_COLS]


def _series_to_ohlcv_df(series: pd.Series) -> pd.DataFrame:
    """تبدیل سری تک‌ستونه (مانند FRED) به قالب استاندارد OHLCV برای ذخیره در کش SQLite."""
    if series is None or series.empty:
        return _empty_ohlcv_df()

    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return _empty_ohlcv_df()

    df = pd.DataFrame(
        {
            "Open": vals.values,
            "High": vals.values,
            "Low": vals.values,
            "Close": vals.values,
            "Volume": 0.0,
        },
        index=vals.index,
    )
    return _clean_ohlcv_df(df, is_copper=False, allow_non_positive=True)


def _format_offline_source(default_label: str, cached_src: Optional[str] = None) -> str:
    base = (cached_src or default_label).strip()
    if "(کش آفلاین)" in base:
        return base
    return f"{base} (کش آفلاین)"


def _save_cache_safe(key: str, df: pd.DataFrame, source: str = "") -> None:
    """ذخیره ایمن و thread-safe سری OHLCV در کش پایدار SQLite."""
    if save_ohlcv_cache is None or df is None or df.empty:
        return
    try:
        sig = inspect.signature(save_ohlcv_cache)
        accepts_source = (
            "source" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )
        with _CACHE_LOCK:
            if accepts_source:
                save_ohlcv_cache(key, df, source=source)
            else:
                save_ohlcv_cache(key, df)
    except Exception:
        pass


def _load_cache_safe(
    key: str,
    start: str = LONG_START_DATE,
    is_copper: bool = False,
    allow_non_positive: bool = False,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """بازیابی ایمن و thread-safe آخرین نسخه ذخیره‌شده از کش SQLite."""
    if load_ohlcv_cache is None:
        return None, None
    try:
        with _CACHE_LOCK:
            cached = load_ohlcv_cache(key)
    except Exception:
        return None, None

    cached_src: Optional[str] = None
    if isinstance(cached, tuple) and len(cached) >= 2:
        raw_df, cached_src = cached[0], cached[1]
    else:
        raw_df = cached

    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return None, None

    cleaned = _clean_ohlcv_df(
        raw_df,
        is_copper=is_copper,
        allow_non_positive=allow_non_positive,
    )
    cleaned = cleaned[cleaned.index >= pd.Timestamp(start)]
    if cleaned.empty:
        return None, None

    return cleaned, (str(cached_src) if cached_src else None)


def _fetch_stooq_ohlcv(
    symbol: str,
    start: str = LONG_START_DATE,
    is_copper: bool = False,
    min_rows: int = 200,
) -> Optional[pd.DataFrame]:
    """دریافت OHLCV روزانه از Stooq به‌عنوان Fallback معتبر."""
    try:
        r = requests.get(
            "https://stooq.com/q/d/l/",
            params={"s": symbol, "i": "d"},
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if r.status_code != 200 or "Date,Open" not in r.text[:100]:
            return None
        df = pd.read_csv(io.StringIO(r.text))
        if "Date" not in df.columns or "Close" not in df.columns:
            return None
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
        df = df[df.index >= pd.Timestamp(start)]
        cleaned = _clean_ohlcv_df(df, is_copper=is_copper)
        return cleaned if len(cleaned) >= min_rows else None
    except Exception:
        return None


def _fetch_yf_single_ohlcv(
    ticker: str,
    start: str = LONG_START_DATE,
    is_copper: bool = False,
    min_rows: int = 200,
) -> Optional[pd.DataFrame]:
    """دریافت thread-safe OHLCV یک نماد از Yahoo Finance (مناسب برای ThreadPoolExecutor)."""
    if yf is None:
        return None
    try:
        raw = yf.Ticker(ticker).history(
            start=start,
            interval="1d",
            auto_adjust=False,
        )
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        cleaned = _clean_ohlcv_df(raw, is_copper=is_copper)
        return cleaned if len(cleaned) >= min_rows else None
    except Exception:
        return None


def _fetch_market_ohlcv_with_cache(
    key: str,
    yf_tickers: List[str],
    stooq_syms: List[str],
    start: str = LONG_START_DATE,
    is_copper: bool = False,
    fallback_label: str = "SQLite",
) -> Tuple[pd.DataFrame, str]:
    """
    دریافت OHLCV از Yahoo Finance با Fallback روی Stooq، ذخیره در کش SQLite،
    و بازیابی خودکار از کش آفلاین در صورت شکست دانلود آنلاین.
    """
    df: Optional[pd.DataFrame] = None
    src = "ناموفق"

    for ticker in yf_tickers:
        df = _fetch_yf_single_ohlcv(ticker, start=start, is_copper=is_copper)
        if df is not None and not df.empty:
            src = f"Yahoo Finance ({ticker})"
            break

    if df is None or df.empty:
        for stooq_sym in stooq_syms:
            df = _fetch_stooq_ohlcv(stooq_sym, start=start, is_copper=is_copper)
            if df is not None and not df.empty:
                src = f"Stooq ({stooq_sym.upper()})"
                break

    if df is not None and not df.empty:
        _save_cache_safe(key, df, source=src)
        return df, src

    cached_df, cached_src = _load_cache_safe(key, start=start, is_copper=is_copper)
    if cached_df is not None and not cached_df.empty:
        return cached_df, _format_offline_source(fallback_label, cached_src)

    return _empty_ohlcv_df(), "ناموفق"


def _fetch_fred_series_with_cache(
    key: str,
    series_id: str,
    source_label: str,
    start: str = LONG_START_DATE,
) -> Tuple[pd.Series, str]:
    """
    دریافت مستقیم CSV از FRED (بدون درون‌یابی خطی) با ذخیره در کش SQLite
    و بازیابی خودکار از کش آفلاین در صورت شکست دریافت آنلاین.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if r.ok and series_id in r.text[:80]:
            fdf = pd.read_csv(io.StringIO(r.text))
            date_col = fdf.columns[0]
            val_col = fdf.columns[1]
            fdf[date_col] = pd.to_datetime(fdf[date_col], errors="coerce")
            fdf[val_col] = pd.to_numeric(fdf[val_col], errors="coerce")
            s = (
                fdf.dropna(subset=[date_col, val_col])
                .set_index(date_col)[val_col]
                .sort_index()
            )
            s.index = s.index.normalize()
            s = s[s.index.dayofweek < 5]
            s = s[~s.index.duplicated(keep="last")]
            s = s[s.index >= pd.Timestamp(start)]
            if len(s) >= 200:
                s.name = key
                _save_cache_safe(key, _series_to_ohlcv_df(s), source=source_label)
                return s, source_label
    except Exception:
        pass

    cached_df, cached_src = _load_cache_safe(
        key,
        start=start,
        is_copper=False,
        allow_non_positive=True,
    )
    if cached_df is not None and not cached_df.empty:
        s = cached_df["Close"].copy()
        s.name = key
        return s, _format_offline_source(source_label, cached_src)

    return pd.Series(dtype=float, name=key), "ناموفق"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fred_tips_series(start: str = LONG_START_DATE) -> Tuple[pd.Series, str]:
    """
    دریافت سری تاریخی و زنده نرخ بهره واقعی ۱۰ ساله آمریکا (DFII10) از FRED.
    صرفاً مقادیر واقعی منتشرشده را برمی‌گرداند (بدون درون‌یابی خطی).
    """
    meta = FRED_SERIES_META["tips"]
    return _fetch_fred_series_with_cache(
        key="tips",
        series_id=meta["series_id"],
        source_label=meta["source_label"],
        start=start,
    )


def _align_macro_ffill(
    series: pd.Series,
    target_index: pd.DatetimeIndex,
    limit: int = 5,
) -> pd.Series:
    """هم‌ترازی سری کلان روی تقویم معاملاتی با forward-fill محدود (حداکثر ۵ روز معاملاتی و صفر نگاه به آینده)."""
    if series is None or series.empty or target_index.empty:
        return pd.Series(np.nan, index=target_index, dtype=float)

    s = pd.to_numeric(series, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index, errors="coerce")
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s = s[~s.index.isna()]
    s.index = s.index.normalize()
    s = s[s.index.dayofweek < 5]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if s.empty:
        return pd.Series(np.nan, index=target_index, dtype=float)

    combined_idx = target_index.union(s.index).sort_values()
    combined_idx = combined_idx[combined_idx.dayofweek < 5]
    return s.reindex(combined_idx).ffill(limit=limit).reindex(target_index)


@st.cache_data(ttl=1800, show_spinner=False)
def load_master_dataset() -> Dict:
    """
    دریافت موازی و یکپارچه‌سازی کامل دیتاست دو افقی (۲۰۰۶ تا امروز):
    - ohlcv: دیکشنری DataFrame برای xau, xag, cu, dxy, vix, usdcnh
    - closes: جدول هم‌تراز کلوزها شامل xau, xag, cu, dxy, vix, usdcnh, tips, t10yie, t10y2y
    - tips_raw: سری خام DFII10 (حفظ قرارداد قبلی)
    - fred_raw: دیکشنری سری‌های خام FRED (tips, t10yie, t10y2y)
    - sources: منبع دقیق هر سری (همراه با برچسب کش آفلاین در صورت Fallback)
    """
    ohlcv: Dict[str, pd.DataFrame] = {}
    fred_raw: Dict[str, pd.Series] = {}
    sources: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_map = {}

        # ۱. تسک‌های دریافت سه فلز اصلی (طلا، نقره، مس)
        for key, meta in METALS_META.items():
            fut = executor.submit(
                _fetch_market_ohlcv_with_cache,
                key=key,
                yf_tickers=[meta["ticker"]],
                stooq_syms=meta["stooq"],
                start=LONG_START_DATE,
                is_copper=(key == "cu"),
                fallback_label=meta["ticker"],
            )
            future_map[fut] = ("ohlcv", key)

        # ۲. تسک‌های دریافت متغیرهای کلان بازاری (DXY, VIX, USD/CNH)
        for key, meta in MACRO_MARKET_META.items():
            fut = executor.submit(
                _fetch_market_ohlcv_with_cache,
                key=key,
                yf_tickers=meta["tickers"],
                stooq_syms=meta["stooq"],
                start=LONG_START_DATE,
                is_copper=False,
                fallback_label=meta["label"],
            )
            future_map[fut] = ("ohlcv", key)

        # ۳. تسک‌های دریافت سری‌های کلان FRED (DFII10, T10YIE, T10Y2Y)
        for key, meta in FRED_SERIES_META.items():
            fut = executor.submit(
                _fetch_fred_series_with_cache,
                key=key,
                series_id=meta["series_id"],
                source_label=meta["source_label"],
                start=LONG_START_DATE,
            )
            future_map[fut] = ("fred", key)

        for fut in as_completed(future_map):
            kind, key = future_map[fut]
            try:
                data, src = fut.result()
            except Exception:
                data = _empty_ohlcv_df() if kind == "ohlcv" else pd.Series(dtype=float, name=key)
                src = "ناموفق"

            if kind == "ohlcv":
                ohlcv[key] = data
            else:
                fred_raw[key] = data
            sources[key] = src

    # تضمین وجود کلیدهای استاندارد در خروجی
    for k in ("xau", "xag", "cu", "dxy", "vix", "usdcnh"):
        ohlcv.setdefault(k, _empty_ohlcv_df())
        sources.setdefault(k, "ناموفق")

    for k in ("tips", "t10yie", "t10y2y"):
        fred_raw.setdefault(k, pd.Series(dtype=float, name=k))
        sources.setdefault(k, "ناموفق")

    # ۴. ساخت جدول هم‌تراز کلوزها برای محاسبات بین‌بازاری
    close_dict = {}
    for k in ("xau", "xag", "cu", "dxy"):
        if not ohlcv[k].empty:
            close_dict[k] = ohlcv[k]["Close"]

    closes_df = pd.DataFrame(close_dict).sort_index()
    if not closes_df.empty:
        closes_df = closes_df[closes_df.index.dayofweek < 5]

        # هم‌ترازی سری‌های کلان جدید و TIPS صرفاً با forward-fill محدود (حداکثر ۵ روز معاملاتی و صفر نگاه به آینده)
        for macro_k in ("vix", "usdcnh"):
            if not ohlcv[macro_k].empty:
                closes_df[macro_k] = _align_macro_ffill(
                    ohlcv[macro_k]["Close"],
                    closes_df.index,
                    limit=5,
                )
            else:
                closes_df[macro_k] = np.nan

        for fred_k in ("tips", "t10yie", "t10y2y"):
            closes_df[fred_k] = _align_macro_ffill(
                fred_raw[fred_k],
                closes_df.index,
                limit=5,
            )

    return {
        "ohlcv": ohlcv,
        "closes": closes_df,
        "tips_raw": fred_raw["tips"],
        "fred_raw": fred_raw,
        "sources": sources,
    }


def _fetch_yf_fast_info(ticker: str) -> Tuple[Optional[float], Optional[float]]:
    """دریافت آخرین قیمت میان‌روز و کلوز قبلی هم‌جنس از yfinance fast_info."""
    if yf is None:
        return None, None
    try:
        fi = yf.Ticker(ticker).fast_info
        live_px = fi.get("lastPrice", None)
        live_prev = fi.get("previousClose", None)
        if live_px is not None and live_prev is not None:
            lp = float(live_px)
            lpc = float(live_prev)
            if lp > 0 and lpc > 0:
                return lp, lpc
    except Exception:
        pass
    return None, None


def _fetch_gold_api_spot(spot_sym: str, min_valid: float) -> Optional[float]:
    """دریافت نرخ Spot صرفاً برای طلا (XAU) و نقره (XAG) از api.gold-api.com."""
    if spot_sym not in _SPOT_API_SUPPORTED:
        return None
    try:
        r = requests.get(f"https://api.gold-api.com/price/{spot_sym}", timeout=4)
        if r.ok:
            p = float(r.json().get("price", 0.0))
            if p > min_valid:
                return p
    except Exception:
        pass
    return None


@st.cache_data(ttl=90, show_spinner=False)
def fetch_live_quotes(master_data: Dict) -> Dict[str, Dict]:
    """
    دریافت موازی نرخ زنده با حذف کامل خطای Basis:
    - price / prev_close / day_chg منحصراً روی سری هم‌جنس آتی (Futures) محاسبه می‌شود.
    - درخواست api.gold-api.com منحصراً برای طلا (XAU) و نقره (XAG) ارسال می‌شود (حذف تأخیر مس).
    - نرخ Spot صرفاً به‌عنوان مرجع مستقل (spot_ref) نمایش داده شده و هرگز با کلوز آتی تفریق نمی‌گردد.
    """
    ohlcv = master_data.get("ohlcv", {})
    sources = master_data.get("sources", {})
    quotes: Dict[str, Dict] = {}

    fast_info_results: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    spot_results: Dict[str, Optional[float]] = {}

    valid_metal_keys = [
        key for key in METALS_META
        if not ohlcv.get(key, pd.DataFrame()).empty and len(ohlcv[key]) >= 2
    ]

    # اجرای موازی درخواست‌های fast_info (برای همه فلزات) و gold-api (فقط برای XAU و XAG)
    if valid_metal_keys:
        with ThreadPoolExecutor(max_workers=5) as executor:
            future_map = {}

            for key in valid_metal_keys:
                meta = METALS_META[key]
                fut_fi = executor.submit(_fetch_yf_fast_info, meta["ticker"])
                future_map[fut_fi] = ("fast_info", key)

                if meta.get("spot_sym") in _SPOT_API_SUPPORTED:
                    min_valid = 500.0 if key == "xau" else 5.0
                    fut_spot = executor.submit(_fetch_gold_api_spot, meta["spot_sym"], min_valid)
                    future_map[fut_spot] = ("spot", key)

            for fut in as_completed(future_map):
                kind, key = future_map[fut]
                try:
                    res = fut.result()
                except Exception:
                    res = (None, None) if kind == "fast_info" else None

                if kind == "fast_info":
                    fast_info_results[key] = res
                else:
                    spot_results[key] = res

    for key, meta in METALS_META.items():
        df = ohlcv.get(key, pd.DataFrame())
        if df.empty or len(df) < 2:
            quotes[key] = {
                "price": 0.0,
                "prev_close": 0.0,
                "day_chg": 0.0,
                "as_of": None,
                "source": "ناموفق",
                "spot_ref": None,
                "spot_source": None,
            }
            continue

        # آخرین کلوز رسمی و کلوز روز معاملاتی قبل (کاملاً هم‌جنس آتی)
        latest_price = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2])
        as_of = df.index[-1].date()
        quote_src = sources.get(key, "Futures")

        # اعمال تیک میان‌روز هم‌جنس از yfinance fast_info در صورت معتبر بودن هر دو قیمت
        lp, lpc = fast_info_results.get(key, (None, None))
        if lp is not None and lpc is not None and lp > 0 and lpc > 0:
            if key == "cu" and lp > 100.0:
                lp /= 100.0
            if key == "cu" and lpc > 100.0:
                lpc /= 100.0
            latest_price = lp
            prev_close = lpc
            quote_src = f"Yahoo Finance Live ({meta['ticker']})"

        day_chg = ((latest_price / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

        # نرخ Spot صرفاً برای طلا و نقره به‌عنوان مرجع مستقل
        spot_ref = spot_results.get(key)
        spot_source = (
            f"Spot ({meta['spot_sym']} · gold-api)"
            if spot_ref is not None
            else None
        )

        quotes[key] = {
            "price": latest_price,
            "prev_close": prev_close,
            "day_chg": day_chg,
            "as_of": as_of,
            "source": quote_src,
            "spot_ref": spot_ref,
            "spot_source": spot_source,
        }

    # شاخص دلار (DXY) و متغیرهای کلان بازاری
    dxy_df = ohlcv.get("dxy", pd.DataFrame())
    dxy_val = float(dxy_df["Close"].iloc[-1]) if not dxy_df.empty else 104.0
    dxy_prev = float(dxy_df["Close"].iloc[-2]) if len(dxy_df) >= 2 else dxy_val
    quotes["dxy"] = {
        "price": dxy_val,
        "prev_close": dxy_prev,
        "day_chg": ((dxy_val / dxy_prev) - 1.0) * 100.0 if dxy_prev > 0 else 0.0,
        "source": sources.get("dxy", "DXY"),
    }

    for macro_k, default_val in (("vix", 18.0), ("usdcnh", 7.2)):
        mdf = ohlcv.get(macro_k, pd.DataFrame())
        m_val = float(mdf["Close"].iloc[-1]) if not mdf.empty else default_val
        m_prev = float(mdf["Close"].iloc[-2]) if len(mdf) >= 2 else m_val
        quotes[macro_k] = {
            "price": m_val,
            "prev_close": m_prev,
            "day_chg": ((m_val / m_prev) - 1.0) * 100.0 if m_prev > 0 else 0.0,
            "source": sources.get(macro_k, macro_k.upper()),
        }

    # نرخ بهره واقعی ۱۰ ساله (TIPS 10Y) و سری‌های FRED جدید
    fred_raw = master_data.get("fred_raw", {})
    tips_raw = master_data.get("tips_raw", fred_raw.get("tips", pd.Series(dtype=float)))
    tips_val = float(tips_raw.iloc[-1]) if not tips_raw.empty else 2.0
    tips_prev = float(tips_raw.iloc[-2]) if len(tips_raw) >= 2 else tips_val
    quotes["tips"] = {
        "price": tips_val,
        "prev_close": tips_prev,
        "day_chg": tips_val - tips_prev,  # تغییر به واحد درصد
        "source": sources.get("tips", "FRED DFII10"),
    }

    for fred_k, default_val, default_src in (
        ("t10yie", 2.3, "FRED T10YIE"),
        ("t10y2y", 0.0, "FRED T10Y2Y"),
    ):
        s = fred_raw.get(fred_k, pd.Series(dtype=float))
        val = float(s.iloc[-1]) if not s.empty else default_val
        prev = float(s.iloc[-2]) if len(s) >= 2 else val
        quotes[fred_k] = {
            "price": val,
            "prev_close": prev,
            "day_chg": val - prev,  # تغییر به واحد درصد
            "source": sources.get(fred_k, default_src),
        }

    return quotes
