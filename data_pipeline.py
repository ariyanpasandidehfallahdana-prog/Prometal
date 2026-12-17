# -*- coding: utf-8 -*-
"""
data_pipeline.py
لایه داده واقعی دو افقی (۲۰۰۶ تا امروز) برای MetalsPro Quant v9
- دریافت OHLCV واقعی روزهای معاملاتی (صفر درون‌یابی خطی، صفر روز تعطیل)
- منبع اصلی: Yahoo Finance (GC=F, SI=F, HG=F, DX-Y.NYB) با Fallback معتبر Stooq
- سری تاریخی و زنده نرخ بهره واقعی ۱۰ ساله آمریکا (DFII10 از FRED)
- رفع کامل خطای Basis: تغییر روزانه منحصراً بین قیمت‌های هم‌جنس محاسبه می‌شود
- بدون وابستگی شکننده به فایل CSV محلی در Streamlit Community Cloud
"""

from __future__ import annotations

import io
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    import yfinance as yf
except Exception:
    yf = None

LONG_START_DATE = "2006-01-01"
MODERN_START_DATE = "2021-03-21"  # ۱ فروردین ۱۴۰۰

LB_TO_MT = 2204.62262
LB_TO_TOZ = 453.59237 / 31.1034768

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


def _clean_ohlcv_df(df: pd.DataFrame, is_copper: bool = False) -> pd.DataFrame:
    """پاک‌سازی استاندارد OHLCV: حذف تعطیلات، حذف ردیف‌های نامعتبر و هم‌واحدسازی مس."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = df.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out = out[~out.index.isna()]
    out = out[out.index.dayofweek < 5]
    out = out[~out.index.duplicated(keep="last")].sort_index()

    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    out = out.dropna(subset=["Close"])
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

    return out[["Open", "High", "Low", "Close", "Volume"]]


def _fetch_stooq_ohlcv(symbol: str, start: str = LONG_START_DATE, is_copper: bool = False) -> Optional[pd.DataFrame]:
    """دریافت OHLCV روزانه از Stooq به‌عنوان Fallback معتبر."""
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or "Date,Open" not in r.text[:100]:
            return None
        df = pd.read_csv(io.StringIO(r.text))
        if "Date" not in df.columns or "Close" not in df.columns:
            return None
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
        df = df[df.index >= pd.Timestamp(start)]
        cleaned = _clean_ohlcv_df(df, is_copper=is_copper)
        return cleaned if len(cleaned) >= 250 else None
    except Exception:
        return None


def _fetch_yf_single_ohlcv(ticker: str, start: str = LONG_START_DATE, is_copper: bool = False) -> Optional[pd.DataFrame]:
    """دریافت OHLCV یک نماد از Yahoo Finance."""
    if yf is None:
        return None
    try:
        raw = yf.download(
            ticker,
            start=start,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        cleaned = _clean_ohlcv_df(raw, is_copper=is_copper)
        return cleaned if len(cleaned) >= 250 else None
    except Exception:
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fred_tips_series(start: str = LONG_START_DATE) -> Tuple[pd.Series, str]:
    """
    دریافت سری تاریخی و زنده نرخ بهره واقعی ۱۰ ساله آمریکا (DFII10) از FRED.
    صرفاً مقادیر واقعی منتشرشده را برمی‌گرداند (بدون درون‌یابی خطی).
    """
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10"
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if r.ok and "DFII10" in r.text[:60]:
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
            s = s[s.index >= pd.Timestamp(start)]
            if len(s) >= 200:
                s.name = "tips"
                return s, "FRED (DFII10 واقعی)"
    except Exception:
        pass
    return pd.Series(dtype=float, name="tips"), "ناموفق"


@st.cache_data(ttl=1800, show_spinner=False)
def load_master_dataset() -> Dict:
    """
    دریافت و یکپارچه‌سازی کامل دیتاست دو افقی (۲۰۰۶ تا امروز):
    - ohlcv: دیکشنری DataFrame برای xau, xag, cu, dxy
    - tips: سری تاریخی DFII10 هم‌تراز شده بدون نشت آینده
    - sources: منبع دقیق هر سری برای شفافیت کامل در UI
    """
    ohlcv: Dict[str, pd.DataFrame] = {}
    sources: Dict[str, str] = {}

    # ۱. دریافت سه فلز اصلی (طلا، نقره، مس)
    for key, meta in METALS_META.items():
        is_cu = key == "cu"
        df = _fetch_yf_single_ohlcv(meta["ticker"], start=LONG_START_DATE, is_copper=is_cu)
        src = f"Yahoo Finance ({meta['ticker']})"

        if df is None or df.empty:
            for stooq_sym in meta["stooq"]:
                df = _fetch_stooq_ohlcv(stooq_sym, start=LONG_START_DATE, is_copper=is_cu)
                if df is not None and not df.empty:
                    src = f"Stooq ({stooq_sym.upper()})"
                    break

        if df is not None and not df.empty:
            ohlcv[key] = df
            sources[key] = src
        else:
            ohlcv[key] = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
            sources[key] = "ناموفق"

    # ۲. دریافت شاخص دلار (DX-Y.NYB) با Fallback روی dx.f در Stooq
    dxy_df = _fetch_yf_single_ohlcv("DX-Y.NYB", start=LONG_START_DATE, is_copper=False)
    dxy_src = "Yahoo Finance (DX-Y.NYB)"
    if dxy_df is None or dxy_df.empty:
        dxy_df = _fetch_stooq_ohlcv("dx.f", start=LONG_START_DATE, is_copper=False)
        dxy_src = "Stooq (DX.F)" if (dxy_df is not None and not dxy_df.empty) else "ناموفق"

    ohlcv["dxy"] = (
        dxy_df
        if (dxy_df is not None and not dxy_df.empty)
        else pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    )
    sources["dxy"] = dxy_src

    # ۳. دریافت سری تاریخی نرخ بهره واقعی ۱۰ ساله آمریکا (FRED DFII10)
    tips_series, tips_src = fetch_fred_tips_series(start=LONG_START_DATE)
    sources["tips"] = tips_src

    # ۴. ساخت جدول هم‌تراز کلوزها برای محاسبات بین‌بازاری (GSR, Copper/Gold, DXY, TIPS)
    close_dict = {}
    for k in ("xau", "xag", "cu", "dxy"):
        if not ohlcv[k].empty:
            close_dict[k] = ohlcv[k]["Close"]

    closes_df = pd.DataFrame(close_dict).sort_index()
    if not closes_df.empty:
        closes_df = closes_df[closes_df.index.dayofweek < 5]
        # هم‌ترازی TIPS صرفاً با forward-fill محدود (حداکثر ۵ روز معاملاتی برای تعطیلات اوراق) بدون هیچ نگاه به آینده
        if not tips_series.empty:
            closes_df["tips"] = tips_series.reindex(closes_df.index).ffill(limit=5)
        else:
            closes_df["tips"] = np.nan

    return {
        "ohlcv": ohlcv,
        "closes": closes_df,
        "tips_raw": tips_series,
        "sources": sources,
    }


@st.cache_data(ttl=90, show_spinner=False)
def fetch_live_quotes(master_data: Dict) -> Dict[str, Dict]:
    """
    دریافت نرخ زنده با حذف کامل خطای Basis:
    - price / prev_close / day_chg منحصراً روی سری هم‌جنس آتی (Futures) محاسبه می‌شود.
    - در صورت در دسترس بودن نرخ لحظه‌ای Spot (gold-api)، صرفاً به‌عنوان مرجع جداگانه (spot_ref)
      با منبع شفاف نمایش داده می‌شود و هرگز با کلوز آتی تفریق نمی‌گردد.
    """
    ohlcv = master_data["ohlcv"]
    sources = master_data["sources"]
    quotes: Dict[str, Dict] = {}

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

        # آخرین کلوز رسمی و کلوز روز معاملاتی قبل (کاملاً هم‌جنس)
        latest_price = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2])
        as_of = df.index[-1].date()
        quote_src = sources.get(key, "Futures")

        # تلاش برای دریافت آخرین تیک میان‌روز هم‌جنس از yfinance fast_info
        if yf is not None:
            try:
                fi = yf.Ticker(meta["ticker"]).fast_info
                live_px = fi.get("lastPrice", None)
                live_prev = fi.get("previousClose", None)
                if live_px is not None and live_prev is not None and float(live_px) > 0 and float(live_prev) > 0:
                    lp = float(live_px)
                    lpc = float(live_prev)
                    if key == "cu" and lp > 100.0:
                        lp /= 100.0
                    if key == "cu" and lpc > 100.0:
                        lpc /= 100.0
                    latest_price = lp
                    prev_close = lpc
                    quote_src = f"Yahoo Finance Live ({meta['ticker']})"
            except Exception:
                pass

        day_chg = ((latest_price / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

        # دریافت نرخ Spot صرفاً به‌عنوان مرجع مستقل (بدون اختلاط در درصد تغییر آتی)
        spot_ref = None
        spot_source = None
        min_valid = 500.0 if key == "xau" else (5.0 if key == "xag" else 0.5)
        try:
            r = requests.get(f"https://api.gold-api.com/price/{meta['spot_sym']}", timeout=4)
            if r.ok:
                p = float(r.json().get("price", 0.0))
                if p > min_valid:
                    if key == "cu" and p > 100.0:
                        p = p / LB_TO_MT
                    spot_ref = p
                    spot_source = f"Spot ({meta['spot_sym']} · gold-api)"
        except Exception:
            pass

        quotes[key] = {
            "price": latest_price,
            "prev_close": prev_close,
            "day_chg": day_chg,
            "as_of": as_of,
            "source": quote_src,
            "spot_ref": spot_ref,
            "spot_source": spot_source,
        }

    # شاخص دلار (DXY)
    dxy_df = ohlcv.get("dxy", pd.DataFrame())
    dxy_val = float(dxy_df["Close"].iloc[-1]) if not dxy_df.empty else 104.0
    dxy_prev = float(dxy_df["Close"].iloc[-2]) if len(dxy_df) >= 2 else dxy_val
    quotes["dxy"] = {
        "price": dxy_val,
        "prev_close": dxy_prev,
        "day_chg": ((dxy_val / dxy_prev) - 1.0) * 100.0 if dxy_prev > 0 else 0.0,
        "source": sources.get("dxy", "DXY"),
    }

    # نرخ بهره واقعی ۱۰ ساله (TIPS 10Y)
    tips_raw = master_data.get("tips_raw", pd.Series(dtype=float))
    tips_val = float(tips_raw.iloc[-1]) if not tips_raw.empty else 2.0
    tips_prev = float(tips_raw.iloc[-2]) if len(tips_raw) >= 2 else tips_val
    quotes["tips"] = {
        "price": tips_val,
        "prev_close": tips_prev,
        "day_chg": tips_val - tips_prev,  # تغییر به واحد درصد
        "source": sources.get("tips", "FRED DFII10"),
    }

    return quotes
