# -*- coding: utf-8 -*-
"""
MetalsPro v8.1 Mobile (Streamlit)
نرخ لحظه‌ای اونس طلا، نقره و مس + نمودارهای جداگانه ۲ هفته اخیر و سال‌های گذشته (۱۴۰۰ تا امروز)
+ تطبیق با ۴ دوره تاریخی غیرهم‌پوشان + پیش‌بینی ۲ هفته آینده (صرفاً درصدی)
داده ۱۰۰٪ واقعی روزهای معاملاتی (صفر درون‌یابی خطی، صفر روز تعطیل، بدون قفل تقویمی)
"""

from __future__ import annotations

import io
import math
import os
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

try:
    import yfinance as yf
except Exception:
    yf = None


def render_html(html: str) -> None:
    """Flattens HTML lines so CommonMark never misparses indented tags as code blocks."""
    compact = "".join(line.strip() for line in html.splitlines())
    st.markdown(compact, unsafe_allow_html=True)


# ==============================================================================
# 1. PAGE CONFIG & MINIMAL RTL MOBILE-FIRST STYLING
# ==============================================================================
st.set_page_config(
    page_title="فلزات پرو | پیش‌بینی ۲ هفته‌ای",
    page_icon="🪙",
    layout="centered",
    initial_sidebar_state="collapsed",
)

MOBILE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;700;800;900&display=swap');

:root {
  --bg: #060a14;
  --card: #0f172a;
  --sub: #0b1222;
  --bd: #1e293b;
  --txt: #f8fafc;
  --mut: #94a3b8;
  --up: #10b981;
  --dn: #ef4444;
  --au: #f59e0b;
  --ag: #22d3ee;
  --cu: #3b82f6;
}

html, body, [class*="css"], .stApp {
  direction: rtl !important;
  text-align: right !important;
  font-family: 'Vazirmatn', Tahoma, sans-serif !important;
  background-color: var(--bg) !important;
  color: var(--txt) !important;
}

#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {
  visibility: hidden !important;
  display: none !important;
}

.block-container {
  max-width: 760px !important;
  padding: 0.75rem 0.75rem 4.5rem 0.75rem !important;
}

.mp-top {
  background: var(--card);
  border: 1px solid var(--bd);
  border-radius: 16px;
  padding: 12px 14px;
  margin-bottom: 10px;
}

.mp-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.mp-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 10px;
  padding: 6px 10px;
  margin-top: 8px;
  font-size: 11.5px;
  font-weight: 700;
}

.mp-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 800;
  background: rgba(16,185,129,0.14);
  color: #34d399;
  border: 1px solid rgba(16,185,129,0.35);
}

.mp-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #10b981;
  display: inline-block;
}

.mp-rates {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}
@media (max-width: 580px) {
  .mp-rates { grid-template-columns: 1fr; }
}

.mp-rate-card {
  background: var(--card);
  border: 1px solid var(--bd);
  border-top: 3px solid var(--bd);
  border-radius: 14px;
  padding: 11px 12px;
}
.mp-au { border-top-color: var(--au); }
.mp-ag { border-top-color: var(--ag); }
.mp-cu { border-top-color: var(--cu); }

.mp-card {
  background: var(--card);
  border: 1px solid var(--bd);
  border-radius: 16px;
  padding: 13px;
  margin-bottom: 10px;
}

.mp-fc-box {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 12px;
  padding: 10px 12px;
  margin: 8px 0 4px 0;
}

.mp-fc-nums {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 14px;
  font-weight: 900;
  margin-bottom: 7px;
}

.mp-fc-track {
  width: 100%;
  height: 15px;
  border-radius: 999px;
  overflow: hidden;
  display: flex;
  position: relative;
  background: #1e293b;
}

.mp-fc-up { background: #10b981; height: 100%; }
.mp-fc-dn { background: #ef4444; height: 100%; }
.mp-fc-mid {
  position: absolute;
  left: 50%;
  top: 0;
  bottom: 0;
  width: 1.5px;
  background: rgba(255,255,255,0.85);
}

.mp-an-wrap {
  background: var(--card);
  border: 1px solid var(--bd);
  border-radius: 14px;
  padding: 10px 11px;
  margin: -4px 0 18px 0;
}

.mp-an-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 7px;
  margin-top: 7px;
}
@media (max-width: 580px) {
  .mp-an-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.mp-an-cell {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 10px;
  padding: 8px 9px;
  font-size: 11px;
}

.up { color: #10b981; }
.dn { color: #f87171; }
.mut { color: #94a3b8; }
.b { font-weight: 900; }
.ltr { direction: ltr; unicode-bidi: embed; }

div.stButton > button {
  width: 100%;
  border-radius: 10px !important;
  font-weight: 800 !important;
  font-family: 'Vazirmatn', Tahoma, sans-serif !important;
  border: 1px solid #1e293b !important;
  background-color: #0f172a !important;
  color: #f8fafc !important;
}
div.stButton > button[kind="primary"] {
  background-color: #059669 !important;
  border-color: #059669 !important;
  color: #ffffff !important;
}

[data-testid="stRadio"] > div {
  flex-direction: row !important;
  flex-wrap: wrap !important;
  gap: 10px !important;
  justify-content: center !important;
  background: #0f172a;
  border: 1px solid #1e293b;
  border-radius: 12px;
  padding: 8px 10px;
}
</style>
"""

render_html(MOBILE_CSS)

# ==============================================================================
# 2. EXACT BORKOWSKI JALALI CALENDAR (LEAP-SAFE 1400-1410+)
# ==============================================================================
FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
JAL_MONTHS = [
    "فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور",
    "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند",
]
JAL_WEEKDAYS = ["دوشنبه", "سه‌شنبه", "چهارشنبه", "پنج‌شنبه", "جمعه", "شنبه", "یکشنبه"]
EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def to_fa(text: object) -> str:
    return str(text).translate(FA_DIGITS)


def fmt_dec(val: float, dec: int = 2) -> str:
    return to_fa(f"{val:,.{dec}f}")


def fmt_pct(val: float, dec: int = 1) -> str:
    sign = "+" if val > 0 else ""
    return to_fa(f"{sign}{val:.{dec}f}٪")


def _div(a: int, b: int) -> int:
    return int(a / b)


def _mod(a: int, b: int) -> int:
    return a - int(a / b) * b


def _jal_cal(jy: int) -> Tuple[int, int, int]:
    breaks = [
        -61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181,
        1210, 1635, 2060, 2097, 2192, 2262, 2324, 2394, 2456, 3178,
    ]
    gy = jy + 621
    leap_j = -14
    jp = breaks[0]
    jump = 0
    for jm in breaks[1:]:
        jump = jm - jp
        if jy < jm:
            break
        leap_j += _div(jump, 33) * 8 + _div(_mod(jump, 33), 4)
        jp = jm
    n = jy - jp
    leap_j += _div(n, 33) * 8 + _div(_mod(n, 33) + 3, 4)
    if _mod(jump, 33) == 4 and (jump - n) == 4:
        leap_j += 1
    leap_g = _div(gy, 4) - _div((_div(gy, 100) + 1) * 3, 4) - 150
    march = 20 + leap_j - leap_g
    if (jump - n) < 6:
        n = n - jump + _div(jump + 4, 33) * 33
    leap = _mod(_mod(n + 1, 33) - 1, 4)
    if leap == -1:
        leap = 4
    return leap, gy, march


def is_jalali_leap(jy: int) -> bool:
    return _jal_cal(jy)[0] == 0


def days_in_jalali_month(jy: int, jm: int) -> int:
    if jm <= 6:
        return 31
    if jm <= 11:
        return 30
    return 30 if is_jalali_leap(jy) else 29


def clamp_jalali(jy: int, jm: int, jd: int) -> Tuple[int, int, int]:
    jm = max(1, min(12, jm))
    jd = max(1, min(days_in_jalali_month(jy, jm), jd))
    return jy, jm, jd


def _g2d(gy: int, gm: int, gd: int) -> int:
    d = (
        _div((gy + _div(gm - 8, 6) + 100100) * 1461, 4)
        + _div(153 * _mod(gm + 9, 12) + 2, 5)
        + gd
        - 34840408
    )
    return d - _div(_div(gy + 100100 + _div(gm - 8, 6), 100) * 3, 4) + 752


def _d2g(jdn: int) -> Tuple[int, int, int]:
    j = 4 * jdn + 139361631
    j += _div(_div(4 * jdn + 183187720, 146097) * 3, 4) * 4 - 3908
    i = _div(_mod(j, 1461), 4) * 5 + 308
    gd = _div(_mod(i, 153), 5) + 1
    gm = _mod(_div(i, 153), 12) + 1
    gy = _div(j, 1461) - 100100 + _div(8 - gm, 6)
    return gy, gm, gd


def g2j(gy: int, gm: int, gd: int) -> Tuple[int, int, int]:
    jdn = _g2d(gy, gm, gd)
    jy = gy - 621
    leap, _, march = _jal_cal(jy)
    jdn1f = _g2d(gy, 3, march)
    k = jdn - jdn1f
    if k >= 0:
        if k <= 185:
            return jy, 1 + _div(k, 31), _mod(k, 31) + 1
        k -= 186
    else:
        jy -= 1
        k += 179 + (1 if leap == 1 else 0)
    return jy, 7 + _div(k, 30), _mod(k, 30) + 1


def j2g(jy: int, jm: int, jd: int) -> date:
    jy, jm, jd = clamp_jalali(jy, jm, jd)
    _, gy, march = _jal_cal(jy)
    jdn = _g2d(gy, 3, march) + (jm - 1) * 31 - _div(jm, 7) * (jm - 7) + jd - 1
    y, m, d = _d2g(jdn)
    return date(y, m, d)


def date_to_jalali_str(dt: date, short: bool = False) -> str:
    jy, jm, jd = g2j(dt.year, dt.month, dt.day)
    if short:
        return f"{to_fa(jd)} {JAL_MONTHS[jm - 1]}"
    return f"{to_fa(jd)} {JAL_MONTHS[jm - 1]} {to_fa(str(jy)[-2:])}"


def tehran_now() -> datetime:
    return datetime.now(timezone.utc) + timedelta(hours=3, minutes=30)


def live_date_labels() -> Dict[str, str]:
    now_t = tehran_now()
    jy, jm, jd = g2j(now_t.year, now_t.month, now_t.day)
    wd = JAL_WEEKDAYS[now_t.weekday()]
    return {
        "jalali": f"{wd} {to_fa(jd)} {JAL_MONTHS[jm - 1]} {to_fa(jy)}",
        "greg": f"{now_t.day:02d} {EN_MONTHS[now_t.month - 1]} {now_t.year}",
        "clock": to_fa(now_t.strftime("%H:%M:%S")),
    }


# ==============================================================================
# 3. REAL DATA PIPELINE (100% AUTHENTIC DAILY CLOSES 1400->TODAY + LIVE SPOT)
# ==============================================================================
LB_TO_MT = 2204.62262
LB_TO_TOZ = 453.59237 / 31.1034768
CACHE_FILE = "metals_daily_cache.csv"

METALS_META = {
    "xau": {"name": "اونس طلا (XAU)", "short": "طلا", "unit": "$/اونس", "dec": 2, "color": "#f59e0b", "css": "mp-au"},
    "xag": {"name": "اونس نقره (XAG)", "short": "نقره", "unit": "$/اونس", "dec": 2, "color": "#22d3ee", "css": "mp-ag"},
    "cu":  {"name": "مس جهانی (COMEX HG)", "short": "مس", "unit": "$/پوند", "dec": 4, "color": "#3b82f6", "css": "mp-cu"},
}


def _fetch_stooq_series(symbol: str) -> Optional[pd.Series]:
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or "Date,Open" not in r.text[:80]:
            return None
        df = pd.read_csv(io.StringIO(r.text))
        if "Date" not in df.columns or "Close" not in df.columns:
            return None
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna(subset=["Date", "Close"]).set_index("Date").sort_index()
        df = df[df.index >= "2021-03-01"]
        return df["Close"] if len(df) > 100 else None
    except Exception:
        return None


def _fetch_yf_history() -> Optional[pd.DataFrame]:
    if yf is None:
        return None
    try:
        tickers = ["GC=F", "SI=F", "HG=F", "DX-Y.NYB"]
        raw = yf.download(
            tickers,
            start="2021-03-01",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            return None
        closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        df = pd.DataFrame(index=pd.to_datetime(closes.index).tz_localize(None))
        mapping = {"GC=F": "xau", "SI=F": "xag", "HG=F": "cu", "DX-Y.NYB": "dxy"}
        for tk, col in mapping.items():
            if tk in closes.columns:
                df[col] = pd.to_numeric(closes[tk], errors="coerce")
        df = df[df.index.dayofweek < 5]
        if "cu" in df.columns and df["cu"].dropna().median() > 100:
            df["cu"] = df["cu"] / 100.0
        df = df.dropna(subset=["xau", "xag", "cu"], how="all").sort_index()
        return df if len(df) > 200 else None
    except Exception:
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def load_real_daily_history() -> Tuple[pd.DataFrame, str]:
    """
    Fetches 100% authentic daily trading closes from 2021-03-01 (Farvardin 1400) to TODAY.
    Zero linear interpolation, zero weekend rows. Merges with local CSV cache automatically.
    """
    df = _fetch_yf_history()
    source_name = "Yahoo Finance (COMEX/ICE روزانه واقعی)"

    if df is None or df[["xau", "xag", "cu"]].dropna().shape[0] < 200:
        s_xau = _fetch_stooq_series("xauusd")
        s_xag = _fetch_stooq_series("xagusd")
        s_cu = _fetch_stooq_series("hg.f")
        if s_xau is not None and s_xag is not None and s_cu is not None:
            if s_cu.dropna().median() > 100:
                s_cu = s_cu / 100.0
            df = pd.DataFrame({"xau": s_xau, "xag": s_xag, "cu": s_cu})
            df = df[df.index.dayofweek < 5].sort_index()
            source_name = "Stooq (داده روزانه واقعی)"

    if os.path.exists(CACHE_FILE):
        try:
            cached = pd.read_csv(CACHE_FILE, parse_dates=["Date"]).set_index("Date")
            if df is not None and not df.empty:
                df = df.combine_first(cached).sort_index()
            else:
                df = cached.sort_index()
                source_name = "کش محلی واقعی (آفلاین)"
        except Exception:
            pass

    if df is None or df.empty:
        return pd.DataFrame(columns=["xau", "xag", "cu", "dxy"]), "ناموفق"

    df = df[df.index.dayofweek < 5].copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    try:
        out = df.copy()
        out.index.name = "Date"
        out.to_csv(CACHE_FILE)
    except Exception:
        pass
    return df, source_name


@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_spot(hist_df: pd.DataFrame) -> Dict[str, float]:
    """
    Fetches real-time spot prices directly from open endpoints + live DXY + FRED 10Y TIPS.
    Falls back cleanly to latest authentic daily close if an endpoint is unreachable.
    """
    out: Dict[str, float] = {}
    for k in ("xau", "xag", "cu"):
        s = hist_df[k].dropna() if k in hist_df.columns else pd.Series(dtype=float)
        out[k] = float(s.iloc[-1]) if len(s) else 0.0

    for sym, key, lo in [("XAU", "xau", 500.0), ("XAG", "xag", 5.0), ("HG", "cu", 0.5)]:
        try:
            r = requests.get(f"https://api.gold-api.com/price/{sym}", timeout=5)
            if r.ok:
                p = float(r.json().get("price", 0))
                if p > lo:
                    if key == "cu" and p > 100.0:
                        p = p / LB_TO_MT
                    out[key] = p
        except Exception:
            pass

    dxy_val = float(hist_df["dxy"].dropna().iloc[-1]) if ("dxy" in hist_df.columns and hist_df["dxy"].dropna().shape[0] > 0) else 104.0
    try:
        r = requests.get(
            "https://api.frankfurter.dev/v1/latest?base=USD&symbols=EUR,JPY,GBP,CAD,SEK,CHF",
            timeout=5,
        )
        if r.ok:
            rt = r.json().get("rates", {})
            if all(c in rt for c in ("EUR", "JPY", "GBP", "CAD", "SEK", "CHF")):
                calc = (
                    50.14348112
                    * (rt["EUR"] ** 0.576)
                    * (rt["JPY"] ** 0.136)
                    * (rt["GBP"] ** 0.119)
                    * (rt["CAD"] ** 0.091)
                    * (rt["SEK"] ** 0.042)
                    * (rt["CHF"] ** 0.036)
                )
                if 70.0 < calc < 140.0:
                    dxy_val = round(calc, 2)
    except Exception:
        pass
    out["dxy"] = dxy_val

    tips_val = 2.15
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10", timeout=6)
        if r.ok and "DFII10" in r.text[:40]:
            fdf = pd.read_csv(io.StringIO(r.text))
            fdf.iloc[:, 1] = pd.to_numeric(fdf.iloc[:, 1], errors="coerce")
            valid = fdf.iloc[:, 1].dropna()
            if len(valid):
                tips_val = round(float(valid.iloc[-1]), 2)
    except Exception:
        pass
    out["tips"] = tips_val
    return out


# ==============================================================================
# 4. QUANTITATIVE FORECASTING ENGINE (NON-OVERLAPPING 2W, EWMA, RSI14, MACRO)
# ==============================================================================
def wilder_rsi14(values: np.ndarray) -> float:
    if len(values) < 15:
        return 50.0
    diffs = np.diff(values)
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)
    ag = float(np.mean(gains[:14]))
    al = float(np.mean(losses[:14]))
    for i in range(14, len(diffs)):
        ag = (ag * 13.0 + float(gains[i])) / 14.0
        al = (al * 13.0 + float(losses[i])) / 14.0
    if al < 1e-12:
        return 100.0
    return round(100.0 - 100.0 / (1.0 + ag / al), 1)


def causal_ewma_z(rets: np.ndarray, lam: float = 0.75) -> np.ndarray:
    n = len(rets)
    if n < 8:
        return np.zeros(n)
    v = float(np.var(rets[:6]))
    vols = np.empty(n)
    vols[:6] = math.sqrt(max(v, 1e-6))
    for k in range(6, n):
        v = lam * v + (1.0 - lam) * float(rets[k - 1] ** 2)
        vols[k] = math.sqrt(max(v, 1e-6))
    return rets / vols


def build_non_overlapping_2w(series: pd.Series) -> pd.DataFrame:
    s = series.dropna().sort_index()
    n = len(s)
    step = 10
    idxs = list(range(n - 1, -1, -step))[::-1]
    if len(idxs) < 8:
        return pd.DataFrame()
    rows = []
    vals = s.values
    dates = s.index
    for i in range(1, len(idxs)):
        i0, i1 = idxs[i - 1], idxs[i]
        log_ret = math.log(vals[i1] / vals[i0])
        pct_ret = (vals[i1] / vals[i0] - 1.0) * 100.0
        mid = vals[(i0 + i1) // 2]
        mid_dev = math.log(mid / math.sqrt(vals[i0] * vals[i1]))
        rsi_end = wilder_rsi14(vals[max(0, i1 - 30) : i1 + 1])
        rows.append(
            {
                "from_dt": dates[i0].date(),
                "to_dt": dates[i1].date(),
                "p0": float(vals[i0]),
                "p1": float(vals[i1]),
                "log_ret": log_ret,
                "pct_ret": pct_ret,
                "mid_dev": mid_dev,
                "rsi": rsi_end,
            }
        )
    out = pd.DataFrame(rows)
    out["z"] = causal_ewma_z(out["log_ret"].values)
    return out


def extract_dynamic_past_years(series: pd.Series, ref_date: date) -> List[Dict]:
    s = series.dropna().sort_index()
    cur_jy, cur_jm, cur_jd = g2j(ref_date.year, ref_date.month, ref_date.day)
    results = []

    for jy in range(1400, cur_jy):
        end_g = j2g(jy, cur_jm, cur_jd)
        start_g = end_g - timedelta(days=14)
        next_end_g = end_g + timedelta(days=14)

        win = s[(s.index.date >= start_g) & (s.index.date <= end_g)]
        if len(win) < 4:
            continue

        fut = s[(s.index.date > end_g) & (s.index.date <= next_end_g)]
        next_pct = None
        if len(fut) >= 1:
            next_pct = (float(fut.iloc[-1]) / float(win.iloc[-1]) - 1.0) * 100.0

        t0 = win.index[0].date()
        span = max(1, (win.index[-1].date() - t0).days)
        base_px = float(win.iloc[0])
        pts = [
            (
                ((d.date() - t0).days / span) * 14.0,
                (float(px) / base_px - 1.0) * 100.0,
                float(px),
                d.date(),
            )
            for d, px in win.items()
        ]
        results.append(
            {
                "jy": jy,
                "gy": end_g.year,
                "start_g": start_g,
                "end_g": end_g,
                "past_pct": (float(win.iloc[-1]) / base_px - 1.0) * 100.0,
                "next_pct": next_pct,
                "pts": pts,
            }
        )
    return results


def evaluate_metal(
    m: str,
    hist_df: pd.DataFrame,
    live: Dict[str, float],
    pmi_china: float,
) -> Dict:
    s = hist_df[m].dropna().sort_index()
    vals = s.values
    last_close = float(vals[-1])
    spot = float(live.get(m, last_close))
    day_chg = (spot / last_close - 1.0) * 100.0

    past_win = s.iloc[-11:].copy()
    past_2w_ret = (float(past_win.iloc[-1]) / float(past_win.iloc[0]) - 1.0) * 100.0
    rsi_now = wilder_rsi14(vals[-45:])

    ref_dt = past_win.index[-1].date()
    past_years = extract_dynamic_past_years(s, ref_dt)
    valid_next = [y["next_pct"] for y in past_years if y["next_pct"] is not None]
    seas_up = sum(1 for x in valid_next if x > 0)
    p_seas = (seas_up + 4.0) / (len(valid_next) + 8.0)

    bw = build_non_overlapping_2w(s)
    t = len(bw)
    z = bw["z"].values
    r = bw["log_ret"].values
    md = bw["mid_dev"].values
    rsis = bw["rsi"].values

    def feat(k: int) -> np.ndarray:
        return np.array(
            [
                z[k],
                (z[k] + z[k - 1]) / math.sqrt(2.0),
                z[k] - z[k - 1],
                md[k] * 18.0,
                (rsis[k] - 50.0) / 20.0,
            ],
            dtype=float,
        )

    f_cur = feat(t - 1)
    scales = np.array([1.2, 1.4, 1.8, 1.5, 1.6], dtype=float)

    w_sum, y_sum = 10.0, 5.0
    kw_sum, ky_sum = 0.0, 0.0
    candidates = []

    for k in range(2, t - 1):
        wt = 0.97 ** ((t - 2) - k)
        w_sum += wt
        if r[k + 1] > 0:
            y_sum += wt
        dist = float(np.linalg.norm((f_cur - feat(k)) / scales))
        kw = math.exp(-0.5 * dist * dist)
        kw_sum += kw
        if r[k + 1] > 0:
            ky_sum += kw
        sim = int(max(30, min(99, round(math.exp(-0.24 * dist * dist) * 100.0))))
        candidates.append(
            {
                "k": k,
                "dist": dist,
                "sim": sim,
                "from_dt": bw.iloc[k]["from_dt"],
                "to_dt": bw.iloc[k]["to_dt"],
                "prev_pct": float(bw.iloc[k]["pct_ret"]),
                "next_pct": float(bw.iloc[k + 1]["pct_ret"]),
            }
        )

    p_prior = y_sum / w_sum
    p_kernel = ky_sum / max(kw_sum, 1e-9)

    candidates.sort(key=lambda x: x["dist"])
    top4 = []
    for c in candidates:
        if all(abs(c["k"] - chosen["k"]) >= 2 for chosen in top4):
            top4.append(c)
        if len(top4) == 4:
            break

    rsi_tilt = -0.035 * math.tanh((rsi_now - 50.0) / 15.0)
    tips_z = -max(-1.0, min(1.0, (live["tips"] - 1.80) / 1.20))
    dxy_z = -max(-1.0, min(1.0, (live["dxy"] - 101.0) / 5.0))
    pmi_z = max(-1.0, min(1.0, (pmi_china - 50.0) / 2.0))
    gsr = live["xau"] / max(0.1, live["xag"])

    if m == "xau":
        macro_tilt = 0.032 * tips_z + 0.028 * dxy_z
    elif m == "xag":
        macro_tilt = 0.025 * tips_z + 0.025 * dxy_z + 0.015 * pmi_z + 0.015 * math.tanh((gsr - 78.0) / 10.0)
    else:
        macro_tilt = 0.038 * pmi_z + 0.022 * dxy_z

    p_base = 0.50 * p_prior + 0.30 * p_kernel + 0.20 * p_seas
    p_final = max(0.25, min(0.75, p_base + rsi_tilt + macro_tilt))
    up_pct = int(round(p_final * 100.0))
    dn_pct = 100 - up_pct

    sq_err, n_wf = 0.0, 0
    start_wf = max(15, t - 40)
    for ti in range(start_wf, t):
        fc = feat(ti - 1)
        ws, ys, kws, kys = 10.0, 5.0, 0.0, 0.0
        for k in range(2, ti - 1):
            wt = 0.97 ** ((ti - 2) - k)
            ws += wt
            if r[k + 1] > 0:
                ys += wt
            d_k = float(np.linalg.norm((fc - feat(k)) / scales))
            kw = math.exp(-0.5 * d_k * d_k)
            kws += kw
            if r[k + 1] > 0:
                kys += kw
        ph = max(0.25, min(0.75, 0.72 * (ys / ws) + 0.28 * (kys / max(kws, 1e-9))))
        y_true = 1.0 if r[ti] > 0 else 0.0
        sq_err += (ph - y_true) ** 2
        n_wf += 1

    return {
        "m": m,
        "meta": METALS_META[m],
        "spot": spot,
        "last_close": last_close,
        "day_chg": day_chg,
        "past_win": past_win,
        "past_2w_ret": past_2w_ret,
        "rsi": rsi_now,
        "past_years": past_years,
        "top4": top4,
        "up_pct": up_pct,
        "dn_pct": dn_pct,
        "brier": sq_err / max(1, n_wf),
        "n_periods": t,
    }


# ==============================================================================
# 5. CLEAN MOBILE-OPTIMIZED PLOTLY CHARTS (ZERO CLIPPED AXES ON MOBILE)
# ==============================================================================
def chart_past_2w(res: Dict) -> go.Figure:
    pw = res["past_win"]
    meta = res["meta"]
    dates_fa = [date_to_jalali_str(d.date(), short=True) for d in pw.index]
    vals = pw.values.astype(float)
    base = vals[0]
    hover = [
        f"<b>{date_to_jalali_str(d.date())}</b> ({d.strftime('%Y-%m-%d')})<br>"
        f"کلوز: <b>${v:,.{meta['dec']}f}</b> ({((v/base)-1)*100:+.2f}%)"
        for d, v in zip(pw.index, vals)
    ]

    fig = go.Figure()
    fig.add_hline(y=base, line_dash="dot", line_color="rgba(148,163,184,0.4)", line_width=1)
    fig.add_trace(
        go.Scatter(
            x=dates_fa,
            y=vals,
            mode="lines+markers",
            line=dict(color=meta["color"], width=2.8),
            marker=dict(size=5, color=meta["color"]),
            fill="tozeroy",
            fillcolor=f"rgba({int(meta['color'][1:3],16)},{int(meta['color'][3:5],16)},{int(meta['color'][5:7],16)},0.12)",
            text=hover,
            hoverinfo="text",
            showlegend=False,
        )
    )
    y_min, y_max = float(np.min(vals)), float(np.max(vals))
    pad = max((y_max - y_min) * 0.14, 1e-4)
    tick_fmt = ",.0f" if res["m"] == "xau" else (",.1f" if res["m"] == "xag" else ",.2f")
    fig.update_layout(
        title=dict(text="نمودار ۲ هفته گذشته از امروز", font=dict(size=12.5, color="#e2e8f0", family="Vazirmatn"), x=0.98, xanchor="right"),
        height=240,
        margin=dict(l=54, r=14, t=36, b=34),
        paper_bgcolor="#0b1222",
        plot_bgcolor="#0b1222",
        font=dict(family="Vazirmatn", size=10.5, color="#94a3b8"),
        xaxis=dict(showgrid=False, tickangle=0, nticks=4, automargin=True),
        yaxis=dict(
            range=[y_min - pad, y_max + pad],
            gridcolor="rgba(148,163,184,0.12)",
            tickprefix="$",
            tickformat=tick_fmt,
            side="left",
            automargin=True,
        ),
        hovermode="x unified",
        dragmode=False,
    )
    return fig


def chart_past_years(res: Dict) -> go.Figure:
    pw = res["past_win"]
    meta = res["meta"]
    t0 = pw.index[0].date()
    span = max(1, (pw.index[-1].date() - t0).days)
    base = float(pw.iloc[0])
    cur_x = [((d.date() - t0).days / span) * 14.0 for d in pw.index]
    cur_y = [(float(v) / base - 1.0) * 100.0 for v in pw.values]
    cur_jy = g2j(pw.index[-1].year, pw.index[-1].month, pw.index[-1].day)[0]

    fig = go.Figure()
    fig.add_hline(y=0, line_color="rgba(148,163,184,0.35)", line_width=1)

    past_palette = ["#64748b", "#94a3b8", "#a855f7", "#cbd5e1", "#e2e8f0"]
    for idx, yr in enumerate(res["past_years"]):
        xs = [p[0] for p in yr["pts"]]
        ys = [p[1] for p in yr["pts"]]
        nxt_txt = f"{yr['next_pct']:+.1f}%" if yr["next_pct"] is not None else "—"
        lbl = f"{to_fa(yr['jy'])} ({nxt_txt})"
        clr = past_palette[idx % len(past_palette)]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=lbl,
                line=dict(color=clr, width=1.5, dash="dot" if idx < len(res["past_years"]) - 1 else "dash"),
                hovertemplate=f"سال {to_fa(yr['jy'])}: %{{y:+.2f}}%<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=cur_x,
            y=cur_y,
            mode="lines+markers",
            name=f"{to_fa(cur_jy)} (امروز)",
            line=dict(color=meta["color"], width=3.0),
            marker=dict(size=5, color=meta["color"]),
            hovertemplate=f"امسال ({to_fa(cur_jy)}): %{{y:+.2f}}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text="همان ۲ هفته در سال‌های گذشته (مبنای ۰٪)", font=dict(size=12.5, color="#e2e8f0", family="Vazirmatn"), x=0.98, xanchor="right"),
        height=265,
        margin=dict(l=46, r=14, t=36, b=52),
        paper_bgcolor="#0b1222",
        plot_bgcolor="#0b1222",
        font=dict(family="Vazirmatn", size=10.5, color="#94a3b8"),
        xaxis=dict(
            showgrid=False,
            tickmode="array",
            tickvals=[0, 7, 14],
            ticktext=["روز ۰", "روز ۷", "امروز (۱۴)"],
            automargin=True,
        ),
        yaxis=dict(
            gridcolor="rgba(148,163,184,0.12)",
            ticksuffix="%",
            tickformat="+.0f",
            side="left",
            automargin=True,
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=9.5)),
        hovermode="x unified",
        dragmode=False,
    )
    return fig


# ==============================================================================
# 6. MAIN MINIMAL MOBILE APPLICATION
# ==============================================================================
def main() -> None:
    if "pmi_china" not in st.session_state:
        st.session_state["pmi_china"] = 49.4

    dt_lbl = live_date_labels()
    c_hdr, c_btn = st.columns([3.3, 1.1])
    with c_hdr:
        render_html(
            f"""
            <div class="mp-top">
              <div class="mp-row">
                <div>
                  <span style="font-size:17px;font-weight:900">فلزات پرو v8</span>
                  <span class="mut" style="font-size:11px;margin-right:6px">پویا · ۱۴۰۰ تا امروز</span>
                </div>
                <span class="mp-pill"><span class="mp-dot"></span>زنده</span>
              </div>
              <div class="mp-meta">
                <span>{dt_lbl['jalali']}</span>
                <span class="ltr" style="color:#38bdf8">{dt_lbl['greg']}</span>
                <span class="up">{dt_lbl['clock']}</span>
              </div>
            </div>
            """
        )
    with c_btn:
        render_html("<div style='height:4px'></div>")
        if st.button("🔄 بروزرسانی", type="primary"):
            st.cache_data.clear()
            st.rerun()

    with st.spinner("دریافت نرخ لحظه‌ای و داده‌های واقعی روزانه ۱۴۰۰ تا امروز..."):
        hist_df, hist_src = load_real_daily_history()
        if hist_df.empty:
            st.error("اتصال به منابع داده جهانی برقرار نشد. لطفاً اینترنت را بررسی کرده و روی بروزرسانی بزنید.")
            return
        live = fetch_live_spot(hist_df)

    evals = {m: evaluate_metal(m, hist_df, live, st.session_state["pmi_china"]) for m in ("xau", "xag", "cu")}

    # PART 1: LIVE SPOT RATES (Flattened HTML -> ZERO code block glitches!)
    rate_cards_html = []
    for m in ("xau", "xag", "cu"):
        r = evals[m]
        meta = r["meta"]
        chg_cls = "up" if r["day_chg"] >= 0 else "dn"
        if m == "cu":
            main_px = f"${fmt_dec(r['spot'], 2)}/lb"
            cu_mt = fmt_dec(r["spot"] * LB_TO_MT, 0)
            cu_oz = fmt_dec(r["spot"] / LB_TO_TOZ, 3)
            sub_px = f"${cu_mt}/تن · ${cu_oz}/اونس"
        else:
            main_px = f"${fmt_dec(r['spot'], 2)}"
            sub_px = f"کلوز قبل: ${fmt_dec(r['last_close'], 2)}"
        rate_cards_html.append(
            f'<div class="mp-rate-card {meta["css"]}">'
            f'<div class="mp-row">'
            f'<span style="font-size:11.5px;font-weight:800;color:{meta["color"]}">{meta["name"]}</span>'
            f'<span class="{chg_cls} b" style="font-size:11.5px">{fmt_pct(r["day_chg"], 2)}</span>'
            f'</div>'
            f'<div class="ltr b" style="font-size:20px;margin:3px 0">{main_px}</div>'
            f'<div class="mut" style="font-size:11px">{sub_px}</div>'
            f'</div>'
        )
    render_html(f'<div class="mp-rates">{"".join(rate_cards_html)}</div>')

    choice = st.radio(
        "فاز نمایش",
        options=["همه ۳ فاز", "طلا", "نقره", "مس"],
        horizontal=True,
        label_visibility="collapsed",
    )
    phase_map = {"همه ۳ فاز": ["xau", "xag", "cu"], "طلا": ["xau"], "نقره": ["xag"], "مس": ["cu"]}
    selected_metals = phase_map[choice]

    for m in selected_metals:
        r = evals[m]
        meta = r["meta"]
        p2w_cls = "up" if r["past_2w_ret"] >= 0 else "dn"

        render_html(
            f"""
            <div class="mp-card">
              <div class="mp-row">
                <span style="font-size:15.5px;font-weight:900;color:{meta['color']}">{meta['name']}</span>
                <span class="mut" style="font-size:11.5px;font-weight:800">
                  ۲ هفته اخیر: <span class="{p2w_cls}">{fmt_pct(r['past_2w_ret'], 2)}</span>
                  &nbsp;|&nbsp; RSI(14): <span style="color:#f8fafc">{fmt_dec(r['rsi'], 1)}</span>
                </span>
              </div>
              <div class="mp-fc-box">
                <div class="mp-fc-nums">
                  <span class="up">احتمال صعود: {to_fa(r['up_pct'])}٪</span>
                  <span class="dn">احتمال نزول: {to_fa(r['dn_pct'])}٪</span>
                </div>
                <div class="mp-fc-track">
                  <div class="mp-fc-up" style="width:{r['up_pct']}%"></div>
                  <div class="mp-fc-dn" style="width:{r['dn_pct']}%"></div>
                  <div class="mp-fc-mid"></div>
                </div>
              </div>
            </div>
            """
        )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(chart_past_2w(r), use_container_width=True, config={"displayModeBar": False})
        with col2:
            st.plotly_chart(chart_past_years(r), use_container_width=True, config={"displayModeBar": False})

        an_cells = []
        for a in r["top4"]:
            nc = "up" if a["next_pct"] >= 0 else "dn"
            an_cells.append(
                f'<div class="mp-an-cell">'
                f'<div class="mp-row">'
                f'<span class="b">{date_to_jalali_str(a["to_dt"])}</span>'
                f'<span class="mut">{to_fa(a["sim"])}٪</span>'
                f'</div>'
                f'<div class="mp-row" style="margin-top:4px">'
                f'<span class="mut">قبل: {fmt_pct(a["prev_pct"], 1)}</span>'
                f'<span class="{nc} b">{fmt_pct(a["next_pct"], 1)}</span>'
                f'</div>'
                f'</div>'
            )
        render_html(
            f'<div class="mp-an-wrap">'
            f'<div class="mp-row" style="font-size:11px;color:#94a3b8;font-weight:800">'
            f'<span>تطبیق با ۴ دوره تاریخی شبیه‌ترین (۱۴۰۰ تا امروز · {to_fa(r["n_periods"])} دوره واقعی)</span>'
            f'<span>بازده ۲ هفته بعد</span>'
            f'</div>'
            f'<div class="mp-an-grid">{"".join(an_cells)}</div>'
            f'</div>'
        )

    with st.expander("⚙️ تنظیمات کلان و راستی‌آزمایی داده"):
        new_pmi = st.number_input("PMI تولیدی رسمی چین", min_value=35.0, max_value=65.0, value=float(st.session_state["pmi_china"]), step=0.1)
        if new_pmi != st.session_state["pmi_china"]:
            st.session_state["pmi_china"] = new_pmi
            st.rerun()

        gsr = live["xau"] / max(0.1, live["xag"])
        st.caption(
            f"منبع تاریخچه: {hist_src} ({to_fa(len(hist_df))} روز معاملاتی بدون تعطیلات) | "
            f"DXY زنده: {fmt_dec(live['dxy'], 2)} | TIPS 10Y: {fmt_dec(live['tips'], 2)}٪ | GSR: {fmt_dec(gsr, 1)}"
        )
        st.caption(
            f"امتیاز کالیبراسیون Brier غیرهم‌پوشان ۲ هفته‌ای (مرز تصادفی 0.2500): "
            f"طلا {evals['xau']['brier']:.4f} | نقره {evals['xag']['brier']:.4f} | مس {evals['cu']['brier']:.4f}"
        )


if __name__ == "__main__":
    main()
