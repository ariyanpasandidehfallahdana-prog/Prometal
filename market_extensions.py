# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v9.1 Final (Verified Export)
"""
market_extensions.py
فایل هفتم پروژه MetalsPro Quant v9.1:
1. ویژگی‌های کلان جدید برای مدل رگرسیون لجستیک L2 (کاملاً علّی و بدون Data Leakage):
   - compute_etf_flow_series(metal, target_index):
     دریافت OHLCV واقعی GLD (طلا)، SLV (نقره) و CPER (مس) از yfinance و محاسبه
     شاخص Chaikin Money Flow (۲۰ روزه) به‌عنوان پروکسی جریان نقدینگی ETF.
   - compute_comex_lme_spread_series(cu_close, target_index):
     دریافت سری واقعی PCOPPUSDM از FRED (با انتقال علّی +۱ ماهه برای منع Look-Ahead)
     و محاسبه شکاف قیمتی COMEX-LME (تبدیل HG=F به دلار بر تن منهای مرجع LME
     با ffill محدود به ۶۵ روز معاملاتی و بدون درون‌یابی خطی).
2. موتور بازار داخلی ایران و فیلتر هزینه مبادله (render_iran_market_tab):
   - دریافت نرخ دلار آزاد و طلای ۱۸ عیار از TGJU با Fallback ایمن، همگام‌سازی هوشمند
     نرخ‌های داخلی با تغییر دلار آزاد و قابلیت ویرایش دستی مستقل هر فیلد
   - محاسبه ارزش ذاتی و درصد حباب لحظه‌ای (طلای ۱۸ عیار، سکه امامی، نقره ۹۹۹، گواهی مس)
   - ماتریس هزینه رفت‌وبرگشت ابزارهای ایران (صندوق طلا ۰.۲۴٪، صندوق نقره ۰.۴۸٪،
     گواهی مس ۰.۵۵٪، آبشده ۱.۵٪، نقره فیزیکی ۱۵٪، طلای نو ۲۵٪) و اعمال شرط
     اقتصادی «بازده مورد انتظار > ۲.۵ برابر هزینه معامله»
   - کارت مستقل آربیتراژ GSR با نقطه سربه‌سر اختصاصی هر ابزار (بدون باگ Shadowing)
   - پایشگر وزن واقعی سبد با لحاظ نقدینگی تومانی + هشدار فرسایش تورمی ریال
"""

from __future__ import annotations

import io
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

from data_pipeline import LB_TO_MT, LONG_START_DATE
from jalali_utils import fmt_dec, fmt_pct, to_fa

try:
    import yfinance as yf
except Exception:
    yf = None

TROY_OZ_GRAMS = 31.1034768
EMAMI_COIN_WEIGHT_G = 8.133
EMAMI_COIN_PURITY = 0.90
GOLD_18K_PURITY = 0.75
SILVER_999_PURITY = 0.999
LB_PER_KG = 2.20462262

# حباب منطقی پایه برای همگام‌سازی خودکار نرخ‌های داخلی در حالت Fallback یا بازمحاسبه دستی
DEFAULT_BUBBLE_G18_PCT = 2.0
DEFAULT_BUBBLE_EMAMI_PCT = 12.0
DEFAULT_BUBBLE_AG999_PCT = 15.0
DEFAULT_BUBBLE_CU_IME_PCT = 3.0

# ETF مرجع هر فلز (منبع اول + Fallback)
ETF_TICKERS_BY_METAL: Dict[str, List[str]] = {
    "xau": ["GLD", "IAU"],
    "xag": ["SLV", "SIVR"],
    "cu": ["CPER", "COPX"],
}

# ماتریس دقیق هزینه رفت‌وبرگشت ابزارهای معاملاتی بازار ایران
IRAN_INSTRUMENTS: List[Dict] = [
    {
        "id": "gold_etf",
        "metal": "xau",
        "name": "صندوق طلای بورس (ETF)",
        "category": "بورسی",
        "rt_cost_pct": 0.24,
        "note": "کارمزد رفت‌وبرگشت ۰.۲۴٪ · نقدشوندگی بالا و مناسب نوسان‌گیری کوتاه‌مدت",
    },
    {
        "id": "silver_etf",
        "metal": "xag",
        "name": "صندوق نقره بورس (مانند نقرا)",
        "category": "بورسی",
        "rt_cost_pct": 0.48,
        "note": "اصطکاک و کارمزد رفت‌وبرگشت ۰.۴۸٪ · ابزار بهینه برای آربیتراژ GSR",
    },
    {
        "id": "copper_ime",
        "metal": "cu",
        "name": "گواهی سپرده مس کاتد بورس کالا (CD1COP0001)",
        "category": "بورسی",
        "rt_cost_pct": 0.55,
        "note": "کارمزد رفت‌وبرگشت + هزینه انبارداری ۲ هفته‌ای ≈ ۰.۵۵٪ (خرید خرد از ۱ کیلوگرم)",
    },
    {
        "id": "gold_melted",
        "metal": "xau",
        "name": "طلای آبشده نقدی",
        "category": "فیزیکی/بنکداری",
        "rt_cost_pct": 1.50,
        "note": "اسپرد رفت‌وبرگشت ۱.۵۰٪ · مناسب افق میان‌مدت",
    },
    {
        "id": "silver_phys",
        "metal": "xag",
        "name": "نقره فیزیکی ۹۹۹ (شمش/ساچمه)",
        "category": "فیزیکی خرد",
        "rt_cost_pct": 15.00,
        "note": "اسپرد و حباب فیزیکی ۱۵.۰٪ (بازه ۱۰ تا ۲۰٪) · نامناسب برای نوسان‌گیری ۲ هفته‌ای",
    },
    {
        "id": "gold_new18",
        "metal": "xau",
        "name": "طلای نو ۱۸ عیار (زینتی)",
        "category": "فیزیکی خرد",
        "rt_cost_pct": 25.00,
        "note": "اجرت ساخت + سود فروشنده + مالیات ۱۰٪ روی اجرت/سود + اسپرد فروش ≈ ۲۵.۰٪",
    },
]


def _render_html(html: str) -> None:
    compact = "".join(line.strip() for line in html.splitlines())
    st.markdown(compact, unsafe_allow_html=True)


# ==============================================================================
# 1. ویژگی‌های کلان جدید برای مدل لجستیک L2 (کاملاً علّی و بدون Data Leakage)
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_etf_ohlcv(ticker: str, start: str = LONG_START_DATE) -> pd.DataFrame:
    """دریافت OHLCV واقعی روزهای معاملاتی برای ETF مرجع از Yahoo Finance."""
    if yf is None:
        return pd.DataFrame()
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
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw.copy()
        df.index = pd.to_datetime(df.index, errors="coerce")
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        df = df[~df.index.isna()]
        df = df[df.index.dayofweek < 5]
        df = df[~df.index.duplicated(keep="last")].sort_index()

        for col in ("High", "Low", "Close", "Volume"):
            if col not in df.columns:
                return pd.DataFrame()
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["High", "Low", "Close"]).copy()
        df["Volume"] = df["Volume"].fillna(0.0)
        return df[["High", "Low", "Close", "Volume"]] if len(df) >= 40 else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _calc_chaikin_money_flow_20d(df: pd.DataFrame) -> pd.Series:
    """
    محاسبه دقیق شاخص Chaikin Money Flow (۲۰ روزه) — کاملاً علّی:
      MFM_t = ((Close_t - Low_t) - (High_t - Close_t)) / (High_t - Low_t)
      MFV_t = MFM_t * Volume_t
      CMF_20(t) = sum_{i=t-19..t}(MFV_i) / sum_{i=t-19..t}(Volume_i)
    """
    if df is None or df.empty:
        return pd.Series(dtype=float)

    hl = (df["High"] - df["Low"]).replace(0.0, np.nan)
    mfm = (((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / hl).fillna(0.0).clip(-1.0, 1.0)
    vol = df["Volume"].clip(lower=0.0)
    mfv = mfm * vol

    vol_sum = vol.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    mfv_sum = mfv.rolling(20, min_periods=10).sum()
    return (mfv_sum / vol_sum).clip(-1.0, 1.0)


def compute_etf_flow_series(
    metal: str,
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """
    دریافت OHLCV واقعی GLD (طلا)، SLV (نقره) و CPER (مس) از yfinance و محاسبه
    شاخص Chaikin Money Flow (۲۰ روزه) به‌عنوان پروکسی جریان نقدینگی ETF.
    - هم‌ترازی با target_index صرفاً با ffill محدود (حداکثر ۵ روز) و بدون درون‌یابی خطی.
    - مقادیر پیش از تأسیس ETF یا در صورت قطع موقت منبع با ۰.۰ (خنثی) پر می‌شوند.
    """
    out = pd.Series(np.nan, index=target_index, dtype=float)
    tickers = ETF_TICKERS_BY_METAL.get(metal, [])

    for tk in tickers:
        etf_df = _fetch_etf_ohlcv(tk, start=LONG_START_DATE)
        if not etf_df.empty:
            cmf = _calc_chaikin_money_flow_20d(etf_df)
            aligned = cmf.reindex(target_index).ffill(limit=5)
            out = out.combine_first(aligned)

    out = out.fillna(0.0).clip(-1.0, 1.0)
    out.name = "etf_flow_20d"
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fred_lme_copper_series(start: str = LONG_START_DATE) -> Tuple[pd.Series, str]:
    """
    دریافت سری تاریخی واقعی قیمت جهانی مس از FRED (شناسه PCOPPUSDM، بر حسب دلار بر تن متریک).
    """
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PCOPPUSDM"
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if r.ok and "PCOPPUSDM" in r.text[:60]:
            fdf = pd.read_csv(io.StringIO(r.text))
            d_col, v_col = fdf.columns[0], fdf.columns[1]
            fdf[d_col] = pd.to_datetime(fdf[d_col], errors="coerce")
            fdf[v_col] = pd.to_numeric(fdf[v_col], errors="coerce")
            s = (
                fdf.dropna(subset=[d_col, v_col])
                .set_index(d_col)[v_col]
                .sort_index()
            )
            s = s[s.index >= pd.Timestamp(start) - pd.DateOffset(months=2)]
            if len(s) >= 24:
                s.name = "pcoppusdm"
                return s, "FRED (PCOPPUSDM · LME واقعی)"
    except Exception:
        pass
    return pd.Series(dtype=float, name="pcoppusdm"), "ناموفق"


def _compute_raw_comex_lme_spread(
    cu_close: pd.Series,
    target_index: pd.DatetimeIndex,
) -> Tuple[pd.Series, pd.Series, str]:
    """
    محاسبه علّی شکاف قیمتی COMEX-LME بدون درون‌یابی خطی و بدون Look-Ahead Bias:
    - تبدیل HG=F (دلار بر پوند) به دلار بر تن متریک: comex_mt = cu_close * 2204.62262
    - انتقال علّی +۱ ماهه روی سری ماهانه FRED PCOPPUSDM تا میانگین ماه M صرفاً از ماه M+1 دیده شود
    - هم‌ترازی روزانه با ffill محدود (limit=65 روز معاملاتی برای پوشش تأخیر انتشار ماهانه؛ صفر درون‌یابی خطی)
    """
    if cu_close is None or cu_close.dropna().empty:
        zeros = pd.Series(0.0, index=target_index)
        return zeros, zeros, "ناموفق"

    cu_s = cu_close.dropna().astype(float)
    # اطمینان از واحد دلار بر پوند پیش از تبدیل به تن متریک
    if float(cu_s.median()) > 100.0:
        cu_s = cu_s / 100.0

    comex_mt = (cu_s * LB_TO_MT).reindex(target_index).ffill(limit=5)
    lme_monthly, lme_src = fetch_fred_lme_copper_series(start=LONG_START_DATE)

    if not lme_monthly.empty:
        # انتقال علّی یک‌ماهه: میانگین ماه M در روز اول ماه M+1 در دسترس قرار می‌گیرد
        lme_causal = lme_monthly.copy()
        lme_causal.index = lme_causal.index + pd.DateOffset(months=1)
        lme_aligned = lme_causal.reindex(target_index, method="ffill", limit=65)
        spread_usd_mt = comex_mt - lme_aligned
        spread_pct = (spread_usd_mt / lme_aligned.replace(0.0, np.nan)) * 100.0
        return spread_usd_mt, spread_pct, lme_src

    # Fallback علّی در صورت قطعی موقت FRED: اختلاف با میانگین ۲۲ روز معاملاتی قبل
    lme_fallback = comex_mt.rolling(22, min_periods=15).mean().shift(1)
    spread_usd_mt = comex_mt - lme_fallback
    spread_pct = (spread_usd_mt / lme_fallback.replace(0.0, np.nan)) * 100.0
    return spread_usd_mt, spread_pct, "فالبک علّی (میانگین ۲۲ روزه COMEX)"


def compute_comex_lme_spread_series(
    cu_close: pd.Series,
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """
    ویژگی علّی شکاف قیمتی COMEX-LME برای تزریق به ماتریس مدل لجستیک L2:
    - تبدیل HG=F به دلار بر تن منهای مرجع LME (PCOPPUSDM از FRED) با ffill محدود (۶۵ روزه) و بدون درون‌یابی.
    - استانداردسازی علّی ۶۰ روزه (Z-Score) روی شکاف درصدی برای ایستایی آماری در بازه ۲۰۰۶ تا امروز.
    """
    _, spread_pct, _ = _compute_raw_comex_lme_spread(cu_close, target_index)
    roll_mean = spread_pct.rolling(60, min_periods=30).mean()
    roll_std = spread_pct.rolling(60, min_periods=30).std().replace(0.0, np.nan)
    spread_z = ((spread_pct - roll_mean) / roll_std).clip(-3.5, 3.5).fillna(0.0)
    spread_z.name = "comex_lme_spread"
    return spread_z


def get_live_extension_snapshot(master_data: Dict) -> Dict:
    """آخرین مقادیر واقعی جریان ETFها و شکاف COMEX-LME برای نمایش در رابط کاربری."""
    closes = master_data.get("closes", pd.DataFrame())
    idx = closes.index if not closes.empty else pd.DatetimeIndex([])
    out: Dict = {
        "etf_flow": {"xau": 0.0, "xag": 0.0, "cu": 0.0},
        "spread_usd_mt": None,
        "spread_pct": None,
        "lme_source": "ناموفق",
    }
    if len(idx) == 0:
        return out

    for m in ("xau", "xag", "cu"):
        s = compute_etf_flow_series(m, idx)
        out["etf_flow"][m] = float(s.iloc[-1]) if len(s) else 0.0

    cu_df = master_data.get("ohlcv", {}).get("cu", pd.DataFrame())
    if not cu_df.empty:
        sp_usd, sp_pct, lme_src = _compute_raw_comex_lme_spread(cu_df["Close"], idx)
        out["lme_source"] = lme_src
        valid_u = sp_usd.dropna()
        valid_p = sp_pct.dropna()
        if not valid_u.empty and not valid_p.empty:
            out["spread_usd_mt"] = float(valid_u.iloc[-1])
            out["spread_pct"] = float(valid_p.iloc[-1])

    return out


# ==============================================================================
# 2. دریافت امن نرخ‌های داخلی ایران با Fallback (ایمن در برابر محدودیت IP کلود)
# ==============================================================================
def safe_parse_rial_to_toman(raw_val: object) -> Optional[float]:
    """
    پاکسازی اعشاری ایمن برای تبدیل ریال به تومان:
    نقطه اعشار حفظ می‌شود (رفع کامل باگ Regex نسخه v2 که قیمت اعشاری را ۱۰ برابر می‌کرد).
    """
    if raw_val is None:
        return None
    s = str(raw_val).strip().replace(",", "").replace("٬", "")
    s = s.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"))
    m = re.search(r"\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        val_rial = float(m.group(0))
        return val_rial / 10.0 if val_rial > 0 else None
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_iran_rates_with_fallback() -> Dict[str, object]:
    """
    تلاش غیرمسدودکننده برای دریافت نرخ دلار آزاد، طلای ۱۸ عیار، سکه امامی و نقره ۹۹۹.
    در صورت محدودیت IP روی سرور Streamlit Community Cloud، بدون خطا به حالت Fallback دستی برمی‌گردد.
    """
    out: Dict[str, object] = {
        "usd_toman": None,
        "gold18_toman": None,
        "emami_toman": None,
        "silver999_toman": None,
        "source": "ورودی دستی / برآورد ذاتی (Fallback)",
        "live_ok": False,
    }

    endpoints = [
        ("https://call1.tgju.org/ajax.json", "TGJU Live"),
        ("https://call3.tgju.org/ajax.json", "TGJU Mirror"),
    ]
    for url, src_name in endpoints:
        try:
            r = requests.get(url, timeout=4, headers={"User-Agent": "Mozilla/5.0"})
            if not r.ok:
                continue
            current = r.json().get("current", {})
            if not isinstance(current, dict):
                continue

            usd = safe_parse_rial_to_toman(current.get("price_dollar_rl", {}).get("p"))
            g18 = safe_parse_rial_to_toman(current.get("geram18", {}).get("p"))
            emami = safe_parse_rial_to_toman(current.get("sekee", {}).get("p"))
            ag999 = safe_parse_rial_to_toman(current.get("silver_999", {}).get("p"))

            if usd and usd > 10_000:
                out["usd_toman"] = usd
            if g18 and g18 > 100_000:
                out["gold18_toman"] = g18
            if emami and emami > 1_000_000:
                out["emami_toman"] = emami
            if ag999 and ag999 > 1_000:
                out["silver999_toman"] = ag999

            if out["usd_toman"] or out["gold18_toman"]:
                out["source"] = src_name
                out["live_ok"] = True
                return out
        except Exception:
            continue

    return out


# ==============================================================================
# 3. رابط کاربری تب سوم: 🇮🇷 بازار ایران، حباب و فیلتر هزینه مبادله
# ==============================================================================
def render_iran_market_tab(master_data: Dict, quotes: Dict, evals: Dict[str, Dict]) -> None:
    """رندر کامل تب بازار داخلی ایران، حباب، فیلتر هزینه مبادله ۲.۵ برابری و آربیتراژ GSR."""
    xau_usd = float(quotes.get("xau", {}).get("price", 0.0))
    xag_usd = float(quotes.get("xag", {}).get("price", 0.0))
    cu_lb_usd = float(quotes.get("cu", {}).get("price", 0.0))

    iran_live = fetch_iran_rates_with_fallback()
    live_ok = bool(iran_live.get("live_ok"))

    def _clamp(val: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, val)))

    def _estimate_local_rates(usd_val: float) -> Tuple[float, float, float, float]:
        """برآورد نرخ‌های داخلی بر پایه دلار آزاد + نرخ جهانی فعلی + حباب منطقی پایه."""
        intr_g18_v = (
            (xau_usd / TROY_OZ_GRAMS) * GOLD_18K_PURITY * usd_val
            if xau_usd > 0
            else 8_000_000.0
        )
        intr_coin_v = (
            (xau_usd / TROY_OZ_GRAMS) * EMAMI_COIN_WEIGHT_G * EMAMI_COIN_PURITY * usd_val
            if xau_usd > 0
            else 85_000_000.0
        )
        intr_ag_v = (
            (xag_usd / TROY_OZ_GRAMS) * SILVER_999_PURITY * usd_val
            if xag_usd > 0
            else 120_000.0
        )
        intr_cu_v = cu_lb_usd * LB_PER_KG * usd_val if cu_lb_usd > 0 else 1_100_000.0

        est_g18 = _clamp(round(intr_g18_v * (1.0 + DEFAULT_BUBBLE_G18_PCT / 100.0), -3), 100_000.0, 300_000_000.0)
        est_emami = _clamp(round(intr_coin_v * (1.0 + DEFAULT_BUBBLE_EMAMI_PCT / 100.0), -4), 1_000_000.0, 3_000_000_000.0)
        est_ag999 = _clamp(round(intr_ag_v * (1.0 + DEFAULT_BUBBLE_AG999_PCT / 100.0), -2), 1_000.0, 20_000_000.0)
        est_cu_ime = _clamp(round(intr_cu_v * (1.0 + DEFAULT_BUBBLE_CU_IME_PCT / 100.0), -3), 10_000.0, 80_000_000.0)
        return est_g18, est_emami, est_ag999, est_cu_ime

    # مقادیر پیش‌فرض هم‌ساز با نرخ جهانی فعلی در صورت فعال بودن حالت Fallback
    def_usd = _clamp(
        float(iran_live["usd_toman"]) if iran_live.get("usd_toman") else 100_000.0,
        10_000.0,
        3_000_000.0,
    )
    est_g18_def, est_emami_def, est_ag999_def, est_cu_ime_def = _estimate_local_rates(def_usd)

    def_g18 = _clamp(
        float(iran_live["gold18_toman"]) if iran_live.get("gold18_toman") else est_g18_def,
        100_000.0,
        300_000_000.0,
    )
    def_emami = _clamp(
        float(iran_live["emami_toman"]) if iran_live.get("emami_toman") else est_emami_def,
        1_000_000.0,
        3_000_000_000.0,
    )
    def_ag999 = _clamp(
        float(iran_live["silver999_toman"]) if iran_live.get("silver999_toman") else est_ag999_def,
        1_000.0,
        20_000_000.0,
    )
    def_cu_ime = est_cu_ime_def

    # مقداردهی اولیه کلیدهای st.session_state پیش از ساخت ویجت‌ها برای همگام‌سازی بدون تداخل
    if "iran_usd_toman" not in st.session_state:
        st.session_state["iran_usd_toman"] = float(def_usd)
    if "iran_g18_market" not in st.session_state:
        st.session_state["iran_g18_market"] = float(def_g18)
    if "iran_emami_market" not in st.session_state:
        st.session_state["iran_emami_market"] = float(def_emami)
    if "iran_ag999_market" not in st.session_state:
        st.session_state["iran_ag999_market"] = float(def_ag999)
    if "iran_cu_ime_market" not in st.session_state:
        st.session_state["iran_cu_ime_market"] = float(def_cu_ime)
    if "iran_monthly_infl" not in st.session_state:
        st.session_state["iran_monthly_infl"] = 4.6
    if "iran_auto_sync_rates" not in st.session_state:
        # در حالت Fallback به‌صورت پیش‌فرض فعال است تا تغییر دلار حباب منفی غلط ایجاد نکند
        st.session_state["iran_auto_sync_rates"] = not live_ok

    def _sync_local_rates_from_usd() -> None:
        cur_usd = float(st.session_state.get("iran_usd_toman", def_usd))
        g18_v, emami_v, ag_v, cu_v = _estimate_local_rates(cur_usd)
        st.session_state["iran_g18_market"] = g18_v
        st.session_state["iran_emami_market"] = emami_v
        st.session_state["iran_ag999_market"] = ag_v
        st.session_state["iran_cu_ime_market"] = cu_v

    def _on_usd_change() -> None:
        if st.session_state.get("iran_auto_sync_rates", False):
            _sync_local_rates_from_usd()

    badge_html = (
        f'<span class="up b">متصل به {iran_live["source"]} (قابل ویرایش دستی)</span>'
        if live_ok
        else '<span class="warn b">حالت Fallback دستی فعال (به‌دلیل محدودیت IP سرور کلود)</span>'
    )

    _render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>🇮🇷 موتور بازار داخلی ایران، ارزش ذاتی و فیلتر هزینه مبادله</span>
            <span style="font-size:11px">وضعیت فید داخلی: {badge_html}</span>
          </div>
          <div class="mut" style="font-size:11px;line-height:1.7">
            قیمت داخلی هر دارایی بر پایه رابطه
            <code class="num">P_Iran = P_Global × USD/IRR × (1 + Bubble%)</code>
            سنجیده می‌شود. می‌توانید نرخ دلار آزاد و قیمت‌های لحظه‌ای بازار تهران را مستقیماً در کادرهای زیر ویرایش کنید
            یا با همگام‌سازی خودکار، نرخ‌های داخلی را بر مبنای دلار جدید و حباب پایه بازمحاسبه نمایید.
          </div>
        </div>
        """
    )

    sync_c1, sync_c2 = st.columns([1.85, 1.0])
    with sync_c1:
        st.checkbox(
            "همگام‌سازی خودکار نرخ بازار با دلار آزاد و حباب پیش‌فرض (طلای ۱۸: ۲٪ · سکه: ۱۲٪ · نقره: ۱۵٪ · مس: ۳٪)",
            key="iran_auto_sync_rates",
            help="در صورت فعال بودن، با هر تغییر در دلار آزاد، نرخ طلای ۱۸ عیار، سکه امامی، نقره ۹۹۹ و گواهی مس بر مبنای نرخ جهانی و حباب پایه بروزرسانی می‌شوند؛ همچنان می‌توانید هر کادر را جداگانه ویرایش دستی کنید.",
        )
    with sync_c2:
        st.button(
            "🔄 بازمحاسبه نرخ‌های داخلی بر مبنای این دلار",
            key="iran_resync_btn",
            on_click=_sync_local_rates_from_usd,
            use_container_width=True,
        )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        usd_toman = st.number_input(
            "دلار آزاد (تومان)",
            min_value=10_000.0,
            max_value=3_000_000.0,
            step=1000.0,
            format="%.0f",
            key="iran_usd_toman",
            on_change=_on_usd_change,
        )
    with c2:
        g18_market = st.number_input(
            "طلای ۱۸ عیار (گرم/تومان)",
            min_value=100_000.0,
            max_value=300_000_000.0,
            step=10_000.0,
            format="%.0f",
            key="iran_g18_market",
        )
    with c3:
        emami_market = st.number_input(
            "سکه امامی (تومان)",
            min_value=1_000_000.0,
            max_value=3_000_000_000.0,
            step=100_000.0,
            format="%.0f",
            key="iran_emami_market",
        )
    with c4:
        ag999_market = st.number_input(
            "نقره ۹۹۹ (گرم/تومان)",
            min_value=1_000.0,
            max_value=20_000_000.0,
            step=1_000.0,
            format="%.0f",
            key="iran_ag999_market",
        )
    with c5:
        cu_ime_market = st.number_input(
            "گواهی مس (کیلو/تومان)",
            min_value=10_000.0,
            max_value=80_000_000.0,
            step=5_000.0,
            format="%.0f",
            key="iran_cu_ime_market",
        )
    with c6:
        monthly_infl = st.number_input(
            "تورم ماهانه ریال (٪)",
            min_value=0.0,
            max_value=25.0,
            step=0.1,
            format="%.1f",
            key="iran_monthly_infl",
        )

    # ------------------------------------------------------------------
    # ۱. کارت‌های ارزش ذاتی و درصد حباب لحظه‌ای
    # ------------------------------------------------------------------
    intr_g18 = (xau_usd / TROY_OZ_GRAMS) * GOLD_18K_PURITY * usd_toman
    intr_emami = (xau_usd / TROY_OZ_GRAMS) * EMAMI_COIN_WEIGHT_G * EMAMI_COIN_PURITY * usd_toman
    intr_ag999 = (xag_usd / TROY_OZ_GRAMS) * SILVER_999_PURITY * usd_toman
    intr_cu_kg = cu_lb_usd * LB_PER_KG * usd_toman

    def _calc_bubble(mkt: float, intr: float) -> float:
        return ((mkt / intr) - 1.0) * 100.0 if intr > 0 else 0.0

    def _bubble_tag(b: float) -> Tuple[str, str]:
        if b <= 2.5:
            return "منطقی / کم‌حباب", "up"
        if b <= 8.0:
            return "حباب متوسط", "warn"
        return "حباب پرریسک", "dn"

    bubble_cards = []
    for title, mkt, intr in (
        ("طلای ۱۸ عیار (گرم)", g18_market, intr_g18),
        ("سکه امامی", emami_market, intr_emami),
        ("نقره ۹۹۹ (گرم)", ag999_market, intr_ag999),
        ("گواهی مس کاتد (کیلو)", cu_ime_market, intr_cu_kg),
    ):
        bp = _calc_bubble(mkt, intr)
        lbl, cls = _bubble_tag(bp)
        bubble_cards.append(
            f'<div class="qt-kpi" style="padding:11px 12px">'
            f'<div class="qt-flex">'
            f'<span class="b" style="font-size:12px">{title}</span>'
            f'<span class="{cls} b" style="font-size:10.5px">{lbl}</span>'
            f'</div>'
            f'<div class="{cls} xb num" style="font-size:18px;margin:4px 0">{fmt_pct(bp, 2)}</div>'
            f'<div class="mut" style="font-size:10.5px">نرخ بازار: <span class="num">{fmt_dec(mkt, 0)}</span> ت</div>'
            f'<div class="mut" style="font-size:10.5px">ارزش ذاتی: <span class="num">{fmt_dec(intr, 0)}</span> ت</div>'
            f'</div>'
        )

    _render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>🫧 ارزش ذاتی و درصد حباب لحظه‌ای (دلار آزاد: {fmt_dec(usd_toman, 0)} تومان)</span>
            <span class="mut" style="font-size:11px">مبنای جهانی: XAU ${fmt_dec(xau_usd, 2)} · XAG ${fmt_dec(xag_usd, 2)} · HG ${fmt_dec(cu_lb_usd, 4)}/lb</span>
          </div>
          <div class="qt-kpi-grid">{"".join(bubble_cards)}</div>
        </div>
        """
    )

    # ------------------------------------------------------------------
    # ۲. ماتریس هزینه مبادله و شرط اقتصادی «بازده مورد انتظار > ۲.۵ × هزینه معامله»
    # ------------------------------------------------------------------
    table_rows = []
    for inst in IRAN_INSTRUMENTS:
        res_m = evals.get(inst["metal"], {})
        if "projection" not in res_m:
            continue

        proj = res_m["projection"]
        ref_px = float(res_m["ref_price"])
        bull_target = float(proj["scenarios"]["bull"]["target"])
        bull_gross_pct = ((bull_target / ref_px) - 1.0) * 100.0 if ref_px > 0 else 0.0
        exp_ret_pct = float(proj["expected_ret_10d_pct"])
        rt_cost = float(inst["rt_cost_pct"])
        req_threshold = 2.5 * rt_cost

        # شرط اقتصادی دقیق ممیزی: بازده مورد انتظار > ۲.۵ × هزینه رفت‌وبرگشت
        exp_passes = exp_ret_pct > req_threshold
        bull_passes = (bull_gross_pct > req_threshold) and (proj["bias_code"] == "bull")
        net_exp_pct = exp_ret_pct - rt_cost

        if exp_passes:
            verdict = '<span class="up xb">✅ تأیید قوی (امید ریاضی &gt; ۲٫۵×)</span>'
        elif bull_passes:
            verdict = '<span class="warn b">⚠️ مشروط به تحقق Bull</span>'
        else:
            verdict = '<span class="dn b">🚫 رد (هزینه &gt; مزیت ۲ هفته‌ای)</span>'

        cat_clr = "#38bdf8" if inst["category"] == "بورسی" else "#94a3b8"
        table_rows.append(
            f"<tr>"
            f'<td class="b">{inst["name"]}</td>'
            f'<td style="color:{cat_clr};font-weight:700">{inst["category"]}</td>'
            f'<td class="num">{fmt_dec(rt_cost, 2)}٪</td>'
            f'<td class="num warn">{fmt_dec(req_threshold, 2)}٪</td>'
            f'<td class="num {"up" if exp_ret_pct >= 0 else "dn"} b">{fmt_pct(exp_ret_pct, 2)}</td>'
            f'<td class="num">{fmt_pct(bull_gross_pct, 2)}</td>'
            f'<td class="num {"up" if net_exp_pct > 0 else "dn"}">{fmt_pct(net_exp_pct, 2)}</td>'
            f"<td>{verdict}</td>"
            f"</tr>"
        )

    _render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>🛡️ فیلتر اقتصادی هزینه مبادله ایران (شرط: بازده مورد انتظار &gt; ۲٫۵ برابر هزینه رفت‌وبرگشت)</span>
            <span class="mut" style="font-size:11px">افق مدل: ۱۰ روز معاملاتی (۲ هفته)</span>
          </div>
          <div style="overflow-x:auto">
            <table class="qt-table">
              <thead>
                <tr>
                  <th>ابزار معاملاتی</th>
                  <th>طبقه</th>
                  <th>هزینه رفت‌وبرگشت</th>
                  <th>کف ۲٫۵ برابری</th>
                  <th>بازده مورد انتظار مدل</th>
                  <th>هدف سناریوی Bull</th>
                  <th>خالص پس از کارمزد</th>
                  <th>حکم فیلتر اقتصادی</th>
                </tr>
              </thead>
              <tbody>{"".join(table_rows)}</tbody>
            </table>
          </div>
          <div class="mut" style="font-size:11px;margin-top:8px;line-height:1.7">
            <b>اصل کلیدی:</b> در افق کوتاه‌مدت ۲ هفته‌ای، ابزارهای فیزیکی با اصطکاک سنگین (نقره فیزیکی ۱۵٪ و طلای نو ۲۵٪) نیازمند جهش‌های ۳۷.۵٪ تا ۶۲.۵٪ برای عبور از فیلتر ۲.۵ برابری هستند و به‌صورت خودکار برای نوسان‌گیری رد می‌شوند؛ معامله کوتاه‌مدت صرفاً در ابزارهای بورسی کم‌هزینه (صندوق طلا، صندوق نقره و گواهی سپرده مس) توجیه اقتصادی دارد.
          </div>
        </div>
        """
    )

    # ------------------------------------------------------------------
    # ۳. کارت مستقل آربیتراژ GSR (با سربه‌سر اختصاصی هر ابزار) + وضعیت ویژگی‌های کلان جدید
    # ------------------------------------------------------------------
    gsr_now = xau_usd / max(xag_usd, 0.01)

    # نقطه سربه‌سر اختصاصی هر جفت ابزار برای چرخه رفت‌وبرگشت تبدیل طلا به نقره و بازگشت به طلا
    # فرمول: GSR_breakeven = GSR_now * (1 - c_gold_rt) * (1 - c_silver_rt)
    gsr_pairs = [
        ("صندوق طلا ↔ صندوق نقره (بورسی)", 0.24, 0.48, "up"),
        ("طلای آبشده ↔ صندوق نقره (ترکیبی)", 1.50, 0.48, "warn"),
        ("طلای آبشده ↔ نقره فیزیکی ۹۹۹", 1.50, 15.00, "dn"),
        ("طلای نو ۱۸ عیار ↔ نقره فیزیکی ۹۹۹", 25.00, 15.00, "dn"),
    ]
    gsr_rows = []
    for pair_name, c_au, c_ag, cls in gsr_pairs:
        net_f = (1.0 - c_au / 100.0) * (1.0 - c_ag / 100.0)
        fric_pct = (1.0 - net_f) * 100.0
        be_gsr = gsr_now * net_f
        drop_req = gsr_now - be_gsr
        gsr_rows.append(
            f"<tr>"
            f'<td class="b">{pair_name}</td>'
            f'<td class="num">{fmt_dec(fric_pct, 2)}٪</td>'
            f'<td class="{cls} xb num">{fmt_dec(be_gsr, 2)}</td>'
            f'<td class="num">-{fmt_dec(drop_req, 2)} واحد</td>'
            f"</tr>"
        )

    gsr_status = (
        ("ارزندگی نسبی نقره (GSR ≥ ۸۲)", "up")
        if gsr_now >= 82.0
        else (("ارزندگی نسبی طلا (GSR ≤ ۶۵)", "warn") if gsr_now <= 65.0 else ("باند تعادلی تاریخی", "mut"))
    )

    ext_snap = get_live_extension_snapshot(master_data)
    etf_f = ext_snap["etf_flow"]
    sp_usd = ext_snap["spread_usd_mt"]
    sp_pct = ext_snap["spread_pct"]
    sp_txt = (
        f"{to_fa(f'{sp_usd:+,.0f}')} $/تن ({fmt_pct(sp_pct, 2)})"
        if (sp_usd is not None and sp_pct is not None)
        else "در حال همگام‌سازی"
    )

    col_gsr, col_macro = st.columns([1.2, 1.0])
    with col_gsr:
        _render_html(
            f"""
            <div class="qt-card">
              <div class="qt-section-title">
                <span>⚖️ کارت مستقل آربیتراژ GSR (فعلی: <b class="num">{fmt_dec(gsr_now, 2)}</b>)</span>
                <span class="{gsr_status[1]} b" style="font-size:11px">{gsr_status[0]}</span>
              </div>
              <div style="overflow-x:auto">
                <table class="qt-table">
                  <thead>
                    <tr>
                      <th>مسیر تبدیل (طلا ↔ نقره)</th>
                      <th>افت اصطکاکی کل</th>
                      <th>GSR سربه‌سر</th>
                      <th>افت لازم GSR</th>
                    </tr>
                  </thead>
                  <tbody>{"".join(gsr_rows)}</tbody>
                </table>
              </div>
              <div class="mut" style="font-size:10.5px;margin-top:7px">
                این کارت کاملاً مستقل از سیگنال جهت‌دار طلا نمایش داده می‌شود (رفع کامل باگ مسدود شدن GSR).
              </div>
            </div>
            """
        )

    with col_macro:
        _render_html(
            f"""
            <div class="qt-card">
              <div class="qt-section-title">
                <span>🌐 رصد زنده دو ویژگی جدید مدل لجستیک L2</span>
                <span class="mut" style="font-size:10.5px">کاملاً علّی · بدون Data Leakage</span>
              </div>
              <div class="qt-kpi-grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">CMF 20d · ETF طلا (GLD)</div>
                  <div class="{"up" if etf_f["xau"] >= 0 else "dn"} xb num" style="font-size:15px;margin-top:2px">{fmt_pct(etf_f["xau"]*100, 1)}</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">CMF 20d · ETF نقره (SLV)</div>
                  <div class="{"up" if etf_f["xag"] >= 0 else "dn"} xb num" style="font-size:15px;margin-top:2px">{fmt_pct(etf_f["xag"]*100, 1)}</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">CMF 20d · ETF مس (CPER)</div>
                  <div class="{"up" if etf_f["cu"] >= 0 else "dn"} xb num" style="font-size:15px;margin-top:2px">{fmt_pct(etf_f["cu"]*100, 1)}</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">شکاف COMEX − LME مس</div>
                  <div class="warn xb num" style="font-size:12.5px;margin-top:3px">{sp_txt}</div>
                </div>
              </div>
              <div class="mut" style="font-size:10.5px;margin-top:8px;line-height:1.6">
                منبع LME: {ext_snap["lme_source"]} (انتقال علّی +۱ ماهه + ffill محدود ۶۵ روزه). وزن آموخته‌شده این دو ویژگی در تب «شفافیت و ممیزی آماری» نمایش داده می‌شود.
              </div>
            </div>
            """
        )

    # ------------------------------------------------------------------
    # ۴. شبیه‌ساز وزن واقعی سبد (با لحاظ نقدینگی تومانی) + هشدار فرسایش تورمی
    # ------------------------------------------------------------------
    with st.expander("💼 پایشگر وزن واقعی سبد (با لحاظ نقدینگی تومانی) و هشدار فرسایش تورمی ریال", expanded=True):
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            qty_g18 = st.number_input("طلای ۱۸ عیار / صندوق (معادل گرم)", min_value=0.0, value=15.0, step=1.0)
        with p2:
            qty_ag = st.number_input("نقره ۹۹۹ / صندوق (معادل گرم)", min_value=0.0, value=250.0, step=10.0)
        with p3:
            qty_cu_kg = st.number_input("گواهی مس کاتد (کیلوگرم)", min_value=0.0, value=20.0, step=1.0)
        with p4:
            qty_usd = st.number_input("ارز نقدی (دلار)", min_value=0.0, value=500.0, step=50.0)
        with p5:
            cash_toman_m = st.number_input("نقدینگی تومانی راکد (میلیون ت)", min_value=0.0, value=100.0, step=10.0)

        val_au_t = qty_g18 * g18_market
        val_ag_t = qty_ag * ag999_market
        val_cu_t = qty_cu_kg * cu_ime_market
        val_usd_t = qty_usd * usd_toman
        val_irr_t = cash_toman_m * 1_000_000.0

        total_toman = val_au_t + val_ag_t + val_cu_t + val_usd_t + val_irr_t
        total_usd = total_toman / max(usd_toman, 1.0)

        if total_toman > 0:
            w_au = (val_au_t / total_toman) * 100.0
            w_ag = (val_ag_t / total_toman) * 100.0
            w_cu = (val_cu_t / total_toman) * 100.0
            w_usd = (val_usd_t / total_toman) * 100.0
            w_irr = (val_irr_t / total_toman) * 100.0

            # فرسایش قدرت خرید ماهانه و سالانه نقدینگی تومانی راکد
            monthly_erosion_m = (val_irr_t * (monthly_infl / 100.0)) / 1_000_000.0
            annual_infl_pct = ((1.0 + monthly_infl / 100.0) ** 12 - 1.0) * 100.0

            erosion_banner = ""
            if val_irr_t > 0 and monthly_infl >= 1.5:
                bg_clr = "rgba(239,68,68,0.11)" if w_irr >= 10.0 else "rgba(245,158,11,0.10)"
                bd_clr = "rgba(239,68,68,0.45)" if w_irr >= 10.0 else "rgba(245,158,11,0.45)"
                ttl_cls = "dn" if w_irr >= 10.0 else "warn"
                erosion_banner = (
                    f'<div style="margin-top:9px;padding:10px 12px;border-radius:10px;'
                    f'background:{bg_clr};border:1px solid {bd_clr};font-size:11.5px;line-height:1.7">'
                    f'<b class="{ttl_cls}">⚠️ هشدار فرسایش تورمی نقدینگی تومانی:</b> '
                    f'نقدینگی تومانی <b class="num">{fmt_dec(w_irr, 1)}٪</b> کل سبد شما را تشکیل می‌دهد '
                    f'(ارزش کل واقعی سبد با لحاظ تومان: <b class="num">${fmt_dec(total_usd, 0)}</b>). '
                    f'با نرخ تورم ماهانه <b class="num">{fmt_dec(monthly_infl, 1)}٪</b> '
                    f'(معادل تورم سالانه مرکب <b class="num">{fmt_dec(annual_infl_pct, 1)}٪</b>)، '
                    f'نگهداری راکد این وجه نقد ماهانه حدود <b class="{ttl_cls} num">{fmt_dec(monthly_erosion_m, 2)} میلیون تومان</b> '
                    f'از قدرت خرید شما می‌کاهد؛ فروش فلز به تومان صرفاً در سقف‌های غیرعادی حباب منطقی است.'
                    f'</div>'
                )

            _render_html(
                f"""
                <div class="qt-kpi-grid" style="grid-template-columns:repeat(5,minmax(0,1fr));margin-top:6px">
                  <div class="qt-kpi">
                    <div class="mut" style="font-size:10.5px">ارزش کل سبد (تومان)</div>
                    <div class="xb num" style="font-size:14.5px;margin-top:2px">{fmt_dec(total_toman / 1_000_000.0, 2)} م.ت</div>
                  </div>
                  <div class="qt-kpi">
                    <div class="mut" style="font-size:10.5px">ارزش کل سبد (دلار)</div>
                    <div class="xb num" style="font-size:14.5px;color:#38bdf8;margin-top:2px">${fmt_dec(total_usd, 0)}</div>
                  </div>
                  <div class="qt-kpi">
                    <div class="mut" style="font-size:10.5px">وزن طلا / نقره / مس</div>
                    <div class="b num" style="font-size:12px;margin-top:3px">{fmt_dec(w_au, 1)}٪ / {fmt_dec(w_ag, 1)}٪ / {fmt_dec(w_cu, 1)}٪</div>
                  </div>
                  <div class="qt-kpi">
                    <div class="mut" style="font-size:10.5px">وزن ارز نقدی ($)</div>
                    <div class="b num" style="font-size:13.5px;margin-top:2px">{fmt_dec(w_usd, 1)}٪</div>
                  </div>
                  <div class="qt-kpi">
                    <div class="mut" style="font-size:10.5px">وزن نقدینگی تومانی</div>
                    <div class="{"dn" if w_irr >= 12 else "warn" if w_irr >= 6 else "up"} xb num" style="font-size:13.5px;margin-top:2px">{fmt_dec(w_irr, 1)}٪</div>
                  </div>
                </div>
                {erosion_banner}
                """
            )
