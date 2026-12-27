# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v10.0 Final (Upgraded Market Extensions)
"""
market_extensions.py
فایل هفتم پروژه MetalsPro Quant v10.0:
1. ویژگی‌های کلان برای مدل رگرسیون لجستیک L2 (کاملاً علّی و بدون Data Leakage):
   - compute_etf_flow_series(metal, target_index):
     دریافت OHLCV واقعی GLD (طلا)، SLV (نقره) و CPER (مس) از yfinance و محاسبه
     شاخص Chaikin Money Flow (۲۰ روزه) به‌عنوان پروکسی جریان نقدینگی ETF.
   - compute_comex_lme_spread_series(cu_close, target_index):
     دریافت سری واقعی PCOPPUSDM از FRED (با انتقال علّی +۱ ماهه برای منع Look-Ahead)
     و محاسبه شکاف قیمتی COMEX-LME (تبدیل HG=F به دلار بر تن منهای مرجع LME
     با ffill محدود به ۶۵ روز معاملاتی و بدون درون‌یابی خطی).
   - get_live_extension_snapshot(master_data, evals=None):
     خواندن مستقیم etf_flow از feature_snapshot در evals (در صورت وجود) برای حذف
     بازمحاسبه تکراری در هر رندر رابط کاربری.
2. فید پایدارتر دلار آزاد با پروکسی زنده تتر (USDT/IRT):
   - تلاش اول از TGJU؛ در صورت مسدودیت IP روی سرور کلود، تلاش غیرمسدودکننده
     (timeout=3) برای دریافت قیمت تتر از API عمومی Nobitex و Wallex با برچسب
     شفاف «پروکسی زنده تتر (USDT/IRT)» پیش از Fallback کامل دستی.
3. موتور بازار داخلی ایران و فیلتر هزینه مبادله (render_iran_market_tab):
   - تفکیک نرخ «ارز تجاری / مرکز مبادله (تومان)» (پیش‌فرض ۷۰٪ دلار آزاد و قابل
     ویرایش دستی) برای محاسبه دقیق ارزش ذاتی و حباب گواهی سپرده مس کاتد بورس کالا
   - ماتریس هزینه رفت‌وبرگشت ابزارهای ایران و اعمال شرط اقتصادی ۲.۵ برابری
   - ماتریس حساسیت سه‌بعدی ۲ هفته‌ای (اونس × دلار/ارز تجاری × تعدیل ۲۵٪ حباب
     به سمت حباب تعادلی پس از کسر کارمزد ابزار بورسی) در ۹ سناریو (q10/q50/q90 × -5%/0%/+5%)
   - ماشین‌حساب حجم معامله (Position Sizing) متصل به calculate_position_size از
     decision_engine.py بر مبنای سطح ابطال (Invalidation) مدل
   - کارت مستقل آربیتراژ GSR و پایشگر وزن واقعی سبد با هشدار فرسایش تورمی ریال
"""

from __future__ import annotations

import inspect
import io
import re
from typing import Any, Dict, List, Optional, Tuple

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

try:
    from decision_engine import calculate_position_size
except Exception:
    calculate_position_size = None

TROY_OZ_GRAMS = 31.1034768
EMAMI_COIN_WEIGHT_G = 8.133
EMAMI_COIN_PURITY = 0.90
GOLD_18K_PURITY = 0.75
SILVER_999_PURITY = 0.999
LB_PER_KG = 2.20462262

# نسبت پیش‌فرض ارز تجاری / مرکز مبادله نسبت به دلار آزاد
DEFAULT_COMMERCIAL_USD_RATIO = 0.70

# درصد تعدیل تدریجی حباب فعلی به سمت حباب تعادلی در افق ۲ هفته‌ای
BUBBLE_REVERSION_FRACTION = 0.25

# حباب منطقی پایه (تعادلی) برای همگام‌سازی نرخ‌های داخلی و ماتریس حساسیت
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

# ابزار بورسی مرجع هر فلز برای ماتریس حساسیت و ماشین‌حساب حجم معامله
EXCHANGE_INSTRUMENT_BY_METAL: Dict[str, Dict[str, Any]] = {
    "xau": {
        "label": "طلا (صندوق طلای بورس)",
        "short_label": "طلا",
        "instrument_name": "صندوق طلای بورس (ETF)",
        "rt_cost_pct": 0.24,
        "eq_bubble_pct": DEFAULT_BUBBLE_G18_PCT,
        "fx_label": "دلار آزاد",
        "unit_label": "گرم طلای ۱۸ عیار",
    },
    "xag": {
        "label": "نقره (صندوق نقره بورس)",
        "short_label": "نقره",
        "instrument_name": "صندوق نقره بورس (مانند نقرا)",
        "rt_cost_pct": 0.48,
        "eq_bubble_pct": DEFAULT_BUBBLE_AG999_PCT,
        "fx_label": "دلار آزاد",
        "unit_label": "گرم نقره ۹۹۹",
    },
    "cu": {
        "label": "مس (گواهی سپرده مس بورس کالا)",
        "short_label": "مس",
        "instrument_name": "گواهی سپرده مس کاتد بورس کالا",
        "rt_cost_pct": 0.55,
        "eq_bubble_pct": DEFAULT_BUBBLE_CU_IME_PCT,
        "fx_label": "ارز تجاری / مرکز مبادله",
        "unit_label": "کیلوگرم مس کاتد",
    },
}


def _compact_html(html: str) -> str:
    """فشرده‌سازی خطوط HTML با فاصله (" ") تا کلمات فارسی در مرز خطوط به هم نچسبند."""
    return " ".join(line.strip() for line in html.splitlines() if line.strip())


def _render_html(html: str) -> None:
    st.markdown(_compact_html(html), unsafe_allow_html=True)


# ==============================================================================
# 1. ویژگی‌های کلان مدل لجستیک L2 (کاملاً علّی و بدون Data Leakage)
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


def _extract_cached_etf_flow(
    metal: str,
    evals: Optional[Dict[str, Dict]] = None,
    master_data: Optional[Dict] = None,
) -> Optional[float]:
    """
    استخراج مستقیم آخرین مقدار جریان ETF از feature_snapshot در evals (یا کش موجود در master_data)
    برای جلوگیری از بازمحاسبه تکراری در هر بار اجرای رابط کاربری.
    """
    candidate_keys = ("etf_flow_20d", "etf_flow", "etf_cmf_20d", "cmf_20d")

    def _pick(container: Any) -> Optional[float]:
        if isinstance(container, dict):
            for k in candidate_keys:
                if k in container and container[k] is not None:
                    try:
                        val = float(container[k])
                        if np.isfinite(val):
                            return float(np.clip(val, -1.0, 1.0))
                    except Exception:
                        continue
        elif isinstance(container, pd.Series):
            for k in candidate_keys:
                if k in container.index and pd.notna(container[k]):
                    try:
                        val = float(container[k])
                        if np.isfinite(val):
                            return float(np.clip(val, -1.0, 1.0))
                    except Exception:
                        continue
        return None

    if isinstance(evals, dict):
        res_m = evals.get(metal)
        if isinstance(res_m, dict):
            proj = res_m.get("projection")
            containers = [
                res_m.get("feature_snapshot"),
                proj.get("feature_snapshot") if isinstance(proj, dict) else None,
                res_m.get("features"),
                res_m,
            ]
            for c in containers:
                val = _pick(c)
                if val is not None:
                    return val

    if isinstance(master_data, dict):
        fs = master_data.get("feature_snapshot")
        if isinstance(fs, dict):
            val = _pick(fs.get(metal))
            if val is not None:
                return val
        etf_cache = master_data.get("etf_flow")
        if isinstance(etf_cache, dict) and metal in etf_cache and etf_cache[metal] is not None:
            try:
                val = float(etf_cache[metal])
                if np.isfinite(val):
                    return float(np.clip(val, -1.0, 1.0))
            except Exception:
                pass

    return None


def get_live_extension_snapshot(
    master_data: Dict,
    evals: Optional[Dict[str, Dict]] = None,
) -> Dict:
    """
    آخرین مقادیر واقعی جریان ETFها و شکاف COMEX-LME برای نمایش در رابط کاربری.
    در صورت وجود etf_flow در evals[metal]["feature_snapshot"]، مستقیم خوانده می‌شود و
    از بازمحاسبه تکراری جلوگیری می‌گردد؛ در غیر این صورت نتیجه در session_state کش می‌شود.
    """
    closes = master_data.get("closes", pd.DataFrame())
    idx = closes.index if not closes.empty else pd.DatetimeIndex([])
    out: Dict[str, Any] = {
        "etf_flow": {"xau": 0.0, "xag": 0.0, "cu": 0.0},
        "spread_usd_mt": None,
        "spread_pct": None,
        "lme_source": "ناموفق",
    }
    if len(idx) == 0:
        return out

    last_ts_key = str(idx[-1])
    session_cache: Optional[Dict[str, float]] = None
    try:
        if hasattr(st, "session_state"):
            if "_ext_etf_flow_cache" not in st.session_state:
                st.session_state["_ext_etf_flow_cache"] = {}
            session_cache = st.session_state["_ext_etf_flow_cache"]
    except Exception:
        session_cache = None

    for m in ("xau", "xag", "cu"):
        cached_val = _extract_cached_etf_flow(m, evals=evals, master_data=master_data)
        if cached_val is not None:
            out["etf_flow"][m] = cached_val
            continue

        cache_k = f"{m}:{last_ts_key}"
        if session_cache is not None and cache_k in session_cache:
            out["etf_flow"][m] = float(session_cache[cache_k])
            continue

        s = compute_etf_flow_series(m, idx)
        val = float(s.iloc[-1]) if len(s) else 0.0
        out["etf_flow"][m] = val
        if session_cache is not None:
            session_cache[cache_k] = val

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
# 2. دریافت امن نرخ‌های داخلی ایران با پروکسی تتر (USDT/IRT) و Fallback دستی
# ==============================================================================
def _safe_parse_positive_float(raw_val: object) -> Optional[float]:
    """پاکسازی اعشاری ایمن با حفظ نقطه اعشار و تبدیل ارقام فارسی به انگلیسی."""
    if raw_val is None:
        return None
    s = str(raw_val).strip().replace(",", "").replace("٬", "")
    s = s.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"))
    m = re.search(r"\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        val = float(m.group(0))
        return val if val > 0 else None
    except Exception:
        return None


def safe_parse_rial_to_toman(raw_val: object) -> Optional[float]:
    """
    پاکسازی اعشاری ایمن برای تبدیل ریال به تومان:
    نقطه اعشار حفظ می‌شود (رفع کامل باگ Regex نسخه v2 که قیمت اعشاری را ۱۰ برابر می‌کرد).
    """
    val_rial = _safe_parse_positive_float(raw_val)
    return val_rial / 10.0 if val_rial is not None else None


def _is_plausible_usd_toman(val: Optional[float]) -> bool:
    return val is not None and 10_000.0 < val < 3_000_000.0


def _fetch_usdt_irt_proxy(timeout: int = 3) -> Tuple[Optional[float], Optional[str]]:
    """
    تلاش غیرمسدودکننده (timeout=3) برای دریافت آخرین قیمت تتر (USDT/IRT) از API عمومی
    صرافی‌های ایرانی (Nobitex و Wallex) به‌عنوان پروکسی زنده نرخ دلار آزاد در صورت
    محدودیت دسترسی TGJU روی سرور کلود.
    """
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

    # 1. Nobitex Market Stats (USDT/RLS -> ریال به تومان)
    try:
        r = requests.get(
            "https://api.nobitex.ir/market/stats",
            params={"srcCurrency": "usdt", "dstCurrency": "rls"},
            timeout=timeout,
            headers=headers,
        )
        if r.ok:
            data = r.json()
            stats = data.get("stats", {}).get("usdt-rls", {}) if isinstance(data, dict) else {}
            if isinstance(stats, dict):
                for field in ("latest", "bestSell", "bestBuy"):
                    px_toman = safe_parse_rial_to_toman(stats.get(field))
                    if _is_plausible_usd_toman(px_toman):
                        return float(px_toman), "Nobitex"
    except Exception:
        pass

    # 2. Nobitex v3 Orderbook Backup (USDTIRT -> ریال به تومان)
    try:
        r = requests.get(
            "https://api.nobitex.ir/v3/orderbook/USDTIRT",
            timeout=timeout,
            headers=headers,
        )
        if r.ok:
            data = r.json()
            if isinstance(data, dict):
                px_toman = safe_parse_rial_to_toman(data.get("lastTradePrice"))
                if _is_plausible_usd_toman(px_toman):
                    return float(px_toman), "Nobitex"
    except Exception:
        pass

    # 3. Wallex Public Markets (USDTTMN -> مستقیماً بر حسب تومان)
    try:
        r = requests.get(
            "https://api.wallex.ir/v1/markets",
            timeout=timeout,
            headers=headers,
        )
        if r.ok:
            data = r.json()
            symbols = data.get("result", {}).get("symbols", {}) if isinstance(data, dict) else {}
            usdt_info = symbols.get("USDTTMN", {}) if isinstance(symbols, dict) else {}
            stats = usdt_info.get("stats", {}) if isinstance(usdt_info, dict) else {}
            if isinstance(stats, dict):
                for field in ("lastPrice", "askPrice", "bidPrice"):
                    px_toman = _safe_parse_positive_float(stats.get(field))
                    if _is_plausible_usd_toman(px_toman):
                        return float(px_toman), "Wallex"
    except Exception:
        pass

    return None, None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_iran_rates_with_fallback() -> Dict[str, object]:
    """
    دریافت نرخ دلار آزاد، طلای ۱۸ عیار، سکه امامی و نقره ۹۹۹ با زنجیره Fallback سه‌لایه:
    1. TGJU Live / Mirror (timeout=4)
    2. پروکسی زنده تتر (USDT/IRT) از API عمومی صرافی‌های Nobitex و Wallex (timeout=3)
    3. حالت Fallback دستی / برآورد ذاتی بدون خطا
    """
    out: Dict[str, object] = {
        "usd_toman": None,
        "gold18_toman": None,
        "emami_toman": None,
        "silver999_toman": None,
        "source": "ورودی دستی / برآورد ذاتی (Fallback)",
        "live_ok": False,
        "is_usdt_proxy": False,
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

            if _is_plausible_usd_toman(usd):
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
                # اگر طلای TGJU آمد اما دلار آزاد خالی بود، دلار را از پروکسی تتر تکمیل کن
                if out["usd_toman"] is None:
                    usdt_px, ex_name = _fetch_usdt_irt_proxy(timeout=3)
                    if usdt_px is not None:
                        out["usd_toman"] = usdt_px
                        out["source"] = f"{src_name} + پروکسی زنده تتر (USDT/IRT) · {ex_name}"
                        out["is_usdt_proxy"] = True
                return out
        except Exception:
            continue

    # لایه ۲: در صورت مسدودیت TGJU روی سرور کلود، دریافت غیرمسدودکننده USDT/IRT از Nobitex / Wallex
    usdt_px, ex_name = _fetch_usdt_irt_proxy(timeout=3)
    if usdt_px is not None:
        out["usd_toman"] = usdt_px
        out["source"] = f"پروکسی زنده تتر (USDT/IRT) · {ex_name}"
        out["live_ok"] = True
        out["is_usdt_proxy"] = True
        return out

    return out


# ==============================================================================
# 3. موتورهای تحلیلی جدید v10: ماتریس حساسیت سه‌بعدی ۲ هفته‌ای + حجم معامله
# ==============================================================================
def _extract_global_quantiles_pct(res_m: Dict) -> Tuple[float, float, float, str]:
    """
    استخراج بازده درصدی ۲ هفته‌ای چندک‌های جهانی مدل (q10 بدبینانه، q50 میانه، q90 خوش‌بینانه).
    از کلیدهای صریح quantiles / scenarios در خروجی مدل پشتیبانی می‌کند.
    """
    if not isinstance(res_m, dict):
        return -4.0, 0.0, 4.0, "پیش‌فرض پایه"

    ref_px = float(res_m.get("ref_price") or 0.0)
    proj = res_m.get("projection", {}) if isinstance(res_m.get("projection"), dict) else {}

    def _to_ret_pct(raw: Any, assume_price_if_near_ref: bool = True) -> Optional[float]:
        if raw is None:
            return None
        try:
            v = float(raw)
            if not np.isfinite(v):
                return None
        except Exception:
            return None
        if assume_price_if_near_ref and ref_px > 1.0 and (0.25 * ref_px <= v <= 2.5 * ref_px):
            return ((v / ref_px) - 1.0) * 100.0
        return v

    # اولویت ۱: کلیدهای صریح درصدی q10_ret_pct / q50_ret_pct / q90_ret_pct در quantiles، model یا projection
    q_sub = proj.get("quantiles") if isinstance(proj.get("quantiles"), dict) else {}
    mdl_sub = res_m.get("model") if isinstance(res_m.get("model"), dict) else {}
    for src in (q_sub, mdl_sub, proj, res_m):
        if isinstance(src, dict) and all(k in src for k in ("q10_ret_pct", "q50_ret_pct", "q90_ret_pct")):
            q10 = _to_ret_pct(src["q10_ret_pct"], assume_price_if_near_ref=False)
            q50 = _to_ret_pct(src["q50_ret_pct"], assume_price_if_near_ref=False)
            q90 = _to_ret_pct(src["q90_ret_pct"], assume_price_if_near_ref=False)
            if q10 is not None and q50 is not None and q90 is not None:
                return q10, q50, q90, "چندک‌های مستقیم مدل (q10/q50/q90)"

    # اولویت ۲: دیکشنری quantiles یا ret_quantiles_pct در projection
    for dict_key, is_pct_only in (
        ("ret_quantiles_pct", True),
        ("quantiles_pct", True),
        ("quantiles", False),
        ("price_quantiles", False),
    ):
        qd = proj.get(dict_key) or res_m.get(dict_key)
        if isinstance(qd, dict):
            q10_raw = qd.get("q10", qd.get("p10", qd.get("10", qd.get(0.1))))
            q50_raw = qd.get("q50", qd.get("p50", qd.get("50", qd.get(0.5))))
            q90_raw = qd.get("q90", qd.get("p90", qd.get("90", qd.get(0.9))))
            q10 = _to_ret_pct(q10_raw, assume_price_if_near_ref=not is_pct_only)
            q50 = _to_ret_pct(q50_raw, assume_price_if_near_ref=not is_pct_only)
            q90 = _to_ret_pct(q90_raw, assume_price_if_near_ref=not is_pct_only)
            if q10 is not None and q50 is not None and q90 is not None:
                return q10, q50, q90, "چندک‌های توزیع مدل (q10/q50/q90)"

    # اولویت ۳: استخراج از scenarios (bear -> q10, base/neutral -> q50, bull -> q90)
    scenarios = proj.get("scenarios", {}) if isinstance(proj.get("scenarios"), dict) else {}
    if scenarios and ref_px > 0:
        def _scen_ret(name_candidates: Tuple[str, ...]) -> Optional[float]:
            for nm in name_candidates:
                sc = scenarios.get(nm)
                if isinstance(sc, dict):
                    if "ret_pct" in sc and sc["ret_pct"] is not None:
                        return float(sc["ret_pct"])
                    if "target" in sc and sc["target"] is not None:
                        return ((float(sc["target"]) / ref_px) - 1.0) * 100.0
            return None

        q10 = _scen_ret(("bear", "q10", "pessimistic"))
        q50 = _scen_ret(("base", "neutral", "median", "q50"))
        q90 = _scen_ret(("bull", "q90", "optimistic"))
        exp_r = float(proj.get("expected_ret_10d_pct", 0.0))
        if q50 is None:
            q50 = exp_r
        if q10 is None and q90 is not None:
            q10 = 2.0 * q50 - q90
        if q90 is None and q10 is not None:
            q90 = 2.0 * q50 - q10
        if q10 is not None and q50 is not None and q90 is not None:
            q10, q50, q90 = sorted([q10, q50, q90])
            return q10, q50, q90, "سناریوهای مدل (Bear≈q10 · Base≈q50 · Bull≈q90)"

    # اولویت ۴: تقریب متقارن پیرامون بازده مورد انتظار
    exp_r = float(proj.get("expected_ret_10d_pct", 0.0))
    vol_10d = float(proj.get("vol_10d_pct", proj.get("expected_vol_10d_pct", 3.5)))
    band = max(1.5, 1.2816 * abs(vol_10d))
    return exp_r - band, exp_r, exp_r + band, "تخمین چندک از میانگین و نوسان ۱۰ روزه"


def compute_sensitivity_matrix_2w(
    q10_pct: float,
    q50_pct: float,
    q90_pct: float,
    current_bubble_pct: float,
    eq_bubble_pct: float,
    rt_cost_pct: float,
    current_local_price: float,
    reversion_fraction: float = BUBBLE_REVERSION_FRACTION,
    fx_shocks_pct: Tuple[float, ...] = (-5.0, 0.0, 5.0),
) -> Dict[str, Any]:
    """
    محاسبه ماتریس حساسیت سه‌بعدی ۲ هفته‌ای (اونس × دلار/ارز تجاری × حباب):
    - تعدیل تدریجی ۲۵٪ حباب فعلی به سمت حباب تعادلی:
      b_next = b_now + 0.25 * (b_eq - b_now)
      bubble_factor = (1 + b_next) / (1 + b_now)
    - بازده ناخالص ریالی:
      gross_ret = ((1 + r_global) * (1 + r_fx) * bubble_factor - 1) * 100
    - بازده خالص ریالی پس از کسر کارمزد رفت‌وبرگشت ابزار بورسی:
      net_ret = gross_ret - rt_cost_pct
    """
    proj_bubble_pct = current_bubble_pct + reversion_fraction * (eq_bubble_pct - current_bubble_pct)
    denom = max(1.0 + current_bubble_pct / 100.0, 0.05)
    bubble_factor = (1.0 + proj_bubble_pct / 100.0) / denom
    bubble_drag_pct = (bubble_factor - 1.0) * 100.0

    global_cols = [
        ("q10", "بدبینانه (q10)", float(q10_pct)),
        ("q50", "میانه (q50)", float(q50_pct)),
        ("q90", "خوش‌بینانه (q90)", float(q90_pct)),
    ]

    rows: List[Dict[str, Any]] = []
    for fx_pct in fx_shocks_pct:
        if fx_pct < 0:
            fx_lbl = f"افت {fmt_dec(abs(fx_pct), 0)}٪"
        elif fx_pct > 0:
            fx_lbl = f"رشد {fmt_dec(fx_pct, 0)}٪"
        else:
            fx_lbl = "ثابت ۰٪"

        cells: List[Dict[str, Any]] = []
        for q_code, q_lbl, g_pct in global_cols:
            gross_ret_pct = ((1.0 + g_pct / 100.0) * (1.0 + fx_pct / 100.0) * bubble_factor - 1.0) * 100.0
            net_ret_pct = gross_ret_pct - rt_cost_pct
            proj_px = max(0.0, current_local_price * (1.0 + net_ret_pct / 100.0))
            cells.append(
                {
                    "q_code": q_code,
                    "q_label": q_lbl,
                    "global_ret_pct": g_pct,
                    "fx_shock_pct": fx_pct,
                    "gross_ret_pct": gross_ret_pct,
                    "net_ret_pct": net_ret_pct,
                    "projected_price": proj_px,
                }
            )
        rows.append(
            {
                "fx_shock_pct": fx_pct,
                "fx_label": fx_lbl,
                "cells": cells,
            }
        )

    return {
        "current_bubble_pct": float(current_bubble_pct),
        "eq_bubble_pct": float(eq_bubble_pct),
        "projected_bubble_pct": float(proj_bubble_pct),
        "bubble_factor": float(bubble_factor),
        "bubble_effect_pct": float(bubble_drag_pct),
        "rt_cost_pct": float(rt_cost_pct),
        "global_cols": global_cols,
        "rows": rows,
    }


def _extract_invalidation_level(res_m: Dict) -> Tuple[Optional[float], Optional[float], str]:
    """
    استخراج سطح مرجع (ref_price) و سطح ابطال (Invalidation) از خروجی مدل برای فلز انتخاب‌شده.
    """
    if not isinstance(res_m, dict):
        return None, None, "ناموجود"

    ref_px = res_m.get("ref_price")
    try:
        ref_val = float(ref_px) if ref_px is not None and float(ref_px) > 0 else None
    except Exception:
        ref_val = None

    proj = res_m.get("projection", {}) if isinstance(res_m.get("projection"), dict) else {}
    decision = res_m.get("decision", {}) if isinstance(res_m.get("decision"), dict) else {}
    signal = res_m.get("signal", {}) if isinstance(res_m.get("signal"), dict) else {}

    def _parse_inv(val: Any) -> Optional[float]:
        if isinstance(val, dict):
            for k in ("price", "level", "target", "value"):
                if k in val and val[k] is not None:
                    val = val[k]
                    break
        try:
            f = float(val)
            return f if (np.isfinite(f) and f > 0) else None
        except Exception:
            return None

    levels = proj.get("levels", {}) if isinstance(proj.get("levels"), dict) else {}
    for container, src_lbl in (
        (levels, "سطح ابطال ساختاری مدل (ATR/Pivot)"),
        (proj, "سطح ابطال مدل (Projection)"),
        (decision, "سطح ابطال موتور تصمیم (Decision)"),
        (signal, "سطح ابطال سیگنال"),
        (res_m, "سطح ابطال مدل"),
    ):
        if not isinstance(container, dict):
            continue
        for key in (
            "invalidation",
            "invalidation_price",
            "invalidation_level",
            "stop_loss",
            "stop_price",
        ):
            inv_v = _parse_inv(container.get(key))
            if inv_v is not None:
                return ref_val, inv_v, src_lbl

    # Fallback: استفاده از هدف سناریوی Bear (q10) به‌عنوان حد ابطال محافظه‌کارانه
    bear_sc = proj.get("scenarios", {}).get("bear", {}) if isinstance(proj.get("scenarios"), dict) else {}
    inv_bear = _parse_inv(bear_sc.get("target") if isinstance(bear_sc, dict) else None)
    if inv_bear is not None:
        return ref_val, inv_bear, "برآورد از هدف سناریوی Bear (q10)"

    if ref_val is not None:
        return ref_val, ref_val * 0.96, "حد ابطال پیش‌فرض محافظه‌کارانه (۴٪)"
    return None, None, "ناموجود"


def compute_iran_position_sizing(
    total_capital_million_toman: float,
    max_risk_pct: float,
    ref_price: Optional[float],
    invalidation_price: Optional[float],
    rt_cost_pct: float = 0.0,
    bias_code: str = "neutral",
    local_unit_price_toman: float = 1_000_000.0,
    max_allocation_cap_pct: float = 40.0,
    supervisor_multiplier: float = 1.0,
) -> Dict[str, Any]:
    """
    محاسبه حجم معامله با فراخوانی calculate_position_size از decision_engine.py
    (با انطباق ایمن امضای تابع و محاسبه‌گر پشتیبان دقیق در صورت عدم دسترسی).
    """
    total_capital_toman = max(0.0, float(total_capital_million_toman) * 1_000_000.0)
    risk_pct = max(0.0, float(max_risk_pct))

    if (
        total_capital_toman <= 0
        or risk_pct <= 0
        or ref_price is None
        or invalidation_price is None
        or ref_price <= 0
        or invalidation_price <= 0
    ):
        return {
            "valid": False,
            "reason": "اطلاعات سرمایه، درصد ریسک یا سطح ابطال مدل کامل نیست.",
            "used_engine": False,
        }

    stop_dist_pct = abs((ref_price - invalidation_price) / ref_price) * 100.0
    if stop_dist_pct < 0.05:
        return {
            "valid": False,
            "reason": "فاصله سطح ابطال تا قیمت مرجع بسیار ناچیز است و محاسبه حجم ایمن نیست.",
            "used_engine": False,
        }

    max_risk_budget_toman = total_capital_toman * (risk_pct / 100.0)
    used_engine = False
    pos_toman: Optional[float] = None
    alloc_pct: Optional[float] = None
    max_loss_toman: Optional[float] = None
    engine_note: str = ""
    unit_qty_val: Optional[float] = None

    # تلاش برای فراخوانی مستقیم calculate_position_size از decision_engine.py
    if callable(calculate_position_size):
        try:
            sig = inspect.signature(calculate_position_size)
            kwargs: Dict[str, Any] = {}
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

            alias_values: Dict[str, Any] = {
                # سرمایه کل
                "capital": total_capital_toman,
                "total_capital": total_capital_toman,
                "total_capital_toman": total_capital_toman,
                "capital_toman": total_capital_toman,
                "account_size": total_capital_toman,
                "portfolio_value": total_capital_toman,
                "equity": total_capital_toman,
                "balance": total_capital_toman,
                # ریسک مجاز
                "risk_pct": risk_pct,
                "max_risk_pct": risk_pct,
                "risk_percent": risk_pct,
                "risk_per_trade_pct": risk_pct,
                "risk_fraction": risk_pct / 100.0,
                "risk_ratio": risk_pct / 100.0,
                # قیمت مرجع و ابطال (تطابق دقیق با امضای decision_engine.calculate_position_size)
                "entry_price_usd": float(ref_price),
                "entry_price": float(ref_price),
                "entry": float(ref_price),
                "ref_price": float(ref_price),
                "current_price": float(ref_price),
                "price": float(ref_price),
                "invalidation_usd": float(invalidation_price),
                "invalidation_price": float(invalidation_price),
                "invalidation": float(invalidation_price),
                "stop_price": float(invalidation_price),
                "stop_loss": float(invalidation_price),
                "stop": float(invalidation_price),
                "local_unit_price_toman": float(max(local_unit_price_toman, 1.0)),
                "max_allocation_cap_pct": float(max_allocation_cap_pct),
                "supervisor_multiplier": float(max(0.0, min(1.0, supervisor_multiplier))),
                # فاصله حد ضرر و هزینه مبادله
                "stop_dist_pct": stop_dist_pct,
                "stop_distance_pct": stop_dist_pct,
                "stop_pct": stop_dist_pct,
                "invalidation_pct": stop_dist_pct,
                "rt_cost_pct": float(rt_cost_pct),
                "fee_pct": float(rt_cost_pct),
                "cost_pct": float(rt_cost_pct),
            }

            for pname, param in sig.parameters.items():
                if pname in alias_values:
                    kwargs[pname] = alias_values[pname]
                elif param.default is inspect.Parameter.empty and not has_varkw:
                    # اگر پارامتر اجباری ناشناخته بود، نمی‌توان با kwargs فراخوانی ایمن کرد
                    kwargs = {}
                    break

            if kwargs:
                raw_res = calculate_position_size(**kwargs)
                used_engine = True

                if isinstance(raw_res, dict):
                    for k in (
                        "position_toman",
                        "position_size_toman",
                        "position_value",
                        "position_amount",
                        "position_size",
                        "buy_amount",
                        "amount",
                        "suggested_amount",
                        "notional",
                    ):
                        if k in raw_res and raw_res[k] is not None:
                            pos_toman = float(raw_res[k])
                            break

                    for k in (
                        "portfolio_weight_pct",
                        "portfolio_pct",
                        "weight_pct",
                        "alloc_pct",
                        "position_pct",
                        "size_pct",
                        "allocation_pct",
                    ):
                        if k in raw_res and raw_res[k] is not None:
                            alloc_pct = float(raw_res[k])
                            break

                    for k in (
                        "max_loss_toman",
                        "max_loss",
                        "risk_toman",
                        "risk_amount",
                        "potential_loss",
                        "max_risk_amount",
                    ):
                        if k in raw_res and raw_res[k] is not None:
                            max_loss_toman = float(raw_res[k])
                            break

                    if raw_res.get("warning_fa"):
                        engine_note = str(raw_res["warning_fa"])
                    elif raw_res.get("note"):
                        engine_note = str(raw_res["note"])
                    elif raw_res.get("warning"):
                        engine_note = str(raw_res["warning"])
                    if raw_res.get("unit_qty") is not None:
                        unit_qty_val = float(raw_res["unit_qty"])

                elif isinstance(raw_res, (tuple, list)) and len(raw_res) >= 2:
                    pos_toman = float(raw_res[0])
                    alloc_pct = float(raw_res[1])
                    if len(raw_res) >= 3 and raw_res[2] is not None:
                        max_loss_toman = float(raw_res[2])
                elif isinstance(raw_res, (int, float)) and np.isfinite(raw_res):
                    val = float(raw_res)
                    if 0.0 <= val <= 1.0 and total_capital_toman >= 1_000_000.0:
                        alloc_pct = val * 100.0
                        pos_toman = total_capital_toman * val
                    else:
                        pos_toman = val

                # اگر موتور خروجی درصد داد اما مبلغ نداد (یا برعکس)، مقادیر را تکمیل کن
                if pos_toman is None and alloc_pct is not None:
                    pct_norm = alloc_pct * 100.0 if 0.0 < alloc_pct <= 1.0 else alloc_pct
                    alloc_pct = pct_norm
                    pos_toman = total_capital_toman * (pct_norm / 100.0)
                if pos_toman is not None and alloc_pct is None:
                    alloc_pct = (pos_toman / total_capital_toman) * 100.0
                if pos_toman is not None and max_loss_toman is None:
                    max_loss_toman = pos_toman * (stop_dist_pct / 100.0)
        except Exception:
            used_engine = False
            pos_toman = None

    # محاسبه‌گر استاندارد ریسک‌محور (در صورت عدم دسترسی یا عدم انطباق موتور)
    if pos_toman is None or not np.isfinite(pos_toman):
        raw_pos = max_risk_budget_toman / (stop_dist_pct / 100.0)
        capped = raw_pos > total_capital_toman
        pos_toman = min(total_capital_toman, raw_pos)
        alloc_pct = (pos_toman / total_capital_toman) * 100.0
        max_loss_toman = pos_toman * (stop_dist_pct / 100.0)
        if capped:
            engine_note = "حجم پیشنهادی به سقف ۱۰۰٪ سرمایه کل محدود (Cap) شد."
    else:
        pos_toman = max(0.0, min(total_capital_toman, float(pos_toman)))
        alloc_pct = float(alloc_pct) if alloc_pct is not None else (pos_toman / total_capital_toman) * 100.0
        if 0.0 < alloc_pct <= 1.0 and pos_toman > total_capital_toman * 0.015:
            alloc_pct = alloc_pct * 100.0
        max_loss_toman = (
            float(max_loss_toman)
            if (max_loss_toman is not None and np.isfinite(max_loss_toman))
            else pos_toman * (stop_dist_pct / 100.0)
        )

    # برآورد حداکثر زیان شامل کارمزد رفت‌وبرگشت ابزار بورسی
    loss_with_fee_toman = max_loss_toman + pos_toman * (rt_cost_pct / 100.0)
    is_bear_warning = str(bias_code).lower() == "bear" or (invalidation_price > ref_price)

    return {
        "valid": True,
        "used_engine": used_engine,
        "total_capital_toman": total_capital_toman,
        "max_risk_pct": risk_pct,
        "ref_price": float(ref_price),
        "invalidation_price": float(invalidation_price),
        "stop_dist_pct": float(stop_dist_pct),
        "position_toman": float(pos_toman),
        "position_million_toman": float(pos_toman / 1_000_000.0),
        "portfolio_pct": float(alloc_pct),
        "max_loss_toman": float(max_loss_toman),
        "max_loss_million_toman": float(max_loss_toman / 1_000_000.0),
        "loss_with_fee_toman": float(loss_with_fee_toman),
        "unit_qty": float(unit_qty_val) if unit_qty_val is not None else float(pos_toman / max(local_unit_price_toman, 1.0)),
        "supervisor_multiplier": float(max(0.0, min(1.0, supervisor_multiplier))),
        "is_bear_warning": is_bear_warning,
        "note": engine_note,
    }


# ==============================================================================
# 4. رابط کاربری تب سوم: 🇮🇷 بازار ایران، حباب، ماتریس حساسیت و حجم معامله
# ==============================================================================
def render_iran_market_tab(master_data: Dict, quotes: Dict, evals: Dict[str, Dict]) -> None:
    """رندر کامل تب بازار داخلی ایران (v10): حباب، ارز تجاری مس، فیلتر هزینه مبادله، ماتریس ۳بعدی و حجم معامله."""
    xau_usd = float(quotes.get("xau", {}).get("price", 0.0))
    xag_usd = float(quotes.get("xag", {}).get("price", 0.0))
    cu_lb_usd = float(quotes.get("cu", {}).get("price", 0.0))

    iran_live = fetch_iran_rates_with_fallback()
    live_ok = bool(iran_live.get("live_ok"))
    is_usdt_proxy = bool(iran_live.get("is_usdt_proxy"))
    has_live_tgju_metals = bool(
        iran_live.get("gold18_toman")
        or iran_live.get("emami_toman")
        or iran_live.get("silver999_toman")
    )

    def _clamp(val: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, val)))

    def _estimate_copper_ime(commercial_usd_val: float) -> float:
        intr_cu_v = cu_lb_usd * LB_PER_KG * commercial_usd_val if cu_lb_usd > 0 else 800_000.0
        return _clamp(
            round(intr_cu_v * (1.0 + DEFAULT_BUBBLE_CU_IME_PCT / 100.0), -3),
            10_000.0,
            80_000_000.0,
        )

    def _estimate_local_rates(
        usd_val: float,
        commercial_usd_val: float,
    ) -> Tuple[float, float, float, float]:
        """
        برآورد نرخ‌های داخلی:
        - طلا ۱۸، سکه امامی و نقره ۹۹۹ بر پایه دلار آزاد + حباب تعادلی
        - گواهی سپرده مس کاتد بورس کالا بر پایه ارز تجاری / مرکز مبادله + حباب تعادلی
        """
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

        est_g18 = _clamp(round(intr_g18_v * (1.0 + DEFAULT_BUBBLE_G18_PCT / 100.0), -3), 100_000.0, 300_000_000.0)
        est_emami = _clamp(round(intr_coin_v * (1.0 + DEFAULT_BUBBLE_EMAMI_PCT / 100.0), -4), 1_000_000.0, 3_000_000_000.0)
        est_ag999 = _clamp(round(intr_ag_v * (1.0 + DEFAULT_BUBBLE_AG999_PCT / 100.0), -2), 1_000.0, 20_000_000.0)
        est_cu_ime = _estimate_copper_ime(commercial_usd_val)
        return est_g18, est_emami, est_ag999, est_cu_ime

    # مقادیر پیش‌فرض هم‌ساز با نرخ جهانی فعلی
    def_usd = _clamp(
        float(iran_live["usd_toman"]) if iran_live.get("usd_toman") else 100_000.0,
        10_000.0,
        3_000_000.0,
    )
    def_commercial_usd = _clamp(
        round(def_usd * DEFAULT_COMMERCIAL_USD_RATIO, -2),
        10_000.0,
        3_000_000.0,
    )
    est_g18_def, est_emami_def, est_ag999_def, est_cu_ime_def = _estimate_local_rates(
        def_usd,
        def_commercial_usd,
    )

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

    # مقداردهی اولیه کلیدهای st.session_state پیش از ساخت ویجت‌ها
    if "iran_usd_toman" not in st.session_state:
        st.session_state["iran_usd_toman"] = float(def_usd)
    if "iran_commercial_usd_toman" not in st.session_state:
        st.session_state["iran_commercial_usd_toman"] = float(def_commercial_usd)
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
        # در حالت پروکسی تتر یا Fallback دستی به‌صورت پیش‌فرض فعال است تا حباب منفی غلط ایجاد نشود
        st.session_state["iran_auto_sync_rates"] = not has_live_tgju_metals

    def _sync_local_rates_from_usd() -> None:
        cur_usd = float(st.session_state.get("iran_usd_toman", def_usd))
        cur_comm = _clamp(round(cur_usd * DEFAULT_COMMERCIAL_USD_RATIO, -2), 10_000.0, 3_000_000.0)
        st.session_state["iran_commercial_usd_toman"] = cur_comm
        g18_v, emami_v, ag_v, cu_v = _estimate_local_rates(cur_usd, cur_comm)
        st.session_state["iran_g18_market"] = g18_v
        st.session_state["iran_emami_market"] = emami_v
        st.session_state["iran_ag999_market"] = ag_v
        st.session_state["iran_cu_ime_market"] = cu_v

    def _on_usd_change() -> None:
        if st.session_state.get("iran_auto_sync_rates", False):
            _sync_local_rates_from_usd()

    def _on_commercial_usd_change() -> None:
        if st.session_state.get("iran_auto_sync_rates", False):
            cur_comm = float(st.session_state.get("iran_commercial_usd_toman", def_commercial_usd))
            st.session_state["iran_cu_ime_market"] = _estimate_copper_ime(cur_comm)

    if live_ok and is_usdt_proxy:
        badge_html = (
            f'<span style="color:#38bdf8;font-weight:700">'
            f'متصل به {iran_live["source"]} (قابل ویرایش دستی)'
            f'</span>'
        )
    elif live_ok:
        badge_html = f'<span class="up b">متصل به {iran_live["source"]} (قابل ویرایش دستی)</span>'
    else:
        badge_html = '<span class="warn b">حالت Fallback دستی فعال (به‌دلیل محدودیت IP سرور کلود)</span>'

    _render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>🇮🇷 موتور بازار داخلی ایران، ارزش ذاتی و فیلتر هزینه مبادله (v10)</span>
            <span style="font-size:11px">وضعیت فید داخلی: {badge_html}</span>
          </div>
          <div class="mut" style="font-size:11px;line-height:1.7">
            قیمت داخلی طلا، سکه و نقره بر پایه <code class="num">دلار آزاد</code> و ارزش ذاتی
            <b>گواهی سپرده مس کاتد بورس کالا</b> به‌صورت مجزا بر پایه
            <code class="num">ارز تجاری / مرکز مبادله</code> محاسبه می‌شود تا از ایجاد حباب منفی کاذب جلوگیری گردد.
          </div>
        </div>
        """
    )

    sync_c1, sync_c2 = st.columns([1.85, 1.0])
    with sync_c1:
        st.checkbox(
            "همگام‌سازی خودکار نرخ بازار با دلار و حباب تعادلی (طلای ۱۸: ۲٪ · سکه: ۱۲٪ · نقره: ۱۵٪ · مس بر پایه ارز تجاری: ۳٪)",
            key="iran_auto_sync_rates",
            help="در صورت فعال بودن، با تغییر دلار آزاد، ارز تجاری (۷۰٪ دلار آزاد) و قیمت‌های داخلی بروزرسانی می‌شوند؛ همچنین تغییر دستی ارز تجاری صرفاً گواهی مس را همگام می‌کند.",
        )
    with sync_c2:
        st.button(
            "🔄 بازمحاسبه نرخ‌های داخلی بر مبنای دلار فعلی",
            key="iran_resync_btn",
            on_click=_sync_local_rates_from_usd,
            use_container_width=True,
        )

    # ردیف ۱ ورودی‌ها: نرخ‌های کلان ارزی و تورم
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        usd_toman = st.number_input(
            "دلار آزاد (تومان)",
            min_value=10_000.0,
            max_value=3_000_000.0,
            step=1000.0,
            format="%.0f",
            key="iran_usd_toman",
            on_change=_on_usd_change,
        )
    with r1c2:
        commercial_usd_toman = st.number_input(
            "ارز تجاری / مرکز مبادله (تومان)",
            min_value=10_000.0,
            max_value=3_000_000.0,
            step=500.0,
            format="%.0f",
            key="iran_commercial_usd_toman",
            on_change=_on_commercial_usd_change,
            help="پیش‌فرض ۷۰٪ دلار آزاد است و می‌توانید دقیقاً نرخ تالار دوم/مرکز مبادله را وارد کنید. مبنای ارزش ذاتی گواهی مس بورس کالا.",
        )
    with r1c3:
        monthly_infl = st.number_input(
            "تورم ماهانه ریال (٪)",
            min_value=0.0,
            max_value=25.0,
            step=0.1,
            format="%.1f",
            key="iran_monthly_infl",
        )

    # ردیف ۲ ورودی‌ها: قیمت‌های لحظه‌ای بازار داخلی فلزات
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        g18_market = st.number_input(
            "طلای ۱۸ عیار (گرم/تومان)",
            min_value=100_000.0,
            max_value=300_000_000.0,
            step=10_000.0,
            format="%.0f",
            key="iran_g18_market",
        )
    with r2c2:
        emami_market = st.number_input(
            "سکه امامی (تومان)",
            min_value=1_000_000.0,
            max_value=3_000_000_000.0,
            step=100_000.0,
            format="%.0f",
            key="iran_emami_market",
        )
    with r2c3:
        ag999_market = st.number_input(
            "نقره ۹۹۹ (گرم/تومان)",
            min_value=1_000.0,
            max_value=20_000_000.0,
            step=1_000.0,
            format="%.0f",
            key="iran_ag999_market",
        )
    with r2c4:
        cu_ime_market = st.number_input(
            "گواهی مس بورس کالا (کیلو/تومان)",
            min_value=10_000.0,
            max_value=80_000_000.0,
            step=5_000.0,
            format="%.0f",
            key="iran_cu_ime_market",
        )

    # ------------------------------------------------------------------
    # ۱. کارت‌های ارزش ذاتی و درصد حباب لحظه‌ای (مس با ارز تجاری!)
    # ------------------------------------------------------------------
    intr_g18 = (xau_usd / TROY_OZ_GRAMS) * GOLD_18K_PURITY * usd_toman
    intr_emami = (xau_usd / TROY_OZ_GRAMS) * EMAMI_COIN_WEIGHT_G * EMAMI_COIN_PURITY * usd_toman
    intr_ag999 = (xag_usd / TROY_OZ_GRAMS) * SILVER_999_PURITY * usd_toman
    intr_cu_kg = cu_lb_usd * LB_PER_KG * commercial_usd_toman

    def _calc_bubble(mkt: float, intr: float) -> float:
        return ((mkt / intr) - 1.0) * 100.0 if intr > 0 else 0.0

    def _bubble_tag(b: float) -> Tuple[str, str]:
        if b < -2.0:
            return "زیر ارزش ذاتی", "up"
        if b <= 2.5:
            return "منطقی / کم‌حباب", "up"
        if b <= 8.0:
            return "حباب متوسط", "warn"
        return "حباب پرریسک", "dn"

    bubble_g18 = _calc_bubble(g18_market, intr_g18)
    bubble_emami = _calc_bubble(emami_market, intr_emami)
    bubble_ag999 = _calc_bubble(ag999_market, intr_ag999)
    bubble_cu = _calc_bubble(cu_ime_market, intr_cu_kg)

    comm_ratio_pct = (commercial_usd_toman / max(usd_toman, 1.0)) * 100.0

    bubble_cards = []
    for title, mkt, intr, bp, fx_tag in (
        ("طلای ۱۸ عیار (گرم)", g18_market, intr_g18, bubble_g18, "مبنا: دلار آزاد"),
        ("سکه امامی", emami_market, intr_emami, bubble_emami, "مبنا: دلار آزاد"),
        ("نقره ۹۹۹ (گرم)", ag999_market, intr_ag999, bubble_ag999, "مبنا: دلار آزاد"),
        ("گواهی مس کاتد (کیلو)", cu_ime_market, intr_cu_kg, bubble_cu, "مبنا: ارز تجاری"),
    ):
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
            f'<div class="mut" style="font-size:10px;margin-top:2px;color:#38bdf8">{fx_tag}</div>'
            f'</div>'
        )

    _render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>🫧 ارزش ذاتی و حباب لحظه‌ای (دلار آزاد: {fmt_dec(usd_toman, 0)} ت · ارز تجاری: {fmt_dec(commercial_usd_toman, 0)} ت / {fmt_dec(comm_ratio_pct, 0)}٪)</span>
            <span class="mut" style="font-size:11px">مبنای جهانی: XAU ${fmt_dec(xau_usd, 2)} · XAG ${fmt_dec(xag_usd, 2)} · HG ${fmt_dec(cu_lb_usd, 4)}/lb</span>
          </div>
          <div class="qt-kpi-grid">{"".join(bubble_cards)}</div>
        </div>
        """
    )

    # ------------------------------------------------------------------
    # ۲. ماتریس حساسیت سه‌بعدی ۲ هفته‌ای (اونس × دلار × حباب) + ماشین‌حساب حجم معامله
    # ------------------------------------------------------------------
    metal_options = ["xau", "xag", "cu"]
    sel_metal = st.radio(
        "🎯 انتخاب فلز هدف برای ماتریس حساسیت سه‌بعدی ۲ هفته‌ای و ماشین‌حساب حجم معامله:",
        options=metal_options,
        format_func=lambda m: EXCHANGE_INSTRUMENT_BY_METAL[m]["label"],
        horizontal=True,
        key="iran_v10_selected_metal",
    )

    meta_sel = EXCHANGE_INSTRUMENT_BY_METAL[sel_metal]
    res_sel = evals.get(sel_metal, {}) if isinstance(evals, dict) else {}

    bubble_by_metal = {"xau": bubble_g18, "xag": bubble_ag999, "cu": bubble_cu}
    price_by_metal = {"xau": g18_market, "xag": ag999_market, "cu": cu_ime_market}

    cur_bubble_sel = bubble_by_metal[sel_metal]
    cur_price_sel = price_by_metal[sel_metal]
    q10_pct, q50_pct, q90_pct, q_src_lbl = _extract_global_quantiles_pct(res_sel)

    sens = compute_sensitivity_matrix_2w(
        q10_pct=q10_pct,
        q50_pct=q50_pct,
        q90_pct=q90_pct,
        current_bubble_pct=cur_bubble_sel,
        eq_bubble_pct=float(meta_sel["eq_bubble_pct"]),
        rt_cost_pct=float(meta_sel["rt_cost_pct"]),
        current_local_price=float(cur_price_sel),
        reversion_fraction=BUBBLE_REVERSION_FRACTION,
    )

    def _cell_style(net_pct: float) -> Tuple[str, str]:
        if net_pct >= 6.0:
            return "background:rgba(16,185,129,0.24);border:1px solid rgba(16,185,129,0.45);", "up"
        if net_pct >= 1.5:
            return "background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.28);", "up"
        if net_pct > -1.5:
            return "background:rgba(245,158,11,0.10);border:1px solid rgba(245,158,11,0.28);", "warn"
        if net_pct > -6.0:
            return "background:rgba(239,68,68,0.13);border:1px solid rgba(239,68,68,0.30);", "dn"
        return "background:rgba(239,68,68,0.24);border:1px solid rgba(239,68,68,0.48);", "dn"

    sens_rows_html = []
    for row in sens["rows"]:
        tds = [
            f'<td class="b" style="white-space:nowrap">{row["fx_label"]} {meta_sel["fx_label"]}</td>'
        ]
        for cell in row["cells"]:
            st_css, txt_cls = _cell_style(cell["net_ret_pct"])
            tds.append(
                f'<td style="text-align:center;padding:9px 8px;border-radius:6px;{st_css}">'
                f'<div class="{txt_cls} xb num" style="font-size:14.5px">{fmt_pct(cell["net_ret_pct"], 2)}</div>'
                f'<div class="mut num" style="font-size:10px;margin-top:2px">≈ {fmt_dec(cell["projected_price"], 0)} ت</div>'
                f'</td>'
            )
        sens_rows_html.append(f"<tr>{''.join(tds)}</tr>")

    _render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>🧭 ماتریس حساسیت سه‌بعدی ۲ هفته‌ای (اونس × {meta_sel["fx_label"]} × حباب) — {meta_sel["instrument_name"]}</span>
            <span class="mut" style="font-size:11px">{q_src_lbl}</span>
          </div>
          <div class="mut" style="font-size:11px;margin-bottom:9px;line-height:1.7">
            بازده <b>خالص ریالی</b> در افق ۲ هفته آینده پس از کسر کارمزد رفت‌وبرگشت بورسی
            (<b class="num">{fmt_dec(sens["rt_cost_pct"], 2)}٪</b>)
            و با فرض تعدیل تدریجی <b>۲۵٪</b> حباب فعلی
            (<b class="num">{fmt_pct(sens["current_bubble_pct"], 2)}</b>)
            به سمت حباب تعادلی
            (<b class="num">{fmt_pct(sens["eq_bubble_pct"], 1)}</b> ← حباب مورد انتظار ۲ هفته بعد:
            <b class="num">{fmt_pct(sens["projected_bubble_pct"], 2)}</b> · اثر خالص حباب:
            <b class="num {"up" if sens["bubble_effect_pct"] >= 0 else "dn"}">{fmt_pct(sens["bubble_effect_pct"], 2)}</b>).
          </div>
          <div style="overflow-x:auto">
            <table class="qt-table" style="border-collapse:separate;border-spacing:5px">
              <thead>
                <tr>
                  <th>سناریوی {meta_sel["fx_label"]} \ سناریوی جهانی مدل</th>
                  <th style="text-align:center">بدبینانه q10 (<span class="num">{fmt_pct(q10_pct, 2)}</span>)</th>
                  <th style="text-align:center">میانه q50 (<span class="num">{fmt_pct(q50_pct, 2)}</span>)</th>
                  <th style="text-align:center">خوش‌بینانه q90 (<span class="num">{fmt_pct(q90_pct, 2)}</span>)</th>
                </tr>
              </thead>
              <tbody>{"".join(sens_rows_html)}</tbody>
            </table>
          </div>
        </div>
        """
    )

    # ماشین‌حساب حجم معامله (Position Sizing) متصل به decision_engine.calculate_position_size
    ref_px_sel, inv_px_sel, inv_src_lbl = _extract_invalidation_level(res_sel)
    bias_sel = str(res_sel.get("projection", {}).get("bias_code", "neutral")) if isinstance(res_sel, dict) else "neutral"

    with st.container(border=True):
        _render_html(
            f"""
            <div class="qt-section-title" style="margin-bottom:6px">
              <span>📐 ماشین‌حساب حجم معامله (Position Sizing) — {meta_sel["instrument_name"]}</span>
              <span class="mut" style="font-size:11px">موتور: decision_engine.calculate_position_size</span>
            </div>
            """
        )

        ps_c1, ps_c2 = st.columns(2)
        with ps_c1:
            total_cap_m = st.number_input(
                "سرمایه کل (میلیون تومان)",
                min_value=1.0,
                max_value=500_000.0,
                value=500.0,
                step=10.0,
                format="%.1f",
                key="iran_ps_capital_m",
            )
        with ps_c2:
            max_risk_pct = st.number_input(
                "حداکثر ریسک مجاز در این معامله (٪)",
                min_value=0.1,
                max_value=10.0,
                value=1.5,
                step=0.25,
                format="%.2f",
                key="iran_ps_max_risk_pct",
            )

        sup_sel = res_sel.get("supervisor") if isinstance(res_sel, dict) else None
        sup_mult_sel = float((sup_sel or {}).get("capital_multiplier", 1.0))
        sup_trust_sel = float((sup_sel or {}).get("trust_score_pct", 100.0))

        ps_res = compute_iran_position_sizing(
            total_capital_million_toman=total_cap_m,
            max_risk_pct=max_risk_pct,
            ref_price=ref_px_sel,
            invalidation_price=inv_px_sel,
            rt_cost_pct=float(meta_sel["rt_cost_pct"]),
            bias_code=bias_sel,
            local_unit_price_toman=float(cur_price_sel),
            supervisor_multiplier=sup_mult_sel,
        )

        if ps_res.get("valid"):
            warn_html = ""
            if ps_res.get("is_bear_warning"):
                warn_html = (
                    '<div style="margin-top:8px;padding:8px 10px;border-radius:8px;'
                    'background:rgba(245,158,11,0.11);border:1px solid rgba(245,158,11,0.40);font-size:11px;line-height:1.6">'
                    '<b class="warn">⚠️ توجه جهت مدل:</b> '
                    'سوگیری فعلی مدل برای این فلز نزولی است یا سطح ابطال بالاتر از قیمت مرجع قرار دارد؛ '
                    'حجم زیر صرفاً بر مبنای فاصله درصدی تا سطح ابطال جهت مدیریت ریسک محاسبه شده است.'
                    '</div>'
                )
            note_html = (
                f'<div class="mut" style="font-size:10.5px;margin-top:5px">ℹ️ {ps_res["note"]}</div>'
                if ps_res.get("note")
                else ""
            )

            px_decimals = 4 if sel_metal == "cu" else 2
            _render_html(
                f"""
                <div class="qt-kpi-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));margin-top:6px">
                  <div class="qt-kpi" style="padding:11px 12px">
                    <div class="mut" style="font-size:10.5px">مبلغ پیشنهادی خرید</div>
                    <div class="up xb num" style="font-size:17px;margin:3px 0">{fmt_dec(ps_res["position_toman"], 0)} تومان</div>
                    <div class="mut num" style="font-size:10.5px">معادل {fmt_dec(ps_res["position_million_toman"], 2)} م.ت ({fmt_dec(ps_res["unit_qty"], 2)} {meta_sel["unit_label"]})</div>
                  </div>
                  <div class="qt-kpi" style="padding:11px 12px">
                    <div class="mut" style="font-size:10.5px">درصد از کل سبد</div>
                    <div class="xb num" style="font-size:17px;color:#38bdf8;margin:3px 0">{fmt_dec(ps_res["portfolio_pct"], 1)}٪</div>
                    <div class="mut num" style="font-size:10.5px">فاصله تا ابطال مدل: {fmt_dec(ps_res["stop_dist_pct"], 2)}٪</div>
                  </div>
                  <div class="qt-kpi" style="padding:11px 12px">
                    <div class="mut" style="font-size:10.5px">حداکثر زیان احتمالی</div>
                    <div class="dn xb num" style="font-size:17px;margin:3px 0">{fmt_dec(ps_res["max_loss_toman"], 0)} تومان</div>
                    <div class="mut num" style="font-size:10.5px">با احتساب کارمزد بورسی: {fmt_dec(ps_res["loss_with_fee_toman"], 0)} ت</div>
                  </div>
                </div>
                <div class="mut" style="font-size:10.5px;margin-top:8px;line-height:1.65">
                  مبنای محاسبه: قیمت مرجع جهانی <b class="num">${fmt_dec(ps_res["ref_price"], px_decimals)}</b> ·
                  سطح ابطال (<span style="color:#f59e0b">Invalidation</span>):
                  <b class="num">${fmt_dec(ps_res["invalidation_price"], px_decimals)}</b>
                  ({inv_src_lbl}) ·
                  ضریب ناظر ارشد: <b class="num">{fmt_dec(ps_res["supervisor_multiplier"], 2)}x</b> (اعتماد ناظر: <b class="num">{fmt_dec(sup_trust_sel, 0)}٪</b>) · وضعیت موتور: <b>{"متصل به decision_engine + Meta-Supervisor" if ps_res["used_engine"] else "فرمول استاندارد پشتیبان"}</b>
                </div>
                {note_html}
                {warn_html}
                """
            )
        else:
            st.warning(str(ps_res.get("reason", "محاسبه حجم معامله ممکن نیست.")))

    # ------------------------------------------------------------------
    # ۳. ماتریس هزینه مبادله و شرط اقتصادی «بازده مورد انتظار > ۲.۵ × هزینه معامله»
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
    # ۴. کارت مستقل آربیتراژ GSR + وضعیت ویژگی‌های کلان جدید (بدون بازمحاسبه تکراری ETF)
    # ------------------------------------------------------------------
    gsr_now = xau_usd / max(xag_usd, 0.01)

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

    ext_snap = get_live_extension_snapshot(master_data, evals=evals)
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
    # ۵. شبیه‌ساز وزن واقعی سبد (با لحاظ نقدینگی تومانی) + هشدار فرسایش تورمی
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
