# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v10.0 (Triple-Head Time-Decayed Ensemble + Quant Price Action)
"""
quant_engine.py
موتور کمی پیشرفته MetalsPro Quant v10
- اندیکاتورهای واقعی OHLCV + ویژگی‌های نمودارخوانی الگوریتمی علّی (Quant Price Action):
  er_10، bb_squeeze، wk_trend (هفتگی با shift(1) پیش از ffill)، clv_5 و vol_z20
- ویژگی‌های کلان توسعه‌یافته: vix_z، t10yie_20d، yc_20d و usdcnh_20d (اختصاصی مس)
- تشخیص رژیم دوگانه: رژیم تکنیکال (trending / ranging / shock) + رژیم کلان
- ماژول ۱: موتور فصلی ۱۵ ساله + نرخ برد، میانه بازده، انحراف معیار و بازه اطمینان ۹۵٪ ویلسون
- ماژول ۲: موتور تطبیق الگوی چندبعدی از فروردین ۱۴۰۰ تا T-15 با حساسیت به هم‌رژیم بودن (er_10 و wk_trend)
- ماژول ۳ (Triple-Head Time-Decayed Walk-Forward Ensemble با نیمه‌عمر ۷۵۰ روز معاملاتی):
  * خروجی ۱ (جهت): ترکیب پویا (alpha در [0.25, 0.75] بر پایه Brier گذشته) از LogisticRegression و HistGradientBoostingClassifier
  * خروجی ۲ (بزرگی نامتقارن): رگرسیون چندکی HistGradientBoostingRegressor برای q10 / q50 / q90 با ترتیب صعودی تضمینی
  * خروجی ۳ (بک‌تست اقتصادی برون‌نمونه‌ای): ورود با شرط p_pred >= 0.56 و هزینه مبادله 0.25% رفت‌وبرگشت
- محاسبه امید ریاضی مستقیم از چندک‌ها (0.25*q10 + 0.50*q50 + 0.25*q90)، نسبت سود به ریسک،
  مخروط اطمینان دم ضخیم تجربی و گارد تقویمی رویدادهای کلان (storage_journal.get_upcoming_macro_events)
- معماری دو مرحله‌ای کش (Daily Core + Live Quote Attachment) با سازگاری کامل با app.py
"""

from __future__ import annotations

import inspect
import math
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_pipeline import METALS_META, MODERN_START_DATE
from jalali_utils import date_to_jalali_str, g2j, j2g, tehran_now
from market_extensions import compute_comex_lme_spread_series, compute_etf_flow_series

try:
    from storage_journal import (
        get_upcoming_macro_events,
        load_wf_lookup_cache,
        save_wf_lookup_cache,
    )
except Exception:
    get_upcoming_macro_events = None
    load_wf_lookup_cache = None
    save_wf_lookup_cache = None

try:
    from fundamental_news_guard import compute_fundamental_and_noise_overlay
except Exception:
    compute_fundamental_and_noise_overlay = None

HORIZON_DAYS = 10            # ۲ هفته آینده = ۱۰ روز معاملاتی
ANALOG_EMBARGO_DAYS = 15     # جلوگیری مطلق از Data Leakage (۱۰ روز افق + ۵ روز حاشیه ایمنی)
SEASONALITY_YEARS = 15       # افق ۱۵ ساله فصلی
TIME_DECAY_HALF_LIFE = 750.0 # نیمه‌عمر وزن‌دهی نمایی زمانی (روز معاملاتی)
BACKTEST_ENTRY_PROB = 0.56   # آستانه ورود استراتژی خرید در بک‌تست برون‌نمونه‌ای
BACKTEST_RT_COST = 0.0025    # هزینه مبادله رفت‌وبرگشت فرضی (0.25%)

_BASE_METAL_FEATURES: List[str] = [
    "f_seas",
    "f_analog",
    "rsi_norm",
    "ema_trend",
    "macd_norm",
    "atr_ratio_log",
    # ویژگی‌های Quant Price Action (همگی علّی)
    "er_10",
    "bb_squeeze",
    "wk_trend",
    "clv_5",
    "vol_z20",
    # ویژگی‌های کلان و جریان پول
    "dxy_20d",
    "tips_20d",
    "vix_z",
    "t10yie_20d",
    "yc_20d",
    "intermarket",
    "etf_flow_20d",
]

FEATURE_NAMES: List[str] = list(_BASE_METAL_FEATURES) + ["comex_lme_spread", "usdcnh_20d"]

# تفکیک علمی ویژگی‌های اختصاصی هر فلز:
# طلا (xau) و نقره (xag): ۱۸ ویژگی پایه (بدون نویز شکاف مس و یوان اختصاصی مس)
# مس (cu): ۲۰ ویژگی (شامل شکاف COMEX-LME و بازده ۲۰ روزه یوان چین)
METAL_FEATURES: Dict[str, List[str]] = {
    "xau": list(_BASE_METAL_FEATURES),
    "xag": list(_BASE_METAL_FEATURES),
    "cu": list(FEATURE_NAMES),
}

FEATURE_LABELS_FA: Dict[str, str] = {
    "f_seas": "فصلی ۱۵ ساله",
    "f_analog": "تطبیق الگوی چندبعدی هم‌رژیم",
    "rsi_norm": "مومنتوم Wilder RSI(14)",
    "ema_trend": "روند EMA20/50 تعدیل‌شده با ATR",
    "macd_norm": "شتاب هیستوگرام MACD",
    "atr_ratio_log": "نسبت نوسان ATR10/ATR50",
    "er_10": "نسبت کارایی کافمن ۱۰ روزه (روند در برابر رنج)",
    "bb_squeeze": "فشردگی باند بولینگر ۲۰ به ۱۲۰ روزه",
    "wk_trend": "هم‌راستایی روند تایم‌فریم هفتگی (علّی)",
    "clv_5": "میانگین ۵ روزه فشار خریدار/فروشنده (CLV)",
    "vol_z20": "زداسکور ۲۰ روزه حجم معاملات",
    "dxy_20d": "روند ۲۰ روزه شاخص دلار (DXY)",
    "tips_20d": "تغییر ۲۰ روزه نرخ واقعی (TIPS 10Y)",
    "vix_z": "زداسکور ۶۰ روزه شاخص نوسان (VIX)",
    "t10yie_20d": "تغییر ۲۰ روزه تورم انتظاری (T10YIE)",
    "yc_20d": "تغییر ۲۰ روزه شیب منحنی بازده (T10Y2Y)",
    "intermarket": "نسبت بین‌بازاری (GSR / Cu-Au)",
    "etf_flow_20d": "جریان پول ۲۰ روزه ETF مرجع",
    "comex_lme_spread": "شکاف قیمتی COMEX-LME (علّی)",
    "usdcnh_20d": "بازده ۲۰ روزه یوان چین (USDCNH)",
}


# ==============================================================================
# 1. توابع آماری پایه (توزیع نرمال و بازه اطمینان ویلسون)
# ==============================================================================
def norm_cdf(x: float) -> float:
    """تابع توزیع تجمعی نرمال استاندارد Φ(x)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """تقریب دقیق معکوس توزیع نرمال استاندارد Φ^-1(p) (الگوریتم Acklam)."""
    p = max(1e-6, min(1.0 - 1e-6, float(p)))
    a = [
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow

    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def wilson_ci_95(wins: int, n: int) -> Tuple[float, float]:
    """بازه اطمینان ۹۵٪ ویلسون (Wilson Score Interval) برای نرخ برد."""
    if n <= 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p_hat = wins / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ==============================================================================
# 2. اندیکاتورهای واقعی تکنیکال و Quant Price Action (همگی کاملاً علّی)
# ==============================================================================
def calc_ema(series: pd.Series, span: int) -> pd.Series:
    """میانگین متحرک نمایی استاندارد."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def calc_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """شاخص قدرت نسبی وایلدر واقعی (Wilder RMA Smoothing)."""
    vals = close.astype(float).values
    n = len(vals)
    rsi = np.full(n, np.nan, dtype=float)
    if n <= period:
        return pd.Series(rsi, index=close.index, name=f"rsi_{period}")

    diffs = np.diff(vals)
    gains = np.where(diffs > 0.0, diffs, 0.0)
    losses = np.where(diffs < 0.0, -diffs, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    def _to_rsi(ag: float, al: float) -> float:
        if al < 1e-12:
            return 100.0 if ag > 1e-12 else 50.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    rsi[period] = _to_rsi(avg_gain, avg_loss)
    for i in range(period, len(diffs)):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period
        rsi[i + 1] = _to_rsi(avg_gain, avg_loss)

    return pd.Series(rsi, index=close.index, name=f"rsi_{period}")


def calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """میانگین دامنه واقعی (Wilder ATR) بر مبنای OHLC روزهای معاملاتی."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_vals = tr.astype(float).values
    n = len(tr_vals)
    atr = np.full(n, np.nan, dtype=float)
    if n <= period:
        return pd.Series(atr, index=close.index, name=f"atr_{period}")

    init_val = float(np.nanmean(tr_vals[1 : period + 1]))
    atr[period] = init_val
    cur = init_val
    for i in range(period + 1, n):
        v = tr_vals[i]
        if not np.isnan(v):
            cur = (cur * (period - 1) + v) / period
        atr[i] = cur

    return pd.Series(atr, index=close.index, name=f"atr_{period}")


def calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """محاسبه MACD، خط سیگنال و هیستوگرام."""
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def compute_indicators_df(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """
    محاسبه تمام اندیکاتورهای تکنیکال و ویژگی‌های نمودارخوانی الگوریتمی (Quant Price Action)
    روی OHLCV یک فلز به‌صورت کاملاً علّی (صفر Data Leakage).
    """
    df = ohlcv_df.copy()
    c = df["Close"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)

    # اندیکاتورهای پایه
    df["rsi14"] = calc_wilder_rsi(c, 14)
    df["ema20"] = calc_ema(c, 20)
    df["ema50"] = calc_ema(c, 50)
    macd_line, macd_sig, macd_hist = calc_macd(c)
    df["macd"] = macd_line
    df["macd_signal"] = macd_sig
    df["macd_hist"] = macd_hist

    df["atr10"] = calc_atr(h, l, c, 10)
    df["atr14"] = calc_atr(h, l, c, 14)
    df["atr50"] = calc_atr(h, l, c, 50)
    df["atr_ratio"] = df["atr10"] / df["atr50"].replace(0.0, np.nan)
    df["log_ret_1d"] = np.log(c / c.shift(1))
    df["vol20"] = df["log_ret_1d"].rolling(20, min_periods=12).std()

    # ۱. نسبت کارایی کافمن ۱۰ روزه (Kaufman Efficiency Ratio — علّی)
    net_move_10 = (c - c.shift(10)).abs()
    path_sum_10 = c.diff().abs().rolling(10, min_periods=10).sum()
    er_vals = np.where(
        path_sum_10.notna(),
        np.where(path_sum_10 > 1e-12, net_move_10 / path_sum_10, 0.0),
        np.nan,
    )
    df["er_10"] = pd.Series(er_vals, index=df.index, dtype=float).clip(0.0, 1.0)

    # ۲. فشردگی باند بولینگر (لگاریتم نسبت عرض باند ۲۰ روزه به میانگین ۱۲۰ روزه آن — علّی)
    sma20 = c.rolling(20, min_periods=20).mean()
    std20 = c.rolling(20, min_periods=20).std()
    bb_width = (4.0 * std20) / sma20.replace(0.0, np.nan)
    bb_width_ma120 = bb_width.rolling(120, min_periods=40).mean()
    bb_ratio = (bb_width / bb_width_ma120.replace(0.0, np.nan)).clip(lower=0.2, upper=5.0)
    df["bb_width"] = bb_width
    df["bb_squeeze"] = np.log(bb_ratio)

    # ۳. هم‌راستایی تایم‌فریم هفتگی کاملاً علّی (resample پایان هفته -> EMA8/20 & ATR_w -> shift(1) -> ffill)
    wk_df = pd.DataFrame(
        {
            "High": h.resample("W-FRI", label="right", closed="right").max(),
            "Low": l.resample("W-FRI", label="right", closed="right").min(),
            "Close": c.resample("W-FRI", label="right", closed="right").last(),
        }
    ).dropna(subset=["High", "Low", "Close"])
    if len(wk_df) >= 21:
        ema8_w = calc_ema(wk_df["Close"], 8)
        ema20_w = calc_ema(wk_df["Close"], 20)
        atr_w = calc_atr(wk_df["High"], wk_df["Low"], wk_df["Close"], 14).replace(0.0, np.nan)
        wk_trend_w = ((ema8_w - ema20_w) / atr_w).clip(-5.0, 5.0)
        # shift(1) پیش از reindex به روزانه تضمین می‌کند هیچ اطلاعاتی از کندل هفتگی بسته‌نشده نشت نکند
        df["wk_trend"] = wk_trend_w.shift(1).reindex(df.index, method="ffill")
    else:
        df["wk_trend"] = pd.Series(0.0, index=df.index, dtype=float)

    # ۴. میانگین ۵ روزه موقعیت کلوز در دامنه کندل (CLV — فشار خریدار/فروشنده)
    hl_range = h - l
    clv_vals = np.where(hl_range > 1e-12, ((c - l) - (h - c)) / hl_range, 0.0)
    df["clv"] = pd.Series(clv_vals, index=df.index, dtype=float).clip(-1.0, 1.0)
    df["clv_5"] = df["clv"].rolling(5, min_periods=3).mean().clip(-1.0, 1.0)

    # ۵. زداسکور ۲۰ روزه حجم معاملات (در صورت وجود حجم معتبر، وگرنه ۰)
    if "Volume" in df.columns:
        vol_s = pd.to_numeric(df["Volume"], errors="coerce")
        if int((vol_s.fillna(0.0) > 0.0).sum()) >= 30:
            v_ma20 = vol_s.rolling(20, min_periods=12).mean()
            v_sd20 = vol_s.rolling(20, min_periods=12).std()
            vz_vals = np.where(
                v_sd20.notna() & (v_sd20 > 1e-12) & vol_s.notna(),
                (vol_s - v_ma20) / v_sd20,
                0.0,
            )
            df["vol_z20"] = pd.Series(vz_vals, index=df.index, dtype=float).fillna(0.0).clip(-4.0, 4.0)
        else:
            df["vol_z20"] = pd.Series(0.0, index=df.index, dtype=float)
    else:
        df["vol_z20"] = pd.Series(0.0, index=df.index, dtype=float)

    return df


# ==============================================================================
# 2.5. تشخیص رژیم تکنیکال (ساختار بازار: رونددار / نوسانی-رنج / شوک نوسانی)
# ==============================================================================
def classify_technical_regime(ind_df: pd.DataFrame) -> Dict:
    """
    تشخیص رژیم تکنیکال ساختار بازار بر پایه نسبت کارایی کافمن (er_10) و نسبت نوسان (atr_ratio):
    - "shock": شوک نوسانی (انبساط شدید نوسان، atr_ratio >= 1.45)
    - "trending": رونددار (جهت‌داری بالا، er_10 >= 0.42 و خارج از شوک)
    - "ranging": نوسانی / رنج (جهت‌داری پایین و نوسان عادی)
    """
    er_val = float(ind_df["er_10"].dropna().iloc[-1]) if "er_10" in ind_df.columns and ind_df["er_10"].notna().any() else 0.30
    atr_r = float(ind_df["atr_ratio"].dropna().iloc[-1]) if "atr_ratio" in ind_df.columns and ind_df["atr_ratio"].notna().any() else 1.0
    bb_sq = float(ind_df["bb_squeeze"].dropna().iloc[-1]) if "bb_squeeze" in ind_df.columns and ind_df["bb_squeeze"].notna().any() else 0.0
    wk_tr = float(ind_df["wk_trend"].dropna().iloc[-1]) if "wk_trend" in ind_df.columns and ind_df["wk_trend"].notna().any() else 0.0
    clv5 = float(ind_df["clv_5"].dropna().iloc[-1]) if "clv_5" in ind_df.columns and ind_df["clv_5"].notna().any() else 0.0

    if atr_r >= 1.45:
        code = "shock"
        label = "شوک نوسانی (Volatility Shock)"
        color = "#ef4444"
        summary = (
            "دامنه نوسان کوتاه‌مدت به‌شدت فراتر از میانگین بلندمدت رفته است؛ "
            "ریسک شکست‌های کاذب و جهش‌های دوطرفه بالاست و کاهش حجم معامله ضروری است."
        )
    elif er_val >= 0.42:
        code = "trending"
        label = "رونددار (Trending)"
        color = "#10b981"
        summary = (
            "نسبت کارایی کافمن حرکت جهت‌دار و کم‌نویز را تأیید می‌کند؛ "
            "پیروی از روند غالب و هم‌راستایی با تایم‌فریم هفتگی اولویت دارد."
        )
    else:
        code = "ranging"
        label = "نوسانی / رنج (Ranging)"
        color = "#f59e0b"
        summary = (
            "بازار فاقد روند پایدار و در فاز نوسان محدود قرار دارد؛ "
            "واکنش به سطوح حمایت و مقاومت کلیدی و پرهیز از تعقیب قیمت در اولویت است."
        )

    return {
        "code": code,
        "label": label,
        "color": color,
        "summary": summary,
        "metrics": {
            "er_10": er_val,
            "atr_ratio": atr_r,
            "bb_squeeze": bb_sq,
            "wk_trend": wk_tr,
            "clv_5": clv5,
        },
    }


def _classify_tech_regime_scalar(er_val: float, atr_r: float) -> str:
    """برچسب سریع رژیم تکنیکال برای یک نقطه زمانی مشخص."""
    if np.isfinite(atr_r) and atr_r >= 1.45:
        return "shock"
    if np.isfinite(er_val) and er_val >= 0.42:
        return "trending"
    return "ranging"


# ==============================================================================
# 3. ماژول ۱: موتور فصلی ۱۵ ساله (بازه تقویمی + Wilson 95% CI)
# ==============================================================================
def compute_seasonality_15y(
    close_series: pd.Series,
    ref_date: date,
    lookback_years: int = SEASONALITY_YEARS,
) -> Dict:
    """
    تطبیق ۲ هفته اخیر با همان بازه تقویمی در ۱۰ تا ۱۵ سال گذشته (صرفاً سال‌های پیش از ref_date).
    محاسبه نرخ برد، میانه بازده ۱۰ روز معاملاتی بعد، انحراف معیار و بازه اطمینان ۹۵٪ ویلسون.
    """
    s = close_series.dropna().sort_index()
    idx_dates = s.index
    vals = s.values.astype(float)
    n_total = len(s)

    cur_jy, cur_jm, cur_jd = g2j(ref_date.year, ref_date.month, ref_date.day)
    yearly_records: List[Dict] = []

    for jy in range(cur_jy - lookback_years, cur_jy):
        anchor_g = j2g(jy, cur_jm, cur_jd)
        anchor_ts = pd.Timestamp(anchor_g)

        pos = int(idx_dates.searchsorted(anchor_ts, side="right")) - 1
        if pos < HORIZON_DAYS or pos + HORIZON_DAYS >= n_total:
            continue
        if abs((idx_dates[pos].date() - anchor_g).days) > 6:
            continue
        if idx_dates[pos + HORIZON_DAYS].date() >= ref_date:
            continue

        past_slice = vals[pos - HORIZON_DAYS : pos + 1]
        fut_slice = vals[pos : pos + HORIZON_DAYS + 1]
        base_past = float(past_slice[0])
        anchor_px = float(vals[pos])

        past_pct = (anchor_px / base_past - 1.0) * 100.0
        next_pct = (float(fut_slice[-1]) / anchor_px - 1.0) * 100.0

        yearly_records.append(
            {
                "jy": jy,
                "gy": anchor_g.year,
                "anchor_dt": idx_dates[pos].date(),
                "past_pct": past_pct,
                "next_pct": next_pct,
                "past_path_pct": ((past_slice / base_past) - 1.0) * 100.0,
                "fut_path_pct": ((fut_slice / anchor_px) - 1.0) * 100.0,
            }
        )

    next_rets = np.array([r["next_pct"] for r in yearly_records], dtype=float)
    n_years = len(next_rets)
    wins = int(np.sum(next_rets > 0.0)) if n_years > 0 else 0
    win_rate = (wins / float(n_years)) if n_years > 0 else 0.5
    ci_lo, ci_hi = wilson_ci_95(wins, n_years)
    median_ret = float(np.median(next_rets)) if n_years > 0 else 0.0
    mean_ret = float(np.mean(next_rets)) if n_years > 0 else 0.0
    std_ret = float(np.std(next_rets, ddof=1)) if n_years > 1 else 0.0
    smoothed_prob = (wins + 2.0) / (n_years + 4.0)

    return {
        "n_years": n_years,
        "wins": wins,
        "win_rate": win_rate,
        "win_rate_pct": win_rate * 100.0,
        "smoothed_prob": smoothed_prob,
        "wilson_lo_pct": ci_lo * 100.0,
        "wilson_hi_pct": ci_hi * 100.0,
        "median_ret": median_ret,
        "mean_ret": mean_ret,
        "std_ret": std_ret,
        "records": yearly_records,
    }


def _compute_causal_seasonality_series(close_series: pd.Series, lookback_years: int = SEASONALITY_YEARS) -> pd.Series:
    """
    محاسبه برداری و کاملاً علّی (Causal) ویژگی فصلی ۱۵ ساله برای کل تاریخچه (بدون هیچ Data Leakage).
    """
    s = close_series.dropna().sort_index()
    dates = s.index
    vals = s.values.astype(float)
    n = len(vals)

    fwd_up = np.full(n, np.nan, dtype=float)
    if n > HORIZON_DAYS:
        fwd_up[:-HORIZON_DAYS] = (vals[HORIZON_DAYS:] > vals[:-HORIZON_DAYS]).astype(float)

    years = dates.year.values
    doys = dates.dayofyear.values

    year_map: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for y in np.unique(years):
        mask = years == y
        year_map[int(y)] = (doys[mask], fwd_up[mask], np.where(mask)[0])

    out = np.full(n, 0.0, dtype=float)
    for i in range(n):
        cur_y = int(years[i])
        cur_doy = int(doys[i])
        wins = 0.0
        cnt = 0.0
        for py in range(cur_y - lookback_years, cur_y):
            if py not in year_map:
                continue
            p_doys, p_up, p_idxs = year_map[py]
            diffs = np.abs(p_doys - cur_doy)
            best_j = int(np.argmin(diffs))
            if diffs[best_j] <= 4:
                orig_idx = int(p_idxs[best_j])
                if orig_idx + HORIZON_DAYS < i and not np.isnan(p_up[best_j]):
                    wins += p_up[best_j]
                    cnt += 1.0
        out[i] = ((wins + 2.0) / (cnt + 4.0)) - 0.5

    return pd.Series(out, index=dates, name="f_seas")


# ==============================================================================
# 4. ماژول ۲: موتور تطبیق الگوی ۱۴۰۰ تا امروز (چندبعدی + هم‌رژیم + ضد Data Leakage)
# ==============================================================================
def _build_pattern_descriptors(ind_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    استخراج بردار ویژگی ۱۵ بعدی هر پنجره ۱۰ روزه برای تطبیق الگو:
    1) شکل مسیر نرمال‌شده ۱۰ روزه (۱۰ بعد) + بازده تعدیل‌شده ۱۰ روزه
    2) نسبت نوسان log(ATR10 / ATR50)
    3) مومنتوم (RSI14 - 50) / 20
    4) هم‌رژیم بودن ساختاری: نسبت کارایی کافمن (er_10) + هم‌راستایی روند هفتگی علّی (wk_trend)
    """
    close = ind_df["Close"].values.astype(float)
    rsi = ind_df["rsi14"].values.astype(float)
    atr_ratio = ind_df["atr_ratio"].values.astype(float)
    vol20 = ind_df["vol20"].values.astype(float)
    er_10 = ind_df["er_10"].values.astype(float) if "er_10" in ind_df.columns else np.full(len(close), 0.30)
    wk_trend = ind_df["wk_trend"].values.astype(float) if "wk_trend" in ind_df.columns else np.zeros(len(close))
    n = len(close)

    # ماتریس (n, 15): ۱۰ شکل مسیر + z_ret_10d + atr_log + rsi_z + er_10 + wk_trend
    desc = np.full((n, 15), np.nan, dtype=float)
    valid = np.zeros(n, dtype=bool)
    fwd_ret_pct = np.full(n, np.nan, dtype=float)

    for i in range(HORIZON_DAYS, n):
        win = close[i - HORIZON_DAYS : i + 1]
        if (
            np.any(win <= 0)
            or np.isnan(rsi[i])
            or np.isnan(atr_ratio[i])
            or atr_ratio[i] <= 0
            or np.isnan(er_10[i])
        ):
            continue

        log_path = np.log(win / win[0])[1:]  # طول ۱۰
        p_std = float(np.std(log_path))
        if p_std < 1e-8:
            shape_vec = np.zeros(HORIZON_DAYS, dtype=float)
        else:
            shape_vec = (log_path - float(np.mean(log_path))) / p_std

        v20 = float(vol20[i]) if (not np.isnan(vol20[i]) and vol20[i] > 1e-6) else 0.01
        z_ret_10d = float(np.clip(log_path[-1] / (v20 * math.sqrt(HORIZON_DAYS)), -4.0, 4.0))
        atr_log = float(np.clip(math.log(atr_ratio[i]), -1.5, 1.5))
        rsi_z = float((rsi[i] - 50.0) / 20.0)
        er_val = float(np.clip(er_10[i], 0.0, 1.0))
        wk_val = float(np.clip(wk_trend[i], -5.0, 5.0)) if not np.isnan(wk_trend[i]) else 0.0

        desc[i, :10] = shape_vec
        desc[i, 10] = z_ret_10d
        desc[i, 11] = atr_log
        desc[i, 12] = rsi_z
        desc[i, 13] = er_val
        desc[i, 14] = wk_val
        valid[i] = True

        if i + HORIZON_DAYS < n:
            fwd_ret_pct[i] = (close[i + HORIZON_DAYS] / close[i] - 1.0) * 100.0

    return desc, valid, fwd_ret_pct


# وزن‌های فاصله چندبعدی (مجموع = ۱.۰۰):
# شکل مسیر (۴۵٪)، بازده نرمال‌شده (۱۱٪)، نسبت نوسان ATR (۱۲٪)، مومنتوم RSI (۱۰٪)،
# هم‌رژیم بودن کافمن er_10 (۱۱٪) و هم‌راستایی تایم‌فریم هفتگی wk_trend (۱۱٪)
_ANALOG_WEIGHTS = np.array(
    [0.045] * 10 + [0.11, 0.12, 0.10, 0.11, 0.11],
    dtype=float,
)
_ANALOG_SCALES = np.array(
    [1.35] * 10 + [1.40, 0.45, 1.00, 0.30, 1.50],
    dtype=float,
)


def _weighted_distances(target_vec: np.ndarray, cand_matrix: np.ndarray) -> np.ndarray:
    """فاصله اقلیدسی وزنی نرمال‌شده میان پنجره هدف و تمام نامزدها (حساس به رژیم ساختاری)."""
    diff = (cand_matrix - target_vec) / _ANALOG_SCALES
    sq_dist = np.sum(_ANALOG_WEIGHTS * (diff * diff), axis=1)
    return np.sqrt(np.maximum(sq_dist, 0.0))


def find_analog_patterns(
    ind_df: pd.DataFrame,
    start_date: str = MODERN_START_DATE,
    embargo_days: int = ANALOG_EMBARGO_DAYS,
    top_k: int = 4,
) -> Dict:
    """
    جستجوی الگوهای مشابه صرفاً از فروردین ۱۴۰۰ (2021-03-21) تا ۱۵ روز معاملاتی قبل از امروز
    با حساسیت به شکل مسیر، ATR، RSI و هم‌رژیم بودن ساختاری (er_10 و wk_trend).
    استخراج ۴ دوره غیرهم‌پوشان با بالاترین شباهت + مسیر ۲ هفته قبل و ۲ هفته بعد هر دوره.
    """
    desc, valid, fwd_ret_pct = _build_pattern_descriptors(ind_df)
    dates = ind_df.index
    close = ind_df["Close"].values.astype(float)
    n = len(ind_df)
    target_idx = n - 1

    if target_idx < HORIZON_DAYS + embargo_days or not valid[target_idx]:
        return {
            "top_analogs": [],
            "n_candidates": 0,
            "kernel_prob_up": 0.5,
            "current_path_pct": np.zeros(HORIZON_DAYS + 1),
            "start_date_used": start_date,
            "embargo_cutoff_date": None,
        }

    start_ts = pd.Timestamp(start_date)
    start_pos = int(dates.searchsorted(start_ts, side="left"))
    min_cand_idx = max(HORIZON_DAYS, start_pos + HORIZON_DAYS)
    max_cand_idx = target_idx - embargo_days

    if max_cand_idx <= min_cand_idx:
        return {
            "top_analogs": [],
            "n_candidates": 0,
            "kernel_prob_up": 0.5,
            "current_path_pct": ((close[target_idx - HORIZON_DAYS : target_idx + 1] / close[target_idx]) - 1.0) * 100.0,
            "start_date_used": start_date,
            "embargo_cutoff_date": dates[max(0, max_cand_idx)].date(),
        }

    cand_indices = np.arange(min_cand_idx, max_cand_idx + 1)
    mask = valid[cand_indices] & (~np.isnan(fwd_ret_pct[cand_indices]))
    cand_indices = cand_indices[mask]

    if len(cand_indices) == 0:
        return {
            "top_analogs": [],
            "n_candidates": 0,
            "kernel_prob_up": 0.5,
            "current_path_pct": ((close[target_idx - HORIZON_DAYS : target_idx + 1] / close[target_idx]) - 1.0) * 100.0,
            "start_date_used": start_date,
            "embargo_cutoff_date": dates[max_cand_idx].date(),
        }

    dists = _weighted_distances(desc[target_idx], desc[cand_indices])
    order = np.argsort(dists)

    chosen: List[Dict] = []
    chosen_idxs: List[int] = []
    for o in order:
        ci = int(cand_indices[o])
        if all(abs(ci - prev_ci) >= HORIZON_DAYS for prev_ci in chosen_idxs):
            d_val = float(dists[o])
            sim_pct = int(round(max(25.0, min(99.0, math.exp(-0.45 * d_val * d_val) * 100.0))))
            anchor_px = float(close[ci])
            past_win = close[ci - HORIZON_DAYS : ci + 1]
            fut_win = close[ci : ci + HORIZON_DAYS + 1]

            er_ci = float(ind_df["er_10"].iloc[ci]) if "er_10" in ind_df.columns else 0.30
            atr_r_ci = float(ind_df["atr_ratio"].iloc[ci])
            wk_ci = float(ind_df["wk_trend"].iloc[ci]) if "wk_trend" in ind_df.columns and pd.notna(ind_df["wk_trend"].iloc[ci]) else 0.0

            chosen.append(
                {
                    "idx": ci,
                    "from_dt": dates[ci - HORIZON_DAYS].date(),
                    "to_dt": dates[ci].date(),
                    "fut_end_dt": dates[ci + HORIZON_DAYS].date(),
                    "jalali_end": date_to_jalali_str(dates[ci].date()),
                    "dist": d_val,
                    "sim": sim_pct,
                    "prev_pct": (anchor_px / float(past_win[0]) - 1.0) * 100.0,
                    "next_pct": (float(fut_win[-1]) / anchor_px - 1.0) * 100.0,
                    "atr_ratio": atr_r_ci,
                    "rsi14": float(ind_df["rsi14"].iloc[ci]),
                    "er_10": er_ci,
                    "wk_trend": wk_ci,
                    "tech_regime": _classify_tech_regime_scalar(er_ci, atr_r_ci),
                    "past_path_pct": ((past_win / anchor_px) - 1.0) * 100.0,
                    "fut_path_pct": ((fut_win / anchor_px) - 1.0) * 100.0,
                }
            )
            chosen_idxs.append(ci)
            if len(chosen) >= top_k:
                break

    kw = np.exp(-0.75 * (dists * dists))
    y_cand = (fwd_ret_pct[cand_indices] > 0.0).astype(float)
    kernel_prob_up = float((np.sum(kw * y_cand) + 1.0) / (np.sum(kw) + 2.0))

    cur_win = close[target_idx - HORIZON_DAYS : target_idx + 1]
    cur_path_pct = ((cur_win / float(cur_win[-1])) - 1.0) * 100.0

    return {
        "top_analogs": chosen,
        "n_candidates": int(len(cand_indices)),
        "kernel_prob_up": kernel_prob_up,
        "current_path_pct": cur_path_pct,
        "start_date_used": start_date,
        "embargo_cutoff_date": dates[max_cand_idx].date(),
    }


def _compute_causal_analog_series(
    ind_df: pd.DataFrame,
    embargo_days: int = ANALOG_EMBARGO_DAYS,
    rolling_lookback: int = 1350,
) -> pd.Series:
    """
    محاسبه علّی ویژگی تطبیق الگوی چندبعدی هم‌رژیم (f_analog) برای کل تاریخچه (صفر Data Leakage).
    """
    desc, valid, fwd_ret_pct = _build_pattern_descriptors(ind_df)
    dates = ind_df.index
    n = len(ind_df)
    modern_ts = pd.Timestamp(MODERN_START_DATE)
    modern_pos = int(dates.searchsorted(modern_ts, side="left"))

    out = np.full(n, 0.0, dtype=float)
    valid_lbl = valid & (~np.isnan(fwd_ret_pct))
    y_all = np.where(np.isnan(fwd_ret_pct), 0.0, (fwd_ret_pct > 0.0).astype(float))

    scale_factor = np.sqrt(_ANALOG_WEIGHTS) / _ANALOG_SCALES
    scaled_desc = np.where(np.isnan(desc), 0.0, desc) * scale_factor
    sq_norms = np.sum(scaled_desc * scaled_desc, axis=1)

    for i in range(HORIZON_DAYS + embargo_days + 40, n):
        if not valid[i]:
            continue
        hi = i - embargo_days
        if i >= modern_pos + 250:
            lo = max(HORIZON_DAYS, modern_pos + HORIZON_DAYS)
        else:
            lo = max(HORIZON_DAYS, i - rolling_lookback)

        if hi - lo < 30:
            continue

        mask_slice = valid_lbl[lo : hi + 1]
        if int(np.sum(mask_slice)) < 20:
            continue

        c_mat = scaled_desc[lo : hi + 1][mask_slice]
        c_norms = sq_norms[lo : hi + 1][mask_slice]
        c_y = y_all[lo : hi + 1][mask_slice]

        sq_d = np.maximum(c_norms + sq_norms[i] - 2.0 * (c_mat @ scaled_desc[i]), 0.0)
        k_top = min(15, len(sq_d))
        part_idx = np.argpartition(sq_d, k_top - 1)[:k_top]
        sq_sub = sq_d[part_idx]
        y_sub = c_y[part_idx]
        kw = np.exp(-0.75 * sq_sub)
        prob = float((np.sum(kw * y_sub) + 1.0) / (np.sum(kw) + 2.0))
        out[i] = prob - 0.5

    return pd.Series(out, index=dates, name="f_analog")


# ==============================================================================
# 5. ماژول ۳: ماتریس ویژگی‌ها + موتور ترکیبی سه‌خروجی با وزن‌دهی زمانی (v10)
# ==============================================================================
def _lookup_macro_series(closes_all: pd.DataFrame, candidates: Tuple[str, ...]) -> Optional[pd.Series]:
    """جستجوی امن ستون کلان در master_data['closes'] با پوشش نام‌های کوچک/بزرگ."""
    if closes_all is None or closes_all.empty:
        return None
    lower_map = {str(col).lower(): col for col in closes_all.columns}
    for cand in candidates:
        if cand in closes_all.columns:
            s = closes_all[cand]
            if s.notna().sum() > 30:
                return s
        low_c = cand.lower()
        if low_c in lower_map:
            s = closes_all[lower_map[low_c]]
            if s.notna().sum() > 30:
                return s
    return None


def build_feature_matrix(metal: str, master_data: Dict) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    ساخت ماتریس ویژگی‌های اختصاصی هر فلز (METAL_FEATURES[metal]) به‌صورت پیوسته و کاملاً علّی:
    - طلا و نقره: ۱۸ ویژگی (پایه + Quant Price Action + کلان جدید)
    - مس: ۲۰ ویژگی (افزودن comex_lme_spread و usdcnh_20d)
    - برچسب باینری هدف: y_t = I(P_{t+10} > P_t)
    """
    active_features = list(METAL_FEATURES.get(metal, FEATURE_NAMES))
    ohlcv_metal = master_data["ohlcv"][metal]
    closes_all = master_data["closes"]
    ind_df = compute_indicators_df(ohlcv_metal)

    idx = ind_df.index
    c = ind_df["Close"].astype(float)
    atr14 = ind_df["atr14"].replace(0.0, np.nan)

    # ۱. ویژگی فصلی ۱۵ ساله علّی
    f_seas = _compute_causal_seasonality_series(c, lookback_years=SEASONALITY_YEARS)

    # ۲. ویژگی تطبیق الگوی چندبعدی هم‌رژیم علّی
    f_analog = _compute_causal_analog_series(ind_df, embargo_days=ANALOG_EMBARGO_DAYS)

    # ۳ تا ۶. ویژگی‌های تکنیکال پایه
    rsi_norm = (ind_df["rsi14"] - 50.0) / 20.0
    ema_trend = ((ind_df["ema20"] - ind_df["ema50"]) / atr14).clip(-5.0, 5.0)
    macd_norm = (ind_df["macd_hist"] / atr14).clip(-3.0, 3.0)
    atr_ratio_log = np.log(ind_df["atr_ratio"].clip(lower=0.25, upper=4.0))

    # ۷ تا ۱۱. ویژگی‌های Quant Price Action (همگی علّی)
    er_10 = ind_df["er_10"].clip(0.0, 1.0)
    bb_squeeze = ind_df["bb_squeeze"].clip(-2.0, 2.0)
    wk_trend = ind_df["wk_trend"].clip(-5.0, 5.0)
    clv_5 = ind_df["clv_5"].clip(-1.0, 1.0)
    vol_z20 = ind_df["vol_z20"].clip(-4.0, 4.0)

    # ۱۲. روند ۲۰ روزه شاخص دلار (DXY)
    s_dxy = _lookup_macro_series(closes_all, ("dxy", "DXY"))
    if s_dxy is not None:
        dxy_aligned = s_dxy.reindex(idx).ffill(limit=5)
        dxy_20d = np.log(dxy_aligned / dxy_aligned.shift(20)).clip(-0.15, 0.15)
    else:
        dxy_20d = pd.Series(0.0, index=idx)

    # ۱۳. تغییر ۲۰ روزه نرخ بهره واقعی ۱۰ ساله (TIPS 10Y)
    s_tips = _lookup_macro_series(closes_all, ("tips", "TIPS", "DFII10"))
    if s_tips is not None:
        tips_aligned = s_tips.reindex(idx).ffill(limit=5)
        tips_20d = (tips_aligned - tips_aligned.shift(20)).clip(-1.5, 1.5)
    else:
        tips_20d = pd.Series(0.0, index=idx)

    # ۱۴. زداسکور ۶۰ روزه VIX (کاملاً علّی)
    s_vix = _lookup_macro_series(closes_all, ("vix", "VIX", "^VIX"))
    if s_vix is not None:
        vix_aligned = s_vix.reindex(idx).ffill(limit=5)
        vix_m60 = vix_aligned.rolling(60, min_periods=30).mean()
        vix_sd60 = vix_aligned.rolling(60, min_periods=30).std().replace(0.0, np.nan)
        vix_z = ((vix_aligned - vix_m60) / vix_sd60).clip(-4.0, 4.0)
    else:
        vix_z = pd.Series(0.0, index=idx)

    # ۱۵. تغییر ۲۰ روزه تورم انتظاری (T10YIE)
    s_t10yie = _lookup_macro_series(closes_all, ("t10yie", "T10YIE"))
    if s_t10yie is not None:
        t10yie_aligned = s_t10yie.reindex(idx).ffill(limit=5)
        t10yie_20d = (t10yie_aligned - t10yie_aligned.shift(20)).clip(-1.5, 1.5)
    else:
        t10yie_20d = pd.Series(0.0, index=idx)

    # ۱۶. تغییر ۲۰ روزه شیب منحنی بازده (T10Y2Y)
    s_yc = _lookup_macro_series(closes_all, ("t10y2y", "T10Y2Y", "yc", "yield_curve"))
    if s_yc is not None:
        yc_aligned = s_yc.reindex(idx).ffill(limit=5)
        yc_20d = (yc_aligned - yc_aligned.shift(20)).clip(-1.5, 1.5)
    else:
        yc_20d = pd.Series(0.0, index=idx)

    # ۱۷. متغیر بین‌بازاری (GSR برای طلا/نقره، نسبت مس به طلا برای مس)
    if metal in ("xau", "xag") and ("xau" in closes_all.columns and "xag" in closes_all.columns):
        xau_s = closes_all["xau"].reindex(idx).ffill(limit=5)
        xag_s = closes_all["xag"].reindex(idx).ffill(limit=5)
        gsr = xau_s / xag_s.replace(0.0, np.nan)
        gsr_mean = gsr.rolling(60, min_periods=30).mean()
        gsr_std = gsr.rolling(60, min_periods=30).std().replace(0.0, np.nan)
        intermarket = ((gsr - gsr_mean) / gsr_std).clip(-3.5, 3.5)
    elif "cu" in closes_all.columns and "xau" in closes_all.columns:
        cu_s = closes_all["cu"].reindex(idx).ffill(limit=5)
        xau_s = closes_all["xau"].reindex(idx).ffill(limit=5)
        cu_au = cu_s / xau_s.replace(0.0, np.nan)
        intermarket = np.log(cu_au / cu_au.shift(20)).clip(-0.25, 0.25)
    else:
        intermarket = pd.Series(0.0, index=idx)

    # ۱۸. جریان پول ۲۰ روزه ETF مرجع (GLD / SLV / CPER) — علّی
    etf_flow_20d = compute_etf_flow_series(metal, idx)

    feature_pool: Dict[str, pd.Series] = {
        "f_seas": f_seas,
        "f_analog": f_analog,
        "rsi_norm": rsi_norm,
        "ema_trend": ema_trend,
        "macd_norm": macd_norm,
        "atr_ratio_log": atr_ratio_log,
        "er_10": er_10,
        "bb_squeeze": bb_squeeze,
        "wk_trend": wk_trend,
        "clv_5": clv_5,
        "vol_z20": vol_z20,
        "dxy_20d": dxy_20d,
        "tips_20d": tips_20d,
        "vix_z": vix_z,
        "t10yie_20d": t10yie_20d,
        "yc_20d": yc_20d,
        "intermarket": intermarket,
        "etf_flow_20d": etf_flow_20d,
    }

    # ۱۹. شکاف قیمتی COMEX-LME — اختصاصی مس
    if "comex_lme_spread" in active_features:
        cu_close_ref = closes_all["cu"] if "cu" in closes_all.columns else pd.Series(dtype=float)
        feature_pool["comex_lme_spread"] = compute_comex_lme_spread_series(cu_close_ref, idx)

    # ۲۰. بازده لگاریتمی ۲۰ روزه یوان چین (USDCNH) — اختصاصاً فقط در METAL_FEATURES["cu"]
    if "usdcnh_20d" in active_features:
        s_cnh = _lookup_macro_series(closes_all, ("usdcnh", "USDCNH", "cnh", "USDCNH=X", "CNH=X"))
        if s_cnh is not None:
            cnh_aligned = s_cnh.reindex(idx).ffill(limit=5)
            feature_pool["usdcnh_20d"] = np.log(cnh_aligned / cnh_aligned.shift(20)).clip(-0.15, 0.15)
        else:
            feature_pool["usdcnh_20d"] = pd.Series(0.0, index=idx)

    X = pd.DataFrame({col: feature_pool[col] for col in active_features}, index=idx)
    X = X.replace([np.inf, -np.inf], np.nan)

    # پر کردن امن مقادیر گمشده صرفاً کلان/جریان/حجم با ۰ (خنثی) پس از آغاز دوره معتبر تکنیکال
    neutral_fill_cols = (
        "dxy_20d",
        "tips_20d",
        "vix_z",
        "t10yie_20d",
        "yc_20d",
        "intermarket",
        "etf_flow_20d",
        "comex_lme_spread",
        "usdcnh_20d",
        "vol_z20",
    )
    for col in neutral_fill_cols:
        if col in X.columns:
            X[col] = X[col].fillna(0.0)

    # برچسب باینری هدف: آیا قیمت ۱۰ روز معاملاتی بعد بالاتر از امروز است؟
    fwd_close = c.shift(-HORIZON_DAYS)
    y = pd.Series(np.where(fwd_close.notna(), (fwd_close > c).astype(float), np.nan), index=idx, name="y_up_10d")

    return X, y, ind_df


def _evaluate_signal_reliability(brier_score: float, brier_skill: float, n_audit: int) -> Dict:
    """
    گیت اعتبارسنجی خودکار سیگنال (Signal Reliability Gate) بر پایه Walk-Forward Brier Score،
    Brier Skill Score و تعداد دوره‌های غیرهم‌پوشان ارزیابی‌شده.
    """
    is_reliable = bool((brier_score < 0.25) and (brier_skill > 0.0) and (n_audit >= 30))

    if is_reliable and (brier_score < 0.235) and (brier_skill > 0.03):
        tier = "high"
        label = "اعتبار آماری مطلوب"
        badge_color = "#10b981"
    elif is_reliable:
        tier = "moderate"
        label = "اعتبار آماری متوسط — قابل اتکا با مدیریت ریسک"
        badge_color = "#f59e0b"
    else:
        tier = "low"
        label = "اعتبار آماری پایین — صرفاً جهت مدیریت ریسک و نه سیگنال قطعی"
        badge_color = "#ef4444"

    return {
        "is_reliable": is_reliable,
        "tier": tier,
        "label": label,
        "badge_color": badge_color,
        "brier_score": float(brier_score),
        "brier_skill": float(brier_skill),
        "n_audit": int(n_audit),
    }


def _compute_time_decay_weights(tr_idxs: np.ndarray, train_end: int, half_life: float = TIME_DECAY_HALF_LIFE) -> np.ndarray:
    """وزن‌دهی نمایی زمانی علّی: w_i = exp(-ln(2) * (train_end - i) / half_life)."""
    ages = np.maximum(0.0, float(train_end) - tr_idxs.astype(float))
    return np.exp(-math.log(2.0) * ages / float(half_life))


def _compute_dynamic_alpha(past_brier_a: List[float], past_brier_b: List[float]) -> float:
    """
    تعیین پویای وزن مدل A (لجستیک) در بازه [0.25, 0.75] صرفاً بر اساس میانگین Brier Score
    تحقق‌یافته گذشته هر دو مدل تا قبل از گام فعلی (صفر Data Leakage).
    """
    if len(past_brier_a) < 3 or len(past_brier_b) < 3:
        return 0.50
    mean_a = float(np.mean(past_brier_a))
    mean_b = float(np.mean(past_brier_b))
    # مدل با Brier کمتر، وزن بالاتری دریافت می‌کند (تابع لجستیک نرم روی تفاضل Brier)
    diff = mean_a - mean_b
    raw_alpha = 1.0 / (1.0 + math.exp(20.0 * diff))
    return float(max(0.25, min(0.75, raw_alpha)))


def run_walk_forward_triple_head(
    X: pd.DataFrame,
    y: pd.Series,
    close: pd.Series,
    min_train_rows: int = 400,
    eval_step: int = HORIZON_DAYS,
    reg_c: float = 0.08,
    half_life: float = TIME_DECAY_HALF_LIFE,
) -> Dict:
    """
    موتور پیش‌بینی ترکیبی سه‌خروجی v10 با وزن‌دهی زمانی (Expanding-Window Walk-Forward):
    - وزن‌دهی نمایی زمانی با نیمه‌عمر ۷۵۰ روز معاملاتی: w_i = exp(-ln(2) * (train_end - i) / 750)
    - خروجی اول (جهت - Hybrid Ensemble):
      * مدل A: LogisticRegression(C=0.08, solver='lbfgs') با StandardScaler و sample_weight
      * مدل B: HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=40, max_iter=80,
               learning_rate=0.05, l2_regularization=2.0, random_state=42) با sample_weight
      * ترکیب پویا با alpha در [0.25, 0.75] بر پایه میانگین Brier Score گذشته هر مدل
    - خروجی دوم (بزرگی نامتقارن - Quantile Regression):
      * سه مدل HistGradientBoostingRegressor(loss='quantile', quantile in {0.10, 0.50, 0.90})
        روی بازده لگاریتمی ۱۰ روزه با sample_weight و تضمین ترتیب q10 <= q50 <= q90
    - خروجی سوم (بک‌تست اقتصادی برون‌نمونه‌ای):
      * ورود خرید فقط زمانی که p_pred >= 0.56 با کسر هزینه مبادله 0.25% رفت‌وبرگشت
      * محاسبه sharpe_ratio، max_drawdown_pct، profit_factor، net_cum_return_pct، n_trades و ستون equity
    """
    active_cols = list(X.columns)
    valid_feat_mask = X.notna().all(axis=1)
    X_clean = X[valid_feat_mask].copy()
    y_clean = y.reindex(X_clean.index)
    c_clean = close.reindex(X_clean.index).astype(float)

    # بازده لگاریتمی ۱۰ روزه آینده (هدف رگرسیون چندکی — کاملاً هم‌تراز با y_clean)
    fwd_c_clean = c_clean.shift(-HORIZON_DAYS)
    y_log_ret_clean = pd.Series(
        np.where(
            fwd_c_clean.notna() & (c_clean > 0.0) & (fwd_c_clean > 0.0),
            np.log(fwd_c_clean / c_clean),
            np.nan,
        ),
        index=X_clean.index,
        name="y_log_ret_10d",
    )

    n = len(X_clean)
    if n < min_train_rows + HORIZON_DAYS + 30:
        return {
            "p_up_live": 0.5,
            "p_up_logistic": 0.5,
            "p_up_gbdt": 0.5,
            "ensemble_alpha": 0.5,
            "brier_score": 0.25,
            "brier_logistic": 0.25,
            "brier_gbdt": 0.25,
            "brier_skill": 0.0,
            "log_loss": math.log(2.0),
            "hit_rate": 0.5,
            "n_audit": 0,
            "audit_df": pd.DataFrame(),
            "calibration_df": pd.DataFrame(),
            "feature_weights": {f: 0.0 for f in active_cols},
            "base_rate": 0.5,
            "reliability": _evaluate_signal_reliability(0.25, 0.0, 0),
            "q10_ret_pct": -3.0,
            "q50_ret_pct": 0.0,
            "q90_ret_pct": 3.0,
            "quantiles": {"q10_ret_pct": -3.0, "q50_ret_pct": 0.0, "q90_ret_pct": 3.0},
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "profit_factor": 0.0,
            "net_cum_return_pct": 0.0,
            "n_trades": 0,
            "backtest": {
                "sharpe_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "profit_factor": 0.0,
                "net_cum_return_pct": 0.0,
                "n_trades": 0,
                "entry_prob": BACKTEST_ENTRY_PROB,
                "round_trip_cost_pct": BACKTEST_RT_COST * 100.0,
            },
        }

    X_vals = X_clean.values.astype(float)
    y_vals = y_clean.values.astype(float)
    y_ret_vals = y_log_ret_clean.values.astype(float)
    c_vals = c_clean.values.astype(float)
    dates = X_clean.index

    labeled_indices = np.where(~np.isnan(y_vals))[0]
    last_labeled_idx = int(labeled_indices[-1])

    first_eval_idx = max(min_train_rows + HORIZON_DAYS, last_labeled_idx - 160 * eval_step)
    eval_indices = list(range(first_eval_idx, last_labeled_idx + 1, eval_step))

    gbdt_cache: Dict[str, object] = {"clf": None, "last_train_end": -10**9}

    def _fit_predict_direction_heads(
        train_end_inclusive: int,
        x_query: np.ndarray,
        force_refit_gbdt: bool = False,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        # نمونه‌برداری با گام ۵ روزه برای کنترل خودهمبستگی برچسب‌های ۱۰ روزه
        tr_idxs = np.arange(0, train_end_inclusive + 1, 5)
        tr_idxs = tr_idxs[~np.isnan(y_vals[tr_idxs])]
        if len(tr_idxs) < 40:
            return 0.5, 0.5, None

        y_tr = y_vals[tr_idxs].astype(int)
        if len(np.unique(y_tr)) < 2:
            const_p = max(0.05, min(0.95, float(np.mean(y_tr))))
            return const_p, const_p, None

        X_tr = X_vals[tr_idxs]
        w_tr = _compute_time_decay_weights(tr_idxs, train_end_inclusive, half_life=half_life)

        # مدل A: LogisticRegression منظم‌شده با StandardScaler کاملاً درون‌پنجره‌ای و sample_weight
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        x_q_scaled = scaler.transform(x_query.reshape(1, -1))

        clf_a = LogisticRegression(
            C=reg_c,
            solver="lbfgs",
            max_iter=500,
        )
        clf_a.fit(X_tr_scaled, y_tr, sample_weight=w_tr)
        p_a = float(clf_a.predict_proba(x_q_scaled)[0, 1])
        p_a = max(0.05, min(0.95, p_a))
        coefs_a = clf_a.coef_[0].astype(float)

        # مدل B: HistGradientBoostingClassifier با بازآموزی دوره‌ای علّی (هر ۴۰ روز معاملاتی ≈ ۲ ماه)
        # استفاده از مدل قدیمی‌تر در گام‌های میانی کاملاً علّی (صفر نشت داده) و ۳ برابر سریع‌تر روی کلود است
        need_refit = (
            force_refit_gbdt
            or gbdt_cache["clf"] is None
            or (train_end_inclusive - int(gbdt_cache["last_train_end"])) >= (4 * eval_step)
        )
        if need_refit:
            clf_b = HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=40,
                max_iter=80,
                learning_rate=0.05,
                l2_regularization=2.0,
                random_state=42,
            )
            clf_b.fit(X_tr, y_tr, sample_weight=w_tr)
            gbdt_cache["clf"] = clf_b
            gbdt_cache["last_train_end"] = train_end_inclusive
        else:
            clf_b = gbdt_cache["clf"]

        p_b = float(clf_b.predict_proba(x_query.reshape(1, -1))[0, 1])
        p_b = max(0.05, min(0.95, p_b))

        return p_a, p_b, coefs_a

    def _fit_predict_quantiles(
        train_end_inclusive: int,
        x_query: np.ndarray,
    ) -> Tuple[float, float, float]:
        """خروجی دوم: رگرسیون چندکی (q10, q50, q90) روی بازده لگاریتمی ۱۰ روزه با sample_weight."""
        tr_idxs = np.arange(0, train_end_inclusive + 1, 5)
        tr_idxs = tr_idxs[~np.isnan(y_ret_vals[tr_idxs])]
        if len(tr_idxs) < 50:
            valid_hist = y_ret_vals[: train_end_inclusive + 1]
            valid_hist = valid_hist[~np.isnan(valid_hist)]
            if len(valid_hist) >= 20:
                q10_l, q50_l, q90_l = [float(v) for v in np.quantile(valid_hist, [0.10, 0.50, 0.90])]
            else:
                q10_l, q50_l, q90_l = -0.03, 0.0, 0.03
        else:
            X_tr = X_vals[tr_idxs]
            y_ret_tr = y_ret_vals[tr_idxs]
            w_tr = _compute_time_decay_weights(tr_idxs, train_end_inclusive, half_life=half_life)
            x_q_2d = x_query.reshape(1, -1)

            raw_preds: List[float] = []
            for q_val in (0.10, 0.50, 0.90):
                reg = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q_val,
                    max_depth=3,
                    min_samples_leaf=40,
                    max_iter=70,
                    learning_rate=0.05,
                    l2_regularization=2.0,
                    random_state=42,
                )
                reg.fit(X_tr, y_ret_tr, sample_weight=w_tr)
                pred_log = float(reg.predict(x_q_2d)[0])
                raw_preds.append(float(np.clip(pred_log, -0.50, 0.50)))

            # تضمین ترتیب صعودی اکید q10 <= q50 <= q90
            q10_l, q50_l, q90_l = sorted(raw_preds)

        q10_pct = (math.exp(q10_l) - 1.0) * 100.0
        q50_pct = (math.exp(q50_l) - 1.0) * 100.0
        q90_pct = (math.exp(q90_l) - 1.0) * 100.0
        return q10_pct, q50_pct, q90_pct

    # حلقه Walk-Forward: ارزیابی خروجی اول (Hybrid Ensemble) و خروجی سوم (بک‌تست اقتصادی)
    audit_rows: List[Dict] = []
    # نگهداری تاریخچه Brier مدل‌ها همراه با اندیس تحقق برای تضمین صفر Data Leakage
    realized_brier_history: List[Tuple[int, float, float]] = []

    cum_sq_err = 0.0
    equity = 1.0
    strat_period_rets: List[float] = []
    trade_net_rets: List[float] = []

    for idx_eval in eval_indices:
        # کلیدی‌ترین خط ضد Data Leakage: فقط داده‌هایی که برچسب ۱۰ روزه‌شان تا قبل از idx_eval قطعی شده
        train_end = idx_eval - HORIZON_DAYS
        if train_end < 60:
            continue

        # محاسبه alpha صرفاً از خطاهای Brier تحقق‌یافته تا قبل از idx_eval
        past_a = [ba for (rel_idx, ba, _bb) in realized_brier_history if rel_idx <= idx_eval]
        past_b = [bb for (rel_idx, _ba, bb) in realized_brier_history if rel_idx <= idx_eval]
        alpha_t = _compute_dynamic_alpha(past_a, past_b)

        p_a, p_b, _ = _fit_predict_direction_heads(train_end, X_vals[idx_eval])
        p_hat = max(0.05, min(0.95, alpha_t * p_a + (1.0 - alpha_t) * p_b))

        y_true = float(y_vals[idx_eval])
        sq_err = (p_hat - y_true) ** 2
        sq_err_a = (p_a - y_true) ** 2
        sq_err_b = (p_b - y_true) ** 2
        realized_brier_history.append((idx_eval + HORIZON_DAYS, sq_err_a, sq_err_b))

        cum_sq_err += sq_err
        count_so_far = len(audit_rows) + 1

        fwd_idx = min(n - 1, idx_eval + HORIZON_DAYS)
        fwd_ret_dec = (c_vals[fwd_idx] / c_vals[idx_eval]) - 1.0
        fwd_ret_pct = fwd_ret_dec * 100.0

        # خروجی سوم: بک‌تست اقتصادی برون‌نمونه‌ای (خرید فقط در p_pred >= 0.56 و کسر 0.25% هزینه)
        trade_taken = int(p_hat >= BACKTEST_ENTRY_PROB)
        if trade_taken:
            net_ret = fwd_ret_dec - BACKTEST_RT_COST
            trade_net_rets.append(net_ret)
        else:
            net_ret = 0.0

        strat_period_rets.append(net_ret)
        equity = equity * max(0.01, 1.0 + net_ret)

        audit_rows.append(
            {
                "date": dates[idx_eval],
                "jalali": date_to_jalali_str(dates[idx_eval].date()),
                "close": float(c_vals[idx_eval]),
                "fwd_ret_pct": float(fwd_ret_pct),
                "p_pred": p_hat,
                "p_pred_logistic": p_a,
                "p_pred_gbdt": p_b,
                "alpha": alpha_t,
                "y_true": int(y_true),
                "brier_i": sq_err,
                "brier_logistic_i": sq_err_a,
                "brier_gbdt_i": sq_err_b,
                "cum_brier": cum_sq_err / count_so_far,
                "hit": int((p_hat >= 0.5) == (y_true >= 0.5)),
                "trade_taken": trade_taken,
                "strat_ret_pct": float(net_ret * 100.0),
                "equity": float(equity),
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    if not audit_df.empty:
        brier_score = float(audit_df["brier_i"].mean())
        brier_logistic = float(audit_df["brier_logistic_i"].mean())
        brier_gbdt = float(audit_df["brier_gbdt_i"].mean())
        p_arr = np.clip(audit_df["p_pred"].values, 1e-6, 1.0 - 1e-6)
        y_arr = audit_df["y_true"].values.astype(float)
        log_loss = float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))
        hit_rate = float(audit_df["hit"].mean())
        base_rate = float(y_arr.mean())
        clim_brier = base_rate * (1.0 - base_rate)
        brier_skill = 1.0 - (brier_score / max(clim_brier, 1e-6))

        # جدول کالیبراسیون (Reliability Diagram) در ۵ سطل احتمالی
        bins = [0.0, 0.35, 0.45, 0.55, 0.65, 1.0]
        bin_labels = ["<۳۵٪", "۳۵-۴۵٪", "۴۵-۵۵٪", "۵۵-۶۵٪", ">۶۵٪"]
        audit_df["prob_bin"] = pd.cut(audit_df["p_pred"], bins=bins, labels=bin_labels, include_lowest=True)
        cal_rows = []
        for lbl in bin_labels:
            sub = audit_df[audit_df["prob_bin"] == lbl]
            if len(sub) > 0:
                cal_rows.append(
                    {
                        "bin": lbl,
                        "count": int(len(sub)),
                        "mean_pred": float(sub["p_pred"].mean()) * 100.0,
                        "actual_up": float(sub["y_true"].mean()) * 100.0,
                    }
                )
        calibration_df = pd.DataFrame(cal_rows)

        # شاخص‌های اقتصادی بک‌تست برون‌نمونه‌ای
        n_trades = int(len(trade_net_rets))
        net_cum_return_pct = float((equity - 1.0) * 100.0)

        eq_curve = np.concatenate(([1.0], audit_df["equity"].values.astype(float)))
        running_peak = np.maximum.accumulate(eq_curve)
        dd_pct = (eq_curve / np.maximum(running_peak, 1e-12) - 1.0) * 100.0
        max_drawdown_pct = float(np.min(dd_pct))

        s_rets = np.array(strat_period_rets, dtype=float)
        if n_trades >= 2 and len(s_rets) >= 2:
            ret_std = float(np.std(s_rets, ddof=1))
            periods_per_year = 252.0 / float(max(1, eval_step))
            sharpe_ratio = float((float(np.mean(s_rets)) / ret_std) * math.sqrt(periods_per_year)) if ret_std > 1e-12 else 0.0
        else:
            sharpe_ratio = 0.0

        t_arr = np.array(trade_net_rets, dtype=float)
        gross_profit = float(np.sum(t_arr[t_arr > 0.0])) if n_trades > 0 else 0.0
        gross_loss = float(abs(np.sum(t_arr[t_arr < 0.0]))) if n_trades > 0 else 0.0
        if n_trades == 0:
            profit_factor = 0.0
        elif gross_loss < 1e-12:
            profit_factor = 9.99 if gross_profit > 0.0 else 0.0
        else:
            profit_factor = float(min(9.99, gross_profit / gross_loss))
    else:
        brier_score = 0.25
        brier_logistic = 0.25
        brier_gbdt = 0.25
        log_loss = math.log(2.0)
        hit_rate = 0.5
        base_rate = 0.5
        brier_skill = 0.0
        calibration_df = pd.DataFrame()
        n_trades = 0
        net_cum_return_pct = 0.0
        max_drawdown_pct = 0.0
        sharpe_ratio = 0.0
        profit_factor = 0.0

    # برازش مدل‌های نهایی روی تمام تاریخچه برچسب‌دار تا last_labeled_idx (صفر Data Leakage)
    live_past_a = [ba for (rel_idx, ba, _bb) in realized_brier_history if rel_idx <= n - 1]
    live_past_b = [bb for (rel_idx, _ba, bb) in realized_brier_history if rel_idx <= n - 1]
    alpha_live = _compute_dynamic_alpha(live_past_a, live_past_b)

    p_a_live, p_b_live, final_coefs = _fit_predict_direction_heads(last_labeled_idx, X_vals[-1], force_refit_gbdt=True)
    p_up_live = max(0.05, min(0.95, alpha_live * p_a_live + (1.0 - alpha_live) * p_b_live))

    # خروجی دوم نهایی: چندک‌های نامتقارن q10 / q50 / q90
    q10_ret_pct, q50_ret_pct, q90_ret_pct = _fit_predict_quantiles(last_labeled_idx, X_vals[-1])

    if final_coefs is None:
        feature_weights = {f: 0.0 for f in active_cols}
    else:
        feature_weights = {f: float(w) for f, w in zip(active_cols, final_coefs)}

    n_audit = int(len(audit_df))
    reliability = _evaluate_signal_reliability(brier_score, brier_skill, n_audit)

    return {
        "p_up_live": p_up_live,
        "p_up_logistic": p_a_live,
        "p_up_gbdt": p_b_live,
        "ensemble_alpha": alpha_live,
        "brier_score": brier_score,
        "brier_logistic": brier_logistic,
        "brier_gbdt": brier_gbdt,
        "brier_skill": brier_skill,
        "log_loss": log_loss,
        "hit_rate": hit_rate,
        "n_audit": n_audit,
        "audit_df": audit_df,
        "calibration_df": calibration_df,
        "feature_weights": feature_weights,
        "base_rate": base_rate,
        "reliability": reliability,
        # خروجی دوم: چندک‌های نامتقارن
        "q10_ret_pct": round(float(q10_ret_pct), 4),
        "q50_ret_pct": round(float(q50_ret_pct), 4),
        "q90_ret_pct": round(float(q90_ret_pct), 4),
        "quantiles": {
            "q10_ret_pct": round(float(q10_ret_pct), 4),
            "q50_ret_pct": round(float(q50_ret_pct), 4),
            "q90_ret_pct": round(float(q90_ret_pct), 4),
        },
        # خروجی سوم: شاخص‌های بک‌تست اقتصادی برون‌نمونه‌ای
        "sharpe_ratio": round(float(sharpe_ratio), 3),
        "max_drawdown_pct": round(float(max_drawdown_pct), 3),
        "profit_factor": round(float(profit_factor), 3),
        "net_cum_return_pct": round(float(net_cum_return_pct), 3),
        "n_trades": n_trades,
        "backtest": {
            "sharpe_ratio": round(float(sharpe_ratio), 3),
            "max_drawdown_pct": round(float(max_drawdown_pct), 3),
            "profit_factor": round(float(profit_factor), 3),
            "net_cum_return_pct": round(float(net_cum_return_pct), 3),
            "net_return_pct": round(float(net_cum_return_pct), 3),
            "n_trades": n_trades,
            "entry_prob": BACKTEST_ENTRY_PROB,
            "round_trip_cost_pct": BACKTEST_RT_COST * 100.0,
        },
    }


def run_walk_forward_logistic(
    X: pd.DataFrame,
    y: pd.Series,
    close: pd.Series,
    min_train_rows: int = 400,
    eval_step: int = HORIZON_DAYS,
    reg_c: float = 0.08,
) -> Dict:
    """Wrapper کاملاً سازگار با نسخه قبلی؛ ارجاع به موتور سه‌خروجی v10."""
    return run_walk_forward_triple_head(
        X=X,
        y=y,
        close=close,
        min_train_rows=min_train_rows,
        eval_step=eval_step,
        reg_c=reg_c,
    )


# ==============================================================================
# 6. رژیم کلان، گارد تقویمی، چندک‌های دم ضخیم، سناریوها، مخروط اطمینان و جمع‌بندی اجرایی
# ==============================================================================
def compute_empirical_tail_multipliers(ind_df: pd.DataFrame) -> Dict[str, float]:
    """
    محاسبه ضرایب نامتقارن دم ضخیم تجربی (Empirical Fat-Tail Multipliers) روی بازده‌های ۱۰ روزه
    استانداردشده تاریخی همان فلز (صرفاً روی پنجره‌های تکمیل‌شده تاریخی).
    """
    default_mults = {
        "k68_lo": 1.00,
        "k68_hi": 1.00,
        "k95_lo": 1.96,
        "k95_hi": 1.96,
    }

    if ind_df.empty or "Close" not in ind_df.columns or "vol20" not in ind_df.columns:
        return default_mults

    close = ind_df["Close"].astype(float)
    vol20 = ind_df["vol20"].astype(float)
    fwd_close = close.shift(-HORIZON_DAYS)
    denom = vol20 * math.sqrt(HORIZON_DAYS)

    valid_mask = (
        close.notna()
        & fwd_close.notna()
        & vol20.notna()
        & (close > 0.0)
        & (fwd_close > 0.0)
        & (denom > 1e-8)
    )
    if int(valid_mask.sum()) < 30:
        return default_mults

    z_10d = np.log(fwd_close[valid_mask] / close[valid_mask]) / denom[valid_mask]
    z_vals = z_10d.replace([np.inf, -np.inf], np.nan).dropna().values.astype(float)
    z_vals = z_vals[(z_vals >= -8.0) & (z_vals <= 8.0)]

    if len(z_vals) < 30:
        return default_mults

    q025, q16, q84, q975 = np.quantile(z_vals, [0.025, 0.16, 0.84, 0.975])

    k68_lo = min(2.2, max(1.00, abs(float(q16))))
    k68_hi = min(2.2, max(1.00, abs(float(q84))))
    k95_lo = min(3.6, max(1.96, k68_lo, abs(float(q025))))
    k95_hi = min(3.6, max(1.96, k68_hi, abs(float(q975))))

    return {
        "k68_lo": round(float(k68_lo), 4),
        "k68_hi": round(float(k68_hi), 4),
        "k95_lo": round(float(k95_lo), 4),
        "k95_hi": round(float(k95_hi), 4),
    }


def _fetch_upcoming_macro_events(ref_date: Optional[date] = None) -> Dict:
    """
    دریافت ایمن اطلاعات رویدادهای کلان پیشِ‌رو از storage_journal.get_upcoming_macro_events
    برای اعمال گارد تقویمی روی پهنای مخروط نوسان.
    """
    default_payload: Dict = {
        "events": [],
        "event_risk_level": "low",
        "cone_multiplier": 1.0,
    }
    if get_upcoming_macro_events is None:
        return dict(default_payload)

    try:
        sig = inspect.signature(get_upcoming_macro_events)
        params = list(sig.parameters.values())
        required_params = [p for p in params if p.default is inspect.Parameter.empty]
        if not required_params:
            res = get_upcoming_macro_events()
        else:
            dt_arg = ref_date if ref_date is not None else date.today()
            res = get_upcoming_macro_events(dt_arg)
    except Exception:
        try:
            res = get_upcoming_macro_events()
        except Exception:
            return dict(default_payload)

    if isinstance(res, dict):
        merged = dict(default_payload)
        merged.update(res)
        return merged
    return dict(default_payload)


def classify_macro_regime(master_data: Dict, quotes: Dict) -> Dict:
    """تشخیص برچسب رژیم کلان فعلی بر پایه DXY، نرخ واقعی TIPS 10Y، GSR و نسبت مس به طلا."""
    closes = master_data["closes"]

    dxy_now = float(quotes.get("dxy", {}).get("price", 104.0))
    tips_now = float(quotes.get("tips", {}).get("price", 2.0))

    dxy_20d_pct = 0.0
    if "dxy" in closes.columns and closes["dxy"].dropna().shape[0] > 21:
        s_dxy = closes["dxy"].dropna()
        dxy_20d_pct = (float(s_dxy.iloc[-1]) / float(s_dxy.iloc[-21]) - 1.0) * 100.0

    tips_20d_bps = 0.0
    if "tips" in closes.columns and closes["tips"].dropna().shape[0] > 21:
        s_tips = closes["tips"].dropna()
        tips_20d_bps = (float(s_tips.iloc[-1]) - float(s_tips.iloc[-21])) * 100.0

    cu_au_20d_pct = 0.0
    if "cu" in closes.columns and "xau" in closes.columns:
        ratio_cu_au = (closes["cu"] / closes["xau"]).dropna()
        if len(ratio_cu_au) > 21:
            cu_au_20d_pct = (float(ratio_cu_au.iloc[-1]) / float(ratio_cu_au.iloc[-21]) - 1.0) * 100.0

    gsr_now = 80.0
    gsr_z = 0.0
    if "xau" in closes.columns and "xag" in closes.columns:
        gsr_s = (closes["xau"] / closes["xag"]).dropna()
        if len(gsr_s) >= 60:
            gsr_now = float(gsr_s.iloc[-1])
            m60 = float(gsr_s.iloc[-60:].mean())
            sd60 = float(gsr_s.iloc[-60:].std())
            gsr_z = (gsr_now - m60) / max(sd60, 1e-6)

    if (dxy_20d_pct > 1.0 and tips_20d_bps > 10.0) or (tips_now >= 2.25 and dxy_20d_pct > 0.5):
        code = "tightening"
        label = "انقباض پولی | دلار و نرخ واقعی صعودی"
        color = "#ef4444"
        summary = "افزایش هزینه فرصت نگهداری فلزات بدون بهره؛ فشار کوتاه‌مدت بر طلا و نقره و نیاز به مدیریت ریسک دقیق."
    elif (dxy_20d_pct < -1.0 and tips_20d_bps < -10.0) or (tips_20d_bps <= -20.0):
        code = "reflation"
        label = "تسهیل مالی / افت نرخ واقعی | باد موافق فلزات"
        color = "#10b981"
        summary = "کاهش بازده واقعی اوراق خزانه و تضعیف دلار محیط کلان حمایتی برای فلزات گران‌بها و کالایی ایجاد کرده است."
    elif cu_au_20d_pct > 3.0 and dxy_20d_pct <= 1.0:
        code = "industrial_expansion"
        label = "رونق چرخه صنعتی | پیشرویی مس"
        color = "#3b82f6"
        summary = "رشد نسبت مس به طلا نشانه بهبود انتظارات تولیدی و اشتهای ریسک در بازار کامودیتی‌های صنعتی است."
    elif cu_au_20d_pct < -3.5 and tips_20d_bps <= 5.0:
        code = "risk_off"
        label = "ریسک‌گریزی | تقاضای پناهگاه امن"
        color = "#f59e0b"
        summary = "افت نسبت مس به طلا همراه با ثبات نرخ بهره واقعی، چرخش سرمایه به سمت دارایی‌های تدافعی (طلا) را نشان می‌دهد."
    else:
        code = "neutral"
        label = "رژیم کلان متعادل / انتقالی"
        color = "#94a3b8"
        summary = "متغیرهای دلار و نرخ بهره واقعی در تعادل نسبی قرار دارند؛ وزن اصلی حرکت ۲ هفته آینده با مومنتوم و ساختار تکنیکال است."

    return {
        "code": code,
        "label": label,
        "color": color,
        "summary": summary,
        "metrics": {
            "dxy_now": dxy_now,
            "dxy_20d_pct": dxy_20d_pct,
            "tips_now": tips_now,
            "tips_20d_bps": tips_20d_bps,
            "cu_au_20d_pct": cu_au_20d_pct,
            "gsr_now": gsr_now,
            "gsr_z": gsr_z,
        },
    }


def compute_scenarios_cone_and_levels(
    ref_price: float,
    ind_df: pd.DataFrame,
    p_up: float,
    tail_multipliers: Optional[Dict[str, float]] = None,
    quantiles: Optional[Dict[str, float]] = None,
    macro_events: Optional[Dict] = None,
) -> Dict:
    """
    محاسبه منسجم v10:
    - امید ریاضی واقعی از ترکیب چندک‌های پیش‌بینی‌شده: 0.25*q10 + 0.50*q50 + 0.25*q90
    - نسبت سود به ریسک: reward_risk_ratio = max(0, q90) / max(0.5, abs(min(0, q10)))
    - ۳ سناریوی Bull / Base / Bear (مجموع دقیقاً ۱۰۰٪)
    - مخروط اطمینان دم ضخیم تجربی ۶۸٪ و ۹۵٪ + گارد تقویمی رویدادهای کلان (cone_multiplier)
    - سطوح حمایت، مقاومت و ابطال تحلیل
    """
    atr14 = float(ind_df["atr14"].dropna().iloc[-1]) if ind_df["atr14"].notna().any() else ref_price * 0.012
    vol20 = float(ind_df["vol20"].dropna().iloc[-1]) if ind_df["vol20"].notna().any() else 0.01

    sigma_atr = atr14 / (1.253314 * max(ref_price, 1e-6))
    sigma_d = max(0.003, min(0.06, 0.5 * vol20 + 0.5 * sigma_atr))
    sigma_10d = sigma_d * math.sqrt(HORIZON_DAYS)

    # استخراج یا جایگزینی امن چندک‌ها و تضمین q10 <= q50 <= q90
    z_p = norm_ppf(p_up)
    if quantiles is not None and all(k in quantiles for k in ("q10_ret_pct", "q50_ret_pct", "q90_ret_pct")):
        q10, q50, q90 = sorted(
            [
                float(quantiles["q10_ret_pct"]),
                float(quantiles["q50_ret_pct"]),
                float(quantiles["q90_ret_pct"]),
            ]
        )
    else:
        # fallback صرفاً در صورت فراخوانی مستقیم تابع بدون خروجی چندکی
        mu_fb = z_p * sigma_10d
        q10 = (math.exp(mu_fb - 1.2816 * sigma_10d) - 1.0) * 100.0
        q50 = (math.exp(mu_fb) - 1.0) * 100.0
        q90 = (math.exp(mu_fb + 1.2816 * sigma_10d) - 1.0) * 100.0

    # امید ریاضی واقعی از ترکیب چندک‌های پیش‌بینی‌شده (Tukey Trimean)
    expected_ret_10d_pct = 0.25 * q10 + 0.50 * q50 + 0.25 * q90
    mu_10d = math.log(max(0.20, 1.0 + expected_ret_10d_pct / 100.0))

    # نسبت سود به ریسک نامتقارن
    reward_risk_ratio = max(0.0, q90) / max(0.5, abs(min(0.0, q10)))

    # تفکیک احتمال ۳ سناریو بر پایه احتمال کالیبره‌شده خروجی اول (مجموع دقیقاً ۱۰۰٪)
    band = 0.35
    p_bull_raw = norm_cdf(z_p - band)
    p_bear_raw = norm_cdf(-band - z_p)

    bull_pct = int(round(p_bull_raw * 100.0))
    bear_pct = int(round(p_bear_raw * 100.0))
    base_pct = 100 - bull_pct - bear_pct
    if base_pct < 0:
        if bull_pct >= bear_pct:
            bull_pct += base_pct
        else:
            bear_pct += base_pct
        base_pct = 0

    # اهداف قیمتی هر سناریو هم‌ساز با چندک‌های پیش‌بینی‌شده
    base_low = ref_price * math.exp(-band * sigma_10d)
    base_high = ref_price * math.exp(+band * sigma_10d)
    q90_target = ref_price * max(0.20, 1.0 + q90 / 100.0)
    q10_target = ref_price * max(0.20, 1.0 + q10 / 100.0)
    bull_target = max(base_high, q90_target)
    bear_target = min(base_low, q10_target)

    # گارد تقویمی رویدادهای کلان پیشِ‌رو
    ev_info = dict(macro_events) if macro_events is not None else _fetch_upcoming_macro_events()
    ev_risk_level = str(ev_info.get("event_risk_level", "low")).strip().lower()
    raw_cone_mult = float(ev_info.get("cone_multiplier", 1.0) or 1.0)
    high_risk_levels = {"high", "very_high", "critical", "extreme", "elevated", "بالا", "خیلی بالا"}
    if ev_risk_level in high_risk_levels:
        cone_mult = raw_cone_mult if raw_cone_mult > 1.0 else 1.20
    else:
        cone_mult = 1.0
    ev_info["cone_multiplier_applied"] = round(float(cone_mult), 4)

    # ضرایب نامتقارن دم ضخیم تجربی
    mults = tail_multipliers if tail_multipliers is not None else compute_empirical_tail_multipliers(ind_df)
    k68_lo = float(mults.get("k68_lo", 1.00))
    k68_hi = float(mults.get("k68_hi", 1.00))
    k95_lo = float(mults.get("k95_lo", 1.96))
    k95_hi = float(mults.get("k95_hi", 1.96))

    # مخروط اطمینان دم ضخیم برای گام‌های h = 0..10 (با اعمال cone_multiplier در ریسک تقویمی بالا)
    last_ts = ind_df.index[-1]
    future_dates = pd.bdate_range(start=last_ts + timedelta(days=1), periods=HORIZON_DAYS)
    cone_dates = [last_ts.date()] + [d.date() for d in future_dates]

    mid_line, c68_lo, c68_hi, c95_lo, c95_hi = [], [], [], [], []
    for h in range(0, HORIZON_DAYS + 1):
        drift_h = mu_10d * (h / float(HORIZON_DAYS))
        sd_h = sigma_d * math.sqrt(h) * cone_mult
        mid_line.append(ref_price * math.exp(drift_h))
        c68_lo.append(ref_price * math.exp(drift_h - k68_lo * sd_h))
        c68_hi.append(ref_price * math.exp(drift_h + k68_hi * sd_h))
        c95_lo.append(ref_price * math.exp(drift_h - k95_lo * sd_h))
        c95_hi.append(ref_price * math.exp(drift_h + k95_hi * sd_h))

    # سطوح کلیدی حمایت و مقاومت
    hi20 = float(ind_df["High"].iloc[-20:].max())
    lo20 = float(ind_df["Low"].iloc[-20:].min())
    hi50 = float(ind_df["High"].iloc[-50:].max()) if len(ind_df) >= 50 else hi20
    lo50 = float(ind_df["Low"].iloc[-50:].min()) if len(ind_df) >= 50 else lo20
    ema20 = float(ind_df["ema20"].iloc[-1])
    ema50 = float(ind_df["ema50"].iloc[-1])

    sup_cands = sorted(
        [lvl for lvl in (lo20, ema20, ema50, ref_price - 1.15 * atr14) if lvl < ref_price * 0.997],
        reverse=True,
    )
    support_1 = sup_cands[0] if sup_cands else (ref_price - 1.2 * atr14)
    support_2 = min(lo50, support_1 - 1.2 * atr14)

    res_cands = sorted(
        [lvl for lvl in (hi20, ema20, ema50, ref_price + 1.15 * atr14) if lvl > ref_price * 1.003]
    )
    resistance_1 = res_cands[0] if res_cands else (ref_price + 1.2 * atr14)
    resistance_2 = max(hi50, resistance_1 + 1.2 * atr14)

    # سطح ابطال تحلیل بر پایه جهت غالب مدل
    if p_up >= 0.52:
        bias = "صعودی (Bullish)"
        bias_code = "bull"
        raw_inv = max(lo20, ref_price - 1.5 * atr14)
        invalidation = min(ref_price - 0.85 * atr14, max(ref_price - 2.2 * atr14, raw_inv))
        inv_desc = "بسته شدن روزانه زیر این سطح، سناریوی صعودی ۲ هفته‌ای را ابطال می‌کند."
    elif p_up <= 0.48:
        bias = "نزولی (Bearish)"
        bias_code = "bear"
        raw_inv = min(hi20, ref_price + 1.5 * atr14)
        invalidation = max(ref_price + 0.85 * atr14, min(ref_price + 2.2 * atr14, raw_inv))
        inv_desc = "بسته شدن روزانه بالای این سطح، سناریوی نزولی ۲ هفته‌ای را ابطال می‌کند."
    else:
        bias = "خنثی / نوسانی (Neutral)"
        bias_code = "base"
        invalidation = ref_price - 1.5 * atr14 if p_up >= 0.5 else ref_price + 1.5 * atr14
        inv_desc = "بازار در محدوده تعادلی است؛ شکست قطعی باند حمایت/مقاومت اول، رژیم را تغییر می‌دهد."

    return {
        "bias": bias,
        "bias_code": bias_code,
        "sigma_daily_pct": sigma_d * 100.0,
        "sigma_10d_pct": sigma_10d * 100.0,
        "expected_ret_10d_pct": round(float(expected_ret_10d_pct), 4),
        "reward_risk_ratio": round(float(reward_risk_ratio), 3),
        "q10_price": float(ref_price * max(0.20, 1.0 + q10 / 100.0)),
        "q50_price": float(ref_price * max(0.20, 1.0 + q50 / 100.0)),
        "q90_price": float(ref_price * max(0.20, 1.0 + q90 / 100.0)),
        "quantiles": {
            "q10_ret_pct": round(float(q10), 4),
            "q50_ret_pct": round(float(q50), 4),
            "q90_ret_pct": round(float(q90), 4),
            "q10_price": float(ref_price * max(0.20, 1.0 + q10 / 100.0)),
            "q50_price": float(ref_price * max(0.20, 1.0 + q50 / 100.0)),
            "q90_price": float(ref_price * max(0.20, 1.0 + q90 / 100.0)),
        },
        "macro_events": ev_info,
        "scenarios": {
            "bull": {"prob": bull_pct, "target": bull_target, "threshold": base_high},
            "base": {"prob": base_pct, "low": base_low, "high": base_high},
            "bear": {"prob": bear_pct, "target": bear_target, "threshold": base_low},
        },
        "cone": {
            "dates": cone_dates,
            "mid": mid_line,
            "ci68_low": c68_lo,
            "ci68_high": c68_hi,
            "ci95_low": c95_lo,
            "ci95_high": c95_hi,
            "end_68": (c68_lo[-1], c68_hi[-1]),
            "end_80": (
                float(ref_price * max(0.20, 1.0 + q10 / 100.0)),
                float(ref_price * max(0.20, 1.0 + q90 / 100.0)),
            ),
            "end_95": (c95_lo[-1], c95_hi[-1]),
            "is_fat_tail": True,
            "cone_multiplier": round(float(cone_mult), 4),
            "tail_multipliers": {
                "k68_lo": round(k68_lo, 4),
                "k68_hi": round(k68_hi, 4),
                "k95_lo": round(k95_lo, 4),
                "k95_hi": round(k95_hi, 4),
            },
        },
        "levels": {
            "support_1": support_1,
            "support_2": support_2,
            "resistance_1": resistance_1,
            "resistance_2": resistance_2,
            "invalidation": invalidation,
            "inv_desc": inv_desc,
            "ema20": ema20,
            "ema50": ema50,
            "atr14": atr14,
        },
    }


def _format_level_price(price: float, metal: str) -> str:
    """قالب‌بندی خوانا و دقیق سطح قیمتی متناسب با مقیاس هر فلز."""
    meta = METALS_META.get(metal, {})
    dec = meta.get("decimals", meta.get("dec"))
    if isinstance(dec, int) and 0 <= dec <= 4:
        return f"{price:,.{dec}f}"
    if abs(price) < 20.0:
        return f"{price:,.3f}"
    return f"{price:,.2f}"


def build_executive_verdict(
    metal: str,
    wf_model: Dict,
    projection: Dict,
    macro_regime: Dict,
    seasonality: Dict,
    analogs: Dict,
    technical_regime: Optional[Dict] = None,
) -> Dict:
    """
    تولید «جمع‌بندی اجرایی ۳ خطی» (Executive Verdict) شفاف و تخصصی به زبان فارسی.
    """
    meta = METALS_META.get(metal, {})
    metal_name = meta.get("short", metal.upper())

    p_up = float(wf_model.get("p_up_live", 0.5))
    p_up_pct = p_up * 100.0
    p_down_pct = (1.0 - p_up) * 100.0
    brier_score = float(wf_model.get("brier_score", 0.25))
    brier_skill = float(wf_model.get("brier_skill", 0.0))
    n_audit = int(wf_model.get("n_audit", 0))

    reliability = wf_model.get("reliability") or _evaluate_signal_reliability(brier_score, brier_skill, n_audit)
    tier = str(reliability.get("tier", "low"))
    rel_label = str(reliability.get("label", ""))

    bias_code = str(projection.get("bias_code", "base"))
    bias_label = str(projection.get("bias", "خنثی / نوسانی (Neutral)"))
    exp_ret = float(projection.get("expected_ret_10d_pct", 0.0))
    rr_ratio = float(projection.get("reward_risk_ratio", 0.0))

    # --- خط ۱: جهت غالب موتور ترکیبی + امید ریاضی چندکی + نسبت سود به ریسک + اعتبار آماری ---
    if bias_code == "bull":
        dir_phrase = (
            f"جهت غالب مدل ترکیبی v10 برای {metal_name} در افق ۱۰ روز معاملاتی «صعودی» با احتمال {p_up_pct:.1f}٪، "
            f"امید ریاضی {exp_ret:+.2f}٪ و نسبت سود به ریسک {rr_ratio:.2f} است"
        )
    elif bias_code == "bear":
        dir_phrase = (
            f"جهت غالب مدل ترکیبی v10 برای {metal_name} در افق ۱۰ روز معاملاتی «نزولی» با احتمال افت {p_down_pct:.1f}٪ "
            f"(صعود {p_up_pct:.1f}٪)، امید ریاضی {exp_ret:+.2f}٪ و نسبت سود به ریسک {rr_ratio:.2f} است"
        )
    else:
        dir_phrase = (
            f"جهت غالب مدل ترکیبی v10 برای {metal_name} در افق ۱۰ روز معاملاتی «خنثی/نوسانی» با احتمال صعود {p_up_pct:.1f}٪ "
            f"و امید ریاضی {exp_ret:+.2f}٪ است"
        )

    if tier == "low":
        line_1 = (
            f"{dir_phrase}؛ اما هشدار: به دلیل ضعف کالیبراسیون برون‌نمونه‌ای "
            f"(Brier={brier_score:.3f}، Skill={brier_skill * 100:+.1f}٪ در {n_audit} دوره)، "
            f"این خروجی «{rel_label}» دارد و نباید مبنای ورود قطعی قرار گیرد."
        )
    else:
        line_1 = (
            f"{dir_phrase} و آزمون برون‌نمونه‌ای Walk-Forward "
            f"(Brier={brier_score:.3f}، Skill={brier_skill * 100:+.1f}٪ در {n_audit} دوره) "
            f"نشانگر «{rel_label}» است."
        )

    # --- خط ۲: رژیم دوگانه (تکنیکال + کلان) + همگرایی فصلی و الگوهای ۱۴۰۰ ---
    macro_code = str(macro_regime.get("code", "neutral"))
    macro_label = str(macro_regime.get("label", "رژیم کلان متعادل / انتقالی"))
    tech_label = str((technical_regime or {}).get("label", "ساختار متعادل"))

    macro_effect_map: Dict[str, Dict[str, int]] = {
        "reflation": {"xau": 1, "xag": 1, "cu": 1},
        "tightening": {"xau": -1, "xag": -1, "cu": -1},
        "industrial_expansion": {"xau": 0, "xag": 1, "cu": 1},
        "risk_off": {"xau": 1, "xag": 0, "cu": -1},
        "neutral": {"xau": 0, "xag": 0, "cu": 0},
    }
    macro_dir = macro_effect_map.get(macro_code, {}).get(metal, 0)
    model_dir = 1 if bias_code == "bull" else (-1 if bias_code == "bear" else 0)

    if model_dir == 0 or macro_dir == 0:
        macro_relation = f"در تعادل با رژیم کلان «{macro_label}» و ساختار تکنیکال «{tech_label}» قرار دارد"
    elif model_dir == macro_dir:
        macro_relation = f"با رژیم کلان «{macro_label}» هم‌راستا است (ساختار بازار: {tech_label})"
    else:
        macro_relation = f"در تضاد با رژیم کلان «{macro_label}» قرار گرفته (ساختار بازار: {tech_label}) که ریسک نوسان خلاف جهت را افزایش می‌دهد"

    seas_wr = float(seasonality.get("win_rate_pct", 50.0))
    seas_n = int(seasonality.get("n_years", 0))
    analog_p = float(analogs.get("kernel_prob_up", 0.5)) * 100.0
    analog_n = int(analogs.get("n_candidates", 0))

    seas_dir = 1 if seas_wr >= 55.0 else (-1 if seas_wr <= 45.0 else 0)
    analog_dir = 1 if analog_p >= 55.0 else (-1 if analog_p <= 45.0 else 0)

    if model_dir != 0 and seas_dir == model_dir and analog_dir == model_dir:
        conv_text = "هر دو لایه فصلی ۱۵ ساله و الگوهای هم‌رژیم ۱۴۰۰ با مدل همگرا هستند"
    elif model_dir != 0 and (seas_dir == -model_dir and analog_dir == -model_dir):
        conv_text = "لایه فصلی ۱۵ ساله و الگوهای هم‌رژیم ۱۴۰۰ هر دو نسبت به مدل واگرا هستند"
    elif seas_dir == analog_dir and seas_dir != 0:
        conv_text = "لایه فصلی ۱۵ ساله و الگوهای هم‌رژیم ۱۴۰۰ با یکدیگر هم‌جهت اما نسبت به مدل محتاط‌ترند"
    else:
        conv_text = "میان حافظه فصلی ۱۵ ساله و الگوهای هم‌رژیم ۱۴۰۰ همگرایی کامل دیده نمی‌شود"

    line_2 = (
        f"سیگنال مدل {macro_relation}؛ از منظر حافظه بازار نیز {conv_text} "
        f"(نرخ برد فصلی {seas_wr:.0f}٪ در {seas_n} سال، کرنل الگوهای ۱۴۰۰ معادل {analog_p:.0f}٪ روی {analog_n} پنجره)."
    )

    # --- خط ۳: مدیریت ریسک، سطح ابطال، هشدار تقویمی و ابزار کم‌اصطکاک بورسی ---
    levels = projection.get("levels", {})
    inv_level = float(levels.get("invalidation", 0.0))
    inv_str = _format_level_price(inv_level, metal)

    if bias_code == "bull":
        inv_action = f"بسته شدن روزانه زیر سطح ابطال {inv_str} سناریوی صعودی را باطل کرده و خروج/تعدیل ریسک را الزامی می‌کند"
    elif bias_code == "bear":
        inv_action = f"بسته شدن روزانه بالای سطح ابطال {inv_str} سناریوی نزولی را باطل کرده و مستلزم بازنگری فوری موقعیت است"
    else:
        inv_action = f"به‌دلیل وضعیت خنثی، سطح {inv_str} را به‌عنوان مرجع کنترل ریسک در نظر بگیرید و از حجم‌گذاری تهاجمی پرهیز کنید"

    ev_info = projection.get("macro_events") or {}
    cone_mult = float(ev_info.get("cone_multiplier_applied", 1.0))
    ev_note = (
        f" با توجه به ریسک تقویمی بالای رویدادهای کلان (ضریب مخروط {cone_mult:.2f}x)،"
        if cone_mult > 1.0
        else ""
    )
    sizing_note = "با حجم محافظه‌کارانه (به دلیل اعتبار پایین مدل) عمل کنید و " if tier == "low" else ""

    line_3 = (
        f"مدیریت ریسک عملیاتی:{ev_note} {sizing_note}{inv_action}؛ "
        f"همچنین برای افق کوتاه‌مدت ۲ هفته‌ای، به‌جای معامله فیزیکی پرهزینه (با شکاف خریدوفروش و اجرت)، "
        f"از ابزارهای کم‌اصطکاک بورسی (صندوق‌های کالایی، گواهی سپرده یا مشتقات نقدشونده) استفاده کنید."
    )

    if tier == "low":
        tone_color = "#ef4444"
        headline = f"جمع‌بندی اجرایی {metal_name}: {bias_label} — احتیاط بالا (اعتبار آماری پایین)"
    elif bias_code == "bull":
        tone_color = "#10b981"
        headline = f"جمع‌بندی اجرایی {metal_name}: سوگیری صعودی ۲ هفته‌ای ({p_up_pct:.1f}٪)"
    elif bias_code == "bear":
        tone_color = "#ef4444"
        headline = f"جمع‌بندی اجرایی {metal_name}: سوگیری نزولی ۲ هفته‌ای (احتمال افت {p_down_pct:.1f}٪)"
    else:
        tone_color = "#f59e0b"
        headline = f"جمع‌بندی اجرایی {metal_name}: تعادل و نوسان محدود ({p_up_pct:.1f}٪)"

    return {
        "headline": headline,
        "lines": [line_1, line_2, line_3],
        "tone_color": tone_color,
    }


# ==============================================================================
# 6.5. جدول مرجع اطمینان تجربی Walk-Forward (بدون تاخیر) + شبیه‌ساز سفر در زمان (هر تاریخ دلخواه)
# ==============================================================================
def build_wf_confidence_lookup(
    metal: str,
    audit_df: pd.DataFrame,
    ind_df: pd.DataFrame,
    cache_key: Optional[str] = None,
) -> Dict:
    """
    ساخت «جدول مرجع اطمینان تجربی» (Pre-computed Empirical Confidence Lookup Table)
    منحصراً روی آزمون‌های واقعی خارج از نمونه Walk-Forward (صفر نگاه به آینده):
    - دقت واقعی کل تاریخچه (overall)
    - دقت واقعی ۲۰ دوره اخیر (recent_20) برای کشف فرسایش مدل (Model Drift)
    - دقت تفکیکی بر اساس رژیم تکنیکال (trending / ranging / shock)
    - دقت تفکیکی به تفکیک سال میلادی برای شفافیت کامل
    - ذخیره پایدار در SQLite برای دسترسی آنی (Zero Runtime Penalty)
    """
    if audit_df is None or audit_df.empty:
        return {
            "metal": metal,
            "n_total": 0,
            "overall": {
                "n": 0,
                "hits": 0,
                "hit_rate_pct": 50.0,
                "empirical_confidence_pct": 50.0,
                "brier_score": 0.25,
                "brier_skill": 0.0,
            },
            "recent_20": {
                "n": 0,
                "hit_rate_pct": 50.0,
                "brier_score": 0.25,
                "drift_delta_brier": 0.0,
            },
            "by_tech_regime": {},
            "by_year": [],
            "current_drawdown_pct": 0.0,
        }

    df = audit_df.copy()
    dates = pd.to_datetime(df["date"])
    er_aligned = ind_df["er_10"].reindex(dates).fillna(0.30).values.astype(float) if "er_10" in ind_df.columns else np.full(len(df), 0.30)
    atr_aligned = ind_df["atr_ratio"].reindex(dates).fillna(1.0).values.astype(float) if "atr_ratio" in ind_df.columns else np.full(len(df), 1.0)
    df["tech_regime"] = [_classify_tech_regime_scalar(e, a) for e, a in zip(er_aligned, atr_aligned)]
    df["year"] = dates.dt.year

    def _summarize_slice(sub: pd.DataFrame) -> Dict:
        n_s = int(len(sub))
        if n_s == 0:
            return {
                "n": 0,
                "hits": 0,
                "hit_rate_pct": 50.0,
                "empirical_confidence_pct": 50.0,
                "brier_score": 0.25,
                "brier_skill": 0.0,
            }
        hits = int(sub["hit"].sum())
        hit_rate = hits / float(n_s)
        # تعدیل بیزین (Bayesian Shrinkage) برای جلوگیری از ۱۰۰٪ کاذب در نمونه‌های کوچک
        emp_conf = (hits + 2.0) / (n_s + 4.0)
        bs = float(sub["brier_i"].mean())
        base_r = float(sub["y_true"].mean())
        clim = max(base_r * (1.0 - base_r), 0.10)
        bss = 1.0 - (bs / clim)
        return {
            "n": n_s,
            "hits": hits,
            "hit_rate_pct": round(hit_rate * 100.0, 2),
            "empirical_confidence_pct": round(emp_conf * 100.0, 2),
            "brier_score": round(bs, 4),
            "brier_skill": round(bss, 4),
        }

    overall = _summarize_slice(df)
    rec_df = df.tail(20)
    rec_sum = _summarize_slice(rec_df)
    drift_delta_brier = round(rec_sum["brier_score"] - overall["brier_score"], 4)

    regime_labels_fa = {
        "trending": "رونددار (Trending)",
        "ranging": "نوسانی / رنج (Ranging)",
        "shock": "شوک نوسانی (Shock)",
    }
    by_tech_regime: Dict[str, Dict] = {}
    for rk in ("trending", "ranging", "shock"):
        sub_r = df[df["tech_regime"] == rk]
        stat = _summarize_slice(sub_r)
        stat["label_fa"] = regime_labels_fa[rk]
        by_tech_regime[rk] = stat

    by_year: List[Dict] = []
    for yr, grp in df.groupby("year", sort=True):
        st_y = _summarize_slice(grp)
        st_y["year"] = int(yr)
        by_year.append(st_y)

    # محاسبه افت سرمایه فعلی (Current Drawdown from Peak) برای مدارشکن ناظر
    cur_dd_pct = 0.0
    if "equity" in df.columns and len(df) > 0:
        eq = np.concatenate(([1.0], df["equity"].astype(float).values))
        peak = float(np.max(eq))
        cur_dd_pct = round(((float(eq[-1]) / max(peak, 1e-12)) - 1.0) * 100.0, 2)

    payload = {
        "metal": metal,
        "n_total": int(len(df)),
        "overall": overall,
        "recent_20": {
            "n": rec_sum["n"],
            "hit_rate_pct": rec_sum["hit_rate_pct"],
            "empirical_confidence_pct": rec_sum["empirical_confidence_pct"],
            "brier_score": rec_sum["brier_score"],
            "drift_delta_brier": drift_delta_brier,
        },
        "by_tech_regime": by_tech_regime,
        "by_year": by_year,
        "current_drawdown_pct": cur_dd_pct,
    }

    if cache_key and save_wf_lookup_cache is not None:
        try:
            save_wf_lookup_cache(metal, cache_key, payload)
        except Exception:
            pass

    return payload


def simulate_historical_date_forecast(
    metal: str,
    master_data: Dict,
    target_date: date,
    reg_c: float = 0.08,
    half_life: float = TIME_DECAY_HALF_LIFE,
) -> Dict:
    """
    موتور «سفر در زمان / آزمون واقعی روی هر تاریخ دلخواه» (صفر Data Leakage):
    - فرض می‌کند امروز دقیقاً `target_date` است (مثلاً فروردین ۱۴۰۴).
    - تمام داده‌های بعد از `target_date` را کاملاً ماسک می‌کند و مدل‌های لجستیک، GBDT و
      رگرسیون چندکی را منحصراً روی تاریخچه‌ای آموزش می‌دهد که برچسب ۱۰ روزه‌شان پیش از `target_date`
      قطعی شده است.
    - پیش‌بینی ۱۰ روز معاملاتی آینده را تولید کرده و سپس آن را با واقعیت واقعی بازار در ۱۰ روز بعد
      (قیمت، بازده، جهت، ماندن در بازه و برخورد/عدم برخورد با حد ابطال) مقایسه می‌کند.
    """
    meta = METALS_META[metal]
    ohlcv_df = master_data["ohlcv"][metal]
    if ohlcv_df is None or ohlcv_df.empty or len(ohlcv_df) < 460:
        return {"error": f"داده تاریخی کافی برای آزمون سفر در زمان {meta['short']} موجود نیست."}

    X_full, y_full, ind_full = build_feature_matrix(metal, master_data)
    valid_mask = X_full.notna().all(axis=1)
    X_clean = X_full[valid_mask].copy()
    y_clean = y_full.reindex(X_clean.index)
    ind_clean = ind_full.reindex(X_clean.index)

    dates = X_clean.index
    target_ts = pd.Timestamp(target_date)
    pos = int(dates.searchsorted(target_ts, side="right")) - 1

    if pos < 250:
        return {"error": "تاریخ انتخاب‌شده بیش از حد قدیمی است (حداقل ۲۵۰ روز معاملاتی سابقه پیشین لازم است)."}
    if pos + HORIZON_DAYS >= len(X_clean):
        return {"error": "برای این تاریخ هنوز ۱۰ روز معاملاتی واقعی در آینده سپری نشده است؛ تاریخ قدیمی‌تری انتخاب کنید."}

    anchor_dt = dates[pos].date()
    anchor_px = float(ind_clean["Close"].iloc[pos])

    # کلید ضدنشت داده: فقط نمونه‌هایی که برچسب ۱۰ روزه‌شان اکیداً تا روز pos قطعی شده (train_end = pos - 10)
    train_end = pos - HORIZON_DAYS
    X_vals = X_clean.values.astype(float)
    y_vals = y_clean.values.astype(float)
    c_vals = ind_clean["Close"].values.astype(float)

    fwd_c = ind_clean["Close"].shift(-HORIZON_DAYS)
    y_ret_vals = np.where(
        fwd_c.notna() & (ind_clean["Close"] > 0) & (fwd_c > 0),
        np.log(fwd_c / ind_clean["Close"]),
        np.nan,
    ).astype(float)

    tr_idxs = np.arange(0, train_end + 1, 5)
    tr_idxs = tr_idxs[~np.isnan(y_vals[tr_idxs])]
    if len(tr_idxs) < 40:
        return {"error": "نمونه آموزشی کافی پیش از این تاریخ در دسترس نیست."}

    X_tr = X_vals[tr_idxs]
    y_tr = y_vals[tr_idxs].astype(int)
    w_tr = _compute_time_decay_weights(tr_idxs, train_end, half_life=half_life)
    x_q = X_vals[pos].reshape(1, -1)

    # مدل A (لجستیک L2)
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    clf_a = LogisticRegression(C=reg_c, solver="lbfgs", max_iter=500)
    clf_a.fit(X_tr_sc, y_tr, sample_weight=w_tr)
    p_a = float(np.clip(clf_a.predict_proba(scaler.transform(x_q))[0, 1], 0.05, 0.95))

    # مدل B (HistGradientBoosting)
    clf_b = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=40,
        max_iter=80,
        learning_rate=0.05,
        l2_regularization=2.0,
        random_state=42,
    )
    clf_b.fit(X_tr, y_tr, sample_weight=w_tr)
    p_b = float(np.clip(clf_b.predict_proba(x_q)[0, 1], 0.05, 0.95))
    p_ml = float(np.clip(0.5 * p_a + 0.5 * p_b, 0.05, 0.95))

    # چندک‌های نامتقارن q10 / q50 / q90 (صرفاً روی تاریخچه <= train_end)
    tr_q_idxs = tr_idxs[~np.isnan(y_ret_vals[tr_idxs])]
    X_tr_q = X_vals[tr_q_idxs]
    y_tr_q = y_ret_vals[tr_q_idxs]
    w_tr_q = _compute_time_decay_weights(tr_q_idxs, train_end, half_life=half_life)
    raw_qs: List[float] = []
    for qv in (0.10, 0.50, 0.90):
        reg = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=qv,
            max_depth=3,
            min_samples_leaf=40,
            max_iter=70,
            learning_rate=0.05,
            l2_regularization=2.0,
            random_state=42,
        )
        reg.fit(X_tr_q, y_tr_q, sample_weight=w_tr_q)
        raw_qs.append(float(np.clip(reg.predict(x_q)[0], -0.50, 0.50)))
    q10_l, q50_l, q90_l = sorted(raw_qs)
    quantiles = {
        "q10_ret_pct": round((math.exp(q10_l) - 1.0) * 100.0, 4),
        "q50_ret_pct": round((math.exp(q50_l) - 1.0) * 100.0, 4),
        "q90_ret_pct": round((math.exp(q90_l) - 1.0) * 100.0, 4),
    }

    # برش علّی دیتافریم تا روز pos (صفر اطلاعات آینده)
    ind_hist = ind_clean.iloc[: pos + 1]
    feat_snap = {k: float(X_clean[k].iloc[pos]) for k in X_clean.columns}
    tech_reg = classify_technical_regime(ind_hist)
    tail_mults = compute_empirical_tail_multipliers(ind_hist.iloc[:-HORIZON_DAYS])

    # اعمال لایه فاندامنتال و MMI بدون خبر آینده (fetch_rss=False)
    p_final = p_ml
    fund_overlay = None
    if compute_fundamental_and_noise_overlay is not None:
        fund_overlay = compute_fundamental_and_noise_overlay(
            metal=metal,
            ind_df=ind_hist,
            feature_snapshot=feat_snap,
            macro_regime={"code": "neutral"},
            p_up_ml=p_ml,
            fetch_rss=False,
        )
        p_final = float(fund_overlay["p_up_fused"])

    ev_hist = _fetch_upcoming_macro_events(ref_date=anchor_dt)
    projection = compute_scenarios_cone_and_levels(
        ref_price=anchor_px,
        ind_df=ind_hist,
        p_up=p_final,
        tail_multipliers=tail_mults,
        quantiles=quantiles,
        macro_events=ev_hist,
    )

    # مقایسه با واقعیت واقعی بازار در ۱۰ روز معاملاتی پس از anchor_dt
    past_2w_df = ind_clean.iloc[max(0, pos - HORIZON_DAYS) : pos + 1].copy()
    actual_next_2w_df = ind_clean.iloc[pos : pos + HORIZON_DAYS + 1].copy()
    actual_end_dt = actual_next_2w_df.index[-1].date()
    actual_end_px = float(actual_next_2w_df["Close"].iloc[-1])
    actual_ret_pct = (actual_end_px / anchor_px - 1.0) * 100.0

    pred_up = p_final >= 0.50
    actual_up = actual_end_px > anchor_px
    direction_correct = bool(pred_up == actual_up)

    q10_px = float(projection["q10_price"])
    q90_px = float(projection["q90_price"])
    stayed_in_q10_q90 = bool(min(q10_px, q90_px) <= actual_end_px <= max(q10_px, q90_px))
    end68 = projection["cone"]["end_68"]
    end95 = projection["cone"]["end_95"]
    stayed_in_ci68 = bool(end68[0] <= actual_end_px <= end68[1])
    stayed_in_ci95 = bool(end95[0] <= actual_end_px <= end95[1])

    inv_px = float(projection["levels"]["invalidation"])
    fut_bars_only = actual_next_2w_df.iloc[1:]
    if inv_px < anchor_px:
        invalidation_hit = bool(float(fut_bars_only["Low"].min()) <= inv_px)
    else:
        invalidation_hit = bool(float(fut_bars_only["High"].max()) >= inv_px)

    return {
        "m": metal,
        "meta": meta,
        "anchor_date": anchor_dt,
        "anchor_jalali": date_to_jalali_str(anchor_dt),
        "actual_end_date": actual_end_dt,
        "actual_end_jalali": date_to_jalali_str(actual_end_dt),
        "anchor_price": anchor_px,
        "p_up_ml": round(p_ml, 4),
        "p_up_logistic": round(p_a, 4),
        "p_up_gbdt": round(p_b, 4),
        "p_up_final": round(p_final, 4),
        "projection": projection,
        "technical_regime": tech_reg,
        "fundamental_overlay": fund_overlay,
        "past_2w_df": past_2w_df,
        "actual_next_2w_df": actual_next_2w_df,
        "actual_end_price": actual_end_px,
        "actual_ret_pct": round(actual_ret_pct, 2),
        "direction_correct": direction_correct,
        "stayed_in_q10_q90": stayed_in_q10_q90,
        "stayed_in_ci68": stayed_in_ci68,
        "stayed_in_ci95": stayed_in_ci95,
        "invalidation_hit": invalidation_hit,
    }


# ==============================================================================
# 7. پایپ‌لاین دو مرحله‌ای کش (Daily Core + Live Quote Projection) و Wrapper سازگار
# ==============================================================================
def compute_daily_quant_core(metal: str, master_data: Dict) -> Dict:
    """
    مرحله ۱ (سنگین و قابل کش روزانه در app.py — بدون هیچ وابستگی به quotes زنده):
    - محاسبه اندیکاتورهای OHLCV + Quant Price Action علّی
    - تشخیص رژیم تکنیکال ساختار بازار (trending / ranging / shock)
    - ساخت ماتریس ویژگی‌های اختصاصی فلز (METAL_FEATURES[metal])
    - ماژول ۱: موتور فصلی ۱۵ ساله + Wilson 95% CI
    - ماژول ۲: موتور تطبیق الگوی هم‌رژیم ۱۴۰۰ تا T-15 + ۴ دوره غیرهم‌پوشان
    - ماژول ۳: موتور ترکیبی سه‌خروجی v10 (جهت، چندک نامتقارن و بک‌تست اقتصادی)
    - استخراج ضرایب دم ضخیم تجربی
    """
    meta = METALS_META[metal]
    ohlcv_df = master_data["ohlcv"][metal]

    if ohlcv_df.empty or len(ohlcv_df) < 120:
        return {"error": f"داده کافی برای تحلیل {meta['short']} در دسترس نیست.", "m": metal, "meta": meta}

    X, y, ind_df = build_feature_matrix(metal, master_data)
    ref_date = ind_df.index[-1].date()
    daily_close = float(ind_df["Close"].iloc[-1])

    # رژیم تکنیکال (ساختار بازار)
    technical_regime = classify_technical_regime(ind_df)

    # ماژول ۱: فصلی ۱۵ ساله
    seasonality = compute_seasonality_15y(ind_df["Close"], ref_date, lookback_years=SEASONALITY_YEARS)

    # ماژول ۲: تطبیق الگوی هم‌رژیم ۱۴۰۰ تا T-15
    analogs = find_analog_patterns(ind_df, start_date=MODERN_START_DATE, embargo_days=ANALOG_EMBARGO_DAYS, top_k=4)

    # ماژول ۳: موتور سه‌خروجی وزن‌دهی‌شده زمانی (Walk-Forward)
    wf_model = run_walk_forward_triple_head(X, y, ind_df["Close"])

    # ضرایب دم ضخیم تجربی برای مخروط اطمینان
    tail_multipliers = compute_empirical_tail_multipliers(ind_df)

    past_2w_df = ind_df.iloc[-11:].copy()
    past_2w_ret = (float(past_2w_df["Close"].iloc[-1]) / float(past_2w_df["Close"].iloc[0]) - 1.0) * 100.0

    latest_ind = {
        "rsi14": float(ind_df["rsi14"].iloc[-1]),
        "ema20": float(ind_df["ema20"].iloc[-1]),
        "ema50": float(ind_df["ema50"].iloc[-1]),
        "macd": float(ind_df["macd"].iloc[-1]),
        "macd_hist": float(ind_df["macd_hist"].iloc[-1]),
        "atr14": float(ind_df["atr14"].iloc[-1]),
        "atr_ratio": float(ind_df["atr_ratio"].iloc[-1]),
        "er_10": float(ind_df["er_10"].iloc[-1]),
        "bb_squeeze": float(ind_df["bb_squeeze"].iloc[-1]),
        "wk_trend": float(ind_df["wk_trend"].iloc[-1]) if pd.notna(ind_df["wk_trend"].iloc[-1]) else 0.0,
        "clv_5": float(ind_df["clv_5"].iloc[-1]),
        "vol_z20": float(ind_df["vol_z20"].iloc[-1]),
    }

    active_cols = list(X.columns)
    feature_snapshot = {k: float(X[k].iloc[-1]) if pd.notna(X[k].iloc[-1]) else 0.0 for k in active_cols}

    # ساخت و ذخیره جدول مرجع اطمینان تجربی Walk-Forward (تفکیک رژیم و ۲۰ دوره اخیر)
    wf_cache_key = f"{metal}:{ref_date}:{len(ind_df)}"
    wf_confidence_lookup = build_wf_confidence_lookup(
        metal=metal,
        audit_df=wf_model.get("audit_df"),
        ind_df=ind_df,
        cache_key=wf_cache_key,
    )

    return {
        "m": metal,
        "meta": meta,
        "ref_date": ref_date,
        "daily_close": daily_close,
        "ind_df": ind_df,
        "past_2w_df": past_2w_df,
        "past_2w_ret": past_2w_ret,
        "indicators": latest_ind,
        "technical_regime": technical_regime,
        "seasonality": seasonality,
        "analogs": analogs,
        "model": wf_model,
        "wf_confidence_lookup": wf_confidence_lookup,
        "tail_multipliers": tail_multipliers,
        "n_trading_days": int(len(ind_df)),
        "active_features": active_cols,
        "feature_snapshot": feature_snapshot,
    }


def attach_live_quote_projection(core_res: Dict, master_data: Dict, quotes: Dict) -> Dict:
    """
    مرحله ۲ (فوق‌سبک برای به‌روزرسانی لحظه‌ای قیمت روی خروجی کش‌شده compute_daily_quant_core):
    - طبقه‌بندی رژیم کلان با نرخ‌های لحظه‌ای و ترکیب با رژیم تکنیکال
    - دریافت گارد تقویمی رویدادهای کلان پیشِ‌رو از storage_journal.py
    - محاسبه امید ریاضی چندکی، نسبت سود به ریسک، سناریوها، مخروط اطمینان و سطوح ابطال
    - تولید جمع‌بندی اجرایی ۳ خطی بدون تغییر دادن (mutate نکردن) core_res
    """
    if "error" in core_res:
        return dict(core_res)

    metal = core_res["m"]
    meta = core_res["meta"]
    ind_df = core_res["ind_df"]
    wf_model = core_res["model"]
    seasonality = core_res["seasonality"]
    analogs = core_res["analogs"]
    tail_multipliers = core_res.get("tail_multipliers")
    technical_regime = core_res.get("technical_regime") or classify_technical_regime(ind_df)

    quote = quotes.get(metal, {})
    live_px = float(quote.get("price", 0.0)) if quote else 0.0
    ref_price = live_px if live_px > 0.0 else float(core_res["daily_close"])

    # رژیم کلان فعلی با قیمت‌های زنده
    macro_regime = classify_macro_regime(master_data, quotes)

    # رویدادهای کلان پیشِ‌رو برای گارد تقویمی مخروط نوسان
    macro_events = _fetch_upcoming_macro_events(ref_date=tehran_now().date())

    # لایه فاندامنتال کمی + فیلتر اخبار سیاسی/هیجانی + شاخص دستکاری بازار (MMI)
    p_up_effective = float(wf_model["p_up_live"])
    fundamental_overlay = None
    if compute_fundamental_and_noise_overlay is not None:
        try:
            fundamental_overlay = compute_fundamental_and_noise_overlay(
                metal=metal,
                ind_df=ind_df,
                feature_snapshot=core_res.get("feature_snapshot", {}),
                macro_regime=macro_regime,
                p_up_ml=p_up_effective,
                fetch_rss=True,
            )
            p_up_effective = float(fundamental_overlay.get("p_up_fused", p_up_effective))
        except Exception:
            fundamental_overlay = None

    # سناریوها، امید ریاضی چندکی، نسبت سود به ریسک و مخروط اطمینان روی ref_price لحظه‌ای
    projection = compute_scenarios_cone_and_levels(
        ref_price=ref_price,
        ind_df=ind_df,
        p_up=p_up_effective,
        tail_multipliers=tail_multipliers,
        quantiles=wf_model.get("quantiles"),
        macro_events=macro_events,
    )
    projection["p_up_effective"] = round(float(p_up_effective), 4)

    # جمع‌بندی اجرایی ۳ خطی
    executive_verdict = build_executive_verdict(
        metal=metal,
        wf_model=wf_model,
        projection=projection,
        macro_regime=macro_regime,
        seasonality=seasonality,
        analogs=analogs,
        technical_regime=technical_regime,
    )

    return {
        "m": metal,
        "meta": meta,
        "quote": quote,
        "ref_price": ref_price,
        "ref_date": core_res["ref_date"],
        "past_2w_df": core_res["past_2w_df"],
        "past_2w_ret": core_res["past_2w_ret"],
        "indicators": core_res["indicators"],
        "technical_regime": technical_regime,
        "seasonality": seasonality,
        "analogs": analogs,
        "model": wf_model,
        "wf_confidence_lookup": core_res.get("wf_confidence_lookup"),
        "fundamental_overlay": fundamental_overlay,
        "macro_regime": macro_regime,
        "projection": projection,
        "executive_verdict": executive_verdict,
        "n_trading_days": core_res["n_trading_days"],
        "active_features": core_res["active_features"],
        "feature_snapshot": core_res["feature_snapshot"],
    }


def analyze_metal_quant(metal: str, master_data: Dict, quotes: Dict) -> Dict:
    """Wrapper سازگار با نسخه‌های قبلی: اجرای هسته کمی روزانه و اتصال قیمت لحظه‌ای."""
    core_res = compute_daily_quant_core(metal, master_data)
    return attach_live_quote_projection(core_res, master_data, quotes)
