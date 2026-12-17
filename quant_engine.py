# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v9.1 Final (Verified Export)
"""
quant_engine.py
موتور کمی ۳ ماژوله برای MetalsPro Quant v9.1
- اندیکاتورهای واقعی روی روزهای معاملاتی OHLCV (Wilder RSI14, MACD, EMA20/50, ATR10/14/50)
- تفکیک ویژگی‌های اختصاصی هر فلز (۱۰ ویژگی برای طلا/نقره بدون نویز شکاف مس، ۱۱ ویژگی برای مس)
- ماژول ۱: موتور فصلی ۱۵ ساله + نرخ برد، میانه بازده، انحراف معیار و بازه اطمینان ۹۵٪ ویلسون
- ماژول ۲: موتور تطبیق الگوی چندبعدی از فروردین ۱۴۰۰ تا T-15 (ضد Data Leakage) + ۴ دوره غیرهم‌پوشان
- ماژول ۳: مدل رگرسیون لجستیک منظم‌شده (L2) با آموزش Expanding-Window Walk-Forward،
           محاسبه Walk-Forward Brier Score دقیقاً روی خروجی مدل نهایی، گیت اعتبارسنجی خودکار،
           مخروط اطمینان دم ضخیم تجربی (Empirical Fat-Tail Cone ۶۸٪ و ۹۵٪)، رژیم کلان،
           ۳ سناریوی Bull/Base/Bear، سطح ابطال، حمایت/مقاومت و جمع‌بندی اجرایی ۳ خطی
- معماری دو مرحله‌ای کش (Daily Core + Live Quote Attachment) برای سرعت بالا در app.py
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_pipeline import METALS_META, MODERN_START_DATE
from jalali_utils import date_to_jalali_str, g2j, j2g
from market_extensions import compute_comex_lme_spread_series, compute_etf_flow_series

HORIZON_DAYS = 10          # ۲ هفته آینده = ۱۰ روز معاملاتی
ANALOG_EMBARGO_DAYS = 15   # جلوگیری مطلق از Data Leakage (۱۰ روز افق + ۵ روز حاشیه ایمنی)
SEASONALITY_YEARS = 15     # افق ۱۵ ساله فصلی

_BASE_METAL_FEATURES: List[str] = [
    "f_seas",
    "f_analog",
    "rsi_norm",
    "ema_trend",
    "macd_norm",
    "atr_ratio_log",
    "dxy_20d",
    "tips_20d",
    "intermarket",
    "etf_flow_20d",
]

FEATURE_NAMES: List[str] = list(_BASE_METAL_FEATURES) + ["comex_lme_spread"]

# تفکیک علمی ویژگی‌های اختصاصی هر فلز:
# طلا (xau) و نقره (xag): ۱۰ ویژگی (حذف نویز شکاف قیمتی مس COMEX-LME)
# مس (cu): هر ۱۱ ویژگی (شامل شکاف قیمتی COMEX-LME)
METAL_FEATURES: Dict[str, List[str]] = {
    "xau": list(_BASE_METAL_FEATURES),
    "xag": list(_BASE_METAL_FEATURES),
    "cu": list(FEATURE_NAMES),
}

FEATURE_LABELS_FA: Dict[str, str] = {
    "f_seas": "فصلی ۱۵ ساله",
    "f_analog": "تطبیق الگوی چندبعدی",
    "rsi_norm": "مومنتوم Wilder RSI(14)",
    "ema_trend": "روند EMA20/50 تعدیل‌شده با ATR",
    "macd_norm": "شتاب هیستوگرام MACD",
    "atr_ratio_log": "نسبت نوسان ATR10/ATR50",
    "dxy_20d": "روند ۲۰ روزه شاخص دلار (DXY)",
    "tips_20d": "تغییر ۲۰ روزه نرخ واقعی (TIPS 10Y)",
    "intermarket": "نسبت بین‌بازاری (GSR / Cu-Au)",
    "etf_flow_20d": "جریان پول ۲۰ روزه ETF مرجع",
    "comex_lme_spread": "شکاف قیمتی COMEX-LME (علّی)",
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
# 2. اندیکاتورهای واقعی تکنیکال (روی روزهای معاملاتی OHLCV)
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
    """محاسبه تمام اندیکاتورهای واقعی مورد نیاز روی OHLCV یک فلز."""
    df = ohlcv_df.copy()
    c = df["Close"]
    h = df["High"]
    l = df["Low"]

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
    return df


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

        # یافتن نزدیک‌ترین روز معاملاتی تا یا پیش از anchor_ts (حداکثر ۶ روز تقویمی فاصله)
        pos = int(idx_dates.searchsorted(anchor_ts, side="right")) - 1
        if pos < HORIZON_DAYS or pos + HORIZON_DAYS >= n_total:
            continue
        if abs((idx_dates[pos].date() - anchor_g).days) > 6:
            continue
        # تضمین عدم تداخل با تاریخ مرجع فعلی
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

    # نرخ برد منظم‌شده برای استفاده پایدار در ویژگی‌ها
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
    برای هر روز t، صرفاً از سال‌های تقویمی پیشین که بازده ۱۰ روز بعدشان پیش از t قطعی شده استفاده می‌کند.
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

    # نگهداری نگاشت (year -> (doys, fwd_up, idx)) برای جستجوی فوق‌سریع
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
            # یافتن نزدیک‌ترین روز تقویمی سال گذشته در بازه ±۴ روز
            diffs = np.abs(p_doys - cur_doy)
            best_j = int(np.argmin(diffs))
            if diffs[best_j] <= 4:
                orig_idx = int(p_idxs[best_j])
                # تضمین علّیت کامل: تاریخ تحقق برچسب (orig_idx + 10) باید اکیداً قبل از i باشد
                if orig_idx + HORIZON_DAYS < i and not np.isnan(p_up[best_j]):
                    wins += p_up[best_j]
                    cnt += 1.0
        out[i] = ((wins + 2.0) / (cnt + 4.0)) - 0.5

    return pd.Series(out, index=dates, name="f_seas")


# ==============================================================================
# 4. ماژول ۲: موتور تطبیق الگوی ۱۴۰۰ تا امروز (چندبعدی + ضد Data Leakage)
# ==============================================================================
def _build_pattern_descriptors(ind_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    استخراج بردار ویژگی چندبعدی هر پنجره ۱۰ روزه برای تطبیق الگو:
    1) شکل مسیر نرمال‌شده ۱۰ روزه (Z-scored cumulative path) + بازده تعدیل‌شده ۱۰ روزه
    2) نسبت نوسان log(ATR10 / ATR50)
    3) مومنتوم (RSI14 - 50) / 20
    """
    close = ind_df["Close"].values.astype(float)
    rsi = ind_df["rsi14"].values.astype(float)
    atr_ratio = ind_df["atr_ratio"].values.astype(float)
    vol20 = ind_df["vol20"].values.astype(float)
    n = len(close)

    # ماتریس (n, 13): ۱۰ نقطه شکل مسیر + بازده ۱۰ روزه نرمال‌شده + نسبت نوسان + مومنتوم RSI
    desc = np.full((n, 13), np.nan, dtype=float)
    valid = np.zeros(n, dtype=bool)
    fwd_ret_pct = np.full(n, np.nan, dtype=float)

    for i in range(HORIZON_DAYS, n):
        win = close[i - HORIZON_DAYS : i + 1]
        if np.any(win <= 0) or np.isnan(rsi[i]) or np.isnan(atr_ratio[i]) or atr_ratio[i] <= 0:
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

        desc[i, :10] = shape_vec
        desc[i, 10] = z_ret_10d
        desc[i, 11] = atr_log
        desc[i, 12] = rsi_z
        valid[i] = True

        if i + HORIZON_DAYS < n:
            fwd_ret_pct[i] = (close[i + HORIZON_DAYS] / close[i] - 1.0) * 100.0

    return desc, valid, fwd_ret_pct


# وزن‌های فاصله چندبعدی: شکل مسیر (۵۵٪)، بازده نرمال‌شده (۱۵٪)، نسبت نوسان ATR (۱۵٪)، مومنتوم RSI (۱۵٪)
_ANALOG_WEIGHTS = np.array(
    [0.055] * 10 + [0.15, 0.15, 0.15],
    dtype=float,
)
_ANALOG_SCALES = np.array(
    [1.35] * 10 + [1.4, 0.45, 1.0],
    dtype=float,
)


def _weighted_distances(target_vec: np.ndarray, cand_matrix: np.ndarray) -> np.ndarray:
    """فاصله اقلیدسی وزنی نرمال‌شده میان پنجره هدف و تمام نامزدها."""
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
    جستجوی الگوهای مشابه صرفاً از فروردین ۱۴۰۰ (2021-03-21) تا ۱۵ روز معاملاتی قبل از امروز.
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
    # اولین نقطه معتبر باید حداقل ۱۰ روز پس از start_pos باشد تا کل پنجره در دوره مدرن باشد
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

    # انتخاب ۴ دوره کاملاً غیرهم‌پوشان (فاصله حداقل ۱۰ روز معاملاتی میان پایان هر دو دوره)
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
                    "atr_ratio": float(ind_df["atr_ratio"].iloc[ci]),
                    "rsi14": float(ind_df["rsi14"].iloc[ci]),
                    # مسیرها نسبت به روز ۰ (نقطه تطبیق = ۰٪) برای نمودار هم‌پوشان
                    "past_path_pct": ((past_win / anchor_px) - 1.0) * 100.0,
                    "fut_path_pct": ((fut_win / anchor_px) - 1.0) * 100.0,
                }
            )
            chosen_idxs.append(ci)
            if len(chosen) >= top_k:
                break

    # احتمال کرنل گاوسی روی کل نامزدهای مدرن (برای گزارش و مقایسه)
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
    محاسبه علّی ویژگی تطبیق الگوی چندبعدی (f_analog) برای هر روز t در ماتریس ویژگی‌ها.
    - برای تاریخ‌های پس از فروردین ۱۴۰۱ تا امروز، شروع جستجو روی 2021-03-21 (دوره مدرن) قفل می‌شود.
    - برای تاریخ‌های قبل از آن (جهت آموزش بلندمدت مدل لجستیک)، از پنجره لغزان علّی ~۵ ساله استفاده می‌شود.
    - در تمامی نقاط، انتهای جستجو اکیداً روی t - embargo_days قفل است (صفر Data Leakage).
    - بهینه‌شده با ماتریس پیش‌مقیاس‌شده BLAS برای اجرای فوق‌سریع روی Streamlit Cloud.
    """
    desc, valid, fwd_ret_pct = _build_pattern_descriptors(ind_df)
    dates = ind_df.index
    n = len(ind_df)
    modern_ts = pd.Timestamp(MODERN_START_DATE)
    modern_pos = int(dates.searchsorted(modern_ts, side="left"))

    out = np.full(n, 0.0, dtype=float)
    valid_lbl = valid & (~np.isnan(fwd_ret_pct))
    y_all = np.where(np.isnan(fwd_ret_pct), 0.0, (fwd_ret_pct > 0.0).astype(float))

    # پیش‌مقیاس‌گذاری بردارها برای محاسبه دقیق و فوق‌سریع فاصله مربعی اقلیدسی وزنی
    scale_factor = np.sqrt(_ANALOG_WEIGHTS) / _ANALOG_SCALES
    scaled_desc = np.where(np.isnan(desc), 0.0, desc) * scale_factor
    sq_norms = np.sum(scaled_desc * scaled_desc, axis=1)

    for i in range(HORIZON_DAYS + embargo_days + 40, n):
        if not valid[i]:
            continue
        hi = i - embargo_days
        # اگر بیش از ۲۵۰ روز از آغاز دوره مدرن (۱۴۰۰) گذشته باشد، صرفاً دوره مدرن را جستجو کن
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
# 5. ماژول ۳: ماتریس ویژگی‌های اختصاصی، لجستیک L2، Walk-Forward و گیت اعتبارسنجی
# ==============================================================================
def build_feature_matrix(metal: str, master_data: Dict) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    ساخت ماتریس ویژگی‌های اختصاصی هر فلز (METAL_FEATURES[metal]) به‌صورت پیوسته و کاملاً علّی:
    - طلا و نقره: ۱۰ ویژگی (بدون comex_lme_spread برای حذف نویز شکاف مس)
    - مس: ۱۱ ویژگی (شامل comex_lme_spread)
    - برچسب باینری هدف: y_t = I(P_{t+10} > P_t)
    """
    active_features = list(METAL_FEATURES.get(metal, FEATURE_NAMES))
    ohlcv_metal = master_data["ohlcv"][metal]
    closes_all = master_data["closes"]
    ind_df = compute_indicators_df(ohlcv_metal)

    idx = ind_df.index
    c = ind_df["Close"]
    atr14 = ind_df["atr14"].replace(0.0, np.nan)

    # ۱. ویژگی فصلی ۱۵ ساله علّی
    f_seas = _compute_causal_seasonality_series(c, lookback_years=SEASONALITY_YEARS)

    # ۲. ویژگی تطبیق الگوی چندبعدی علّی
    f_analog = _compute_causal_analog_series(ind_df, embargo_days=ANALOG_EMBARGO_DAYS)

    # ۳ تا ۶. ویژگی‌های تکنیکال واقعی (هموار و بدون پله)
    rsi_norm = (ind_df["rsi14"] - 50.0) / 20.0
    ema_trend = ((ind_df["ema20"] - ind_df["ema50"]) / atr14).clip(-5.0, 5.0)
    macd_norm = (ind_df["macd_hist"] / atr14).clip(-3.0, 3.0)
    atr_ratio_log = np.log(ind_df["atr_ratio"].clip(lower=0.25, upper=4.0))

    # ۷. روند ۲۰ روزه شاخص دلار (DXY)
    if "dxy" in closes_all.columns:
        dxy_aligned = closes_all["dxy"].reindex(idx).ffill(limit=5)
        dxy_20d = np.log(dxy_aligned / dxy_aligned.shift(20)).clip(-0.15, 0.15)
    else:
        dxy_20d = pd.Series(0.0, index=idx)

    # ۸. تغییر ۲۰ روزه نرخ بهره واقعی ۱۰ ساله (TIPS 10Y)
    if "tips" in closes_all.columns and closes_all["tips"].notna().sum() > 50:
        tips_aligned = closes_all["tips"].reindex(idx).ffill(limit=5)
        tips_20d = (tips_aligned - tips_aligned.shift(20)).clip(-1.5, 1.5)
    else:
        tips_20d = pd.Series(0.0, index=idx)

    # ۹. متغیر بین‌بازاری (GSR برای طلا/نقره، نسبت مس به طلا برای مس)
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

    # ۱۰. جریان پول ۲۰ روزه ETF مرجع (GLD / SLV / CPER) — علّی و بدون Data Leakage
    etf_flow_20d = compute_etf_flow_series(metal, idx)

    feature_pool: Dict[str, pd.Series] = {
        "f_seas": f_seas,
        "f_analog": f_analog,
        "rsi_norm": rsi_norm,
        "ema_trend": ema_trend,
        "macd_norm": macd_norm,
        "atr_ratio_log": atr_ratio_log,
        "dxy_20d": dxy_20d,
        "tips_20d": tips_20d,
        "intermarket": intermarket,
        "etf_flow_20d": etf_flow_20d,
    }

    # ۱۱. شکاف قیمتی COMEX در برابر مرجع جهانی LME — صرفاً برای فلزاتی که در METAL_FEATURES آن را دارند (مس)
    if "comex_lme_spread" in active_features:
        cu_close_ref = closes_all["cu"] if "cu" in closes_all.columns else pd.Series(dtype=float)
        feature_pool["comex_lme_spread"] = compute_comex_lme_spread_series(cu_close_ref, idx)

    X = pd.DataFrame({col: feature_pool[col] for col in active_features}, index=idx)

    # پر کردن امن مقادیر گمشده صرفاً کلان/جریان با ۰ (خنثی) پس از آغاز دوره معتبر تکنیکال
    for col in ("dxy_20d", "tips_20d", "intermarket", "etf_flow_20d", "comex_lme_spread"):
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


def run_walk_forward_logistic(
    X: pd.DataFrame,
    y: pd.Series,
    close: pd.Series,
    min_train_rows: int = 400,
    eval_step: int = HORIZON_DAYS,
    reg_c: float = 0.08,
) -> Dict:
    """
    آموزش Expanding-Window Walk-Forward با رگرسیون لجستیک منظم‌شده L2:
    - در هر گام ارزیابی غیرهم‌پوشان t_i (با فاصله ۱۰ روز معاملاتی):
      1. مدل صرفاً روی نمونه‌هایی آموزش می‌بیند که برچسبشان تا t_i - 10 قطعی شده است.
      2. استانداردسازی (StandardScaler) منحصراً درون پنجره آموزشی انجام می‌شود (صفر Data Leakage).
      3. برای جلوگیری از بیش‌برازش ناشی از هم‌پوشانی ۱۰ روزه، نمونه‌های آموزشی با گام ۵ روزه
         نمونه‌برداری می‌شوند.
      4. Walk-Forward Brier Score، Log-Loss و گیت اعتبارسنجی خودکار دقیقاً روی خروجی مدل نهایی محاسبه می‌شود.
    """
    active_cols = list(X.columns)
    valid_feat_mask = X.notna().all(axis=1)
    X_clean = X[valid_feat_mask].copy()
    y_clean = y.reindex(X_clean.index)
    c_clean = close.reindex(X_clean.index)

    n = len(X_clean)
    if n < min_train_rows + HORIZON_DAYS + 30:
        return {
            "p_up_live": 0.5,
            "brier_score": 0.25,
            "brier_skill": 0.0,
            "log_loss": math.log(2.0),
            "hit_rate": 0.5,
            "n_audit": 0,
            "audit_df": pd.DataFrame(),
            "calibration_df": pd.DataFrame(),
            "feature_weights": {f: 0.0 for f in active_cols},
            "base_rate": 0.5,
            "reliability": _evaluate_signal_reliability(0.25, 0.0, 0),
        }

    X_vals = X_clean.values.astype(float)
    y_vals = y_clean.values.astype(float)
    c_vals = c_clean.values.astype(float)
    dates = X_clean.index

    # آخرین اندیسی که برچسب ۱۰ روز بعدش معلوم شده
    labeled_indices = np.where(~np.isnan(y_vals))[0]
    last_labeled_idx = int(labeled_indices[-1])

    # شروع ارزیابی Walk-Forward: حداقل min_train_rows روز پس از شروع داده و حداکثر ۱۶۰ دوره ۲ هفته‌ای (~۶.۵ سال اخیر)
    first_eval_idx = max(min_train_rows + HORIZON_DAYS, last_labeled_idx - 160 * eval_step)
    eval_indices = list(range(first_eval_idx, last_labeled_idx + 1, eval_step))

    def _fit_predict_prob(train_end_inclusive: int, x_query: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        # نمونه‌های آموزشی با گام ۵ روزه برای کنترل خودهمبستگی و جلوگیری از بیش‌اعتمادی احتمالات
        tr_idxs = np.arange(0, train_end_inclusive + 1, 5)
        tr_idxs = tr_idxs[~np.isnan(y_vals[tr_idxs])]
        if len(tr_idxs) < 40:
            return 0.5, None

        y_tr = y_vals[tr_idxs].astype(int)
        if len(np.unique(y_tr)) < 2:
            return float(np.mean(y_tr)), None

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=reg_c,
                        solver="lbfgs",
                        max_iter=500,
                    ),
                ),
            ]
        )
        pipe.fit(X_vals[tr_idxs], y_tr)
        prob = float(pipe.predict_proba(x_query.reshape(1, -1))[0, 1])
        # جلوگیری از مقادیر حدی ریاضی ۰ و ۱ برای ثبات Log-Loss
        prob = max(0.05, min(0.95, prob))
        coefs = pipe.named_steps["clf"].coef_[0].astype(float)
        return prob, coefs

    audit_rows: List[Dict] = []
    cum_sq_err = 0.0

    for idx_eval in eval_indices:
        # کلیدی‌ترین خط ضد Data Leakage: فقط داده‌هایی که برچسب ۱۰ روزه آن‌ها تا قبل از idx_eval تحقق یافته
        train_end = idx_eval - HORIZON_DAYS
        if train_end < 60:
            continue
        p_hat, _ = _fit_predict_prob(train_end, X_vals[idx_eval])
        y_true = float(y_vals[idx_eval])
        sq_err = (p_hat - y_true) ** 2
        cum_sq_err += sq_err
        count_so_far = len(audit_rows) + 1

        fwd_idx = min(n - 1, idx_eval + HORIZON_DAYS)
        fwd_ret_pct = (c_vals[fwd_idx] / c_vals[idx_eval] - 1.0) * 100.0

        audit_rows.append(
            {
                "date": dates[idx_eval],
                "jalali": date_to_jalali_str(dates[idx_eval].date()),
                "close": float(c_vals[idx_eval]),
                "fwd_ret_pct": float(fwd_ret_pct),
                "p_pred": p_hat,
                "y_true": int(y_true),
                "brier_i": sq_err,
                "cum_brier": cum_sq_err / count_so_far,
                "hit": int((p_hat >= 0.5) == (y_true >= 0.5)),
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    if not audit_df.empty:
        brier_score = float(audit_df["brier_i"].mean())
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
    else:
        brier_score = 0.25
        log_loss = math.log(2.0)
        hit_rate = 0.5
        base_rate = 0.5
        brier_skill = 0.0
        calibration_df = pd.DataFrame()

    # برازش مدل نهایی روی تمام تاریخچه برچسب‌دار تا last_labeled_idx و پیش‌بینی برای آخرین روز (امروز)
    p_up_live, final_coefs = _fit_predict_prob(last_labeled_idx, X_vals[-1])
    if final_coefs is None:
        feature_weights = {f: 0.0 for f in active_cols}
    else:
        feature_weights = {f: float(w) for f, w in zip(active_cols, final_coefs)}

    n_audit = int(len(audit_df))
    reliability = _evaluate_signal_reliability(brier_score, brier_skill, n_audit)

    return {
        "p_up_live": p_up_live,
        "brier_score": brier_score,
        "brier_skill": brier_skill,
        "log_loss": log_loss,
        "hit_rate": hit_rate,
        "n_audit": n_audit,
        "audit_df": audit_df,
        "calibration_df": calibration_df,
        "feature_weights": feature_weights,
        "base_rate": base_rate,
        "reliability": reliability,
    }


# ==============================================================================
# 6. رژیم کلان، چندک‌های دم ضخیم تجربی، سناریوها، مخروط اطمینان و جمع‌بندی اجرایی
# ==============================================================================
def compute_empirical_tail_multipliers(ind_df: pd.DataFrame) -> Dict[str, float]:
    """
    محاسبه ضرایب نامتقارن دم ضخیم تجربی (Empirical Fat-Tail Multipliers) روی بازده‌های ۱۰ روزه
    استانداردشده تاریخی همان فلز:
      z_10d = log(Close_{t+10} / Close_t) / (vol20_t * sqrt(10))
    - حذف NaN و برش پرت‌های غیرعادی خارج از بازه [-8, 8]
    - کف ایمنی ریسک برابر ضرایب نرمال (1.00 و 1.96) و سقف معقول (2.2 و 3.6)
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

    # منطق اقتصادی شفاف تشخیص رژیم کلان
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
) -> Dict:
    """
    محاسبه منسجم:
    - ۳ سناریوی Bull / Base / Bear (مجموع دقیقاً ۱۰۰٪، هم‌ساز با توزیع احتمال مدل)
    - مخروط اطمینان دم ضخیم تجربی (Empirical Fat-Tail Cone) ۶۸٪ و ۹۵٪ برای ۱۰ روز معاملاتی آینده
    - سطوح حمایت و مقاومت ساختاری
    - سطح ابطال تحلیل (Invalidation Level)
    """
    atr14 = float(ind_df["atr14"].dropna().iloc[-1]) if ind_df["atr14"].notna().any() else ref_price * 0.012
    vol20 = float(ind_df["vol20"].dropna().iloc[-1]) if ind_df["vol20"].notna().any() else 0.01

    # برآوردگر مقاوم نوسان روزانه: ترکیب انحراف معیار ۲۰ روزه و نوسان ضمنی ATR14
    sigma_atr = atr14 / (1.253314 * max(ref_price, 1e-6))
    sigma_d = max(0.003, min(0.06, 0.5 * vol20 + 0.5 * sigma_atr))
    sigma_10d = sigma_d * math.sqrt(HORIZON_DAYS)

    # دریفت ۱۰ روزه هم‌ساز با احتمال کالیبره‌شده مدل: P(R_10 > 0) = Φ(μ_10 / σ_10) = p_up
    z_p = norm_ppf(p_up)
    mu_10d = z_p * sigma_10d

    # تعریف باند خنثی (Base) معادل ±0.35 * σ_10d برای تفکیک ۳ سناریو
    band = 0.35
    p_bull_raw = norm_cdf(z_p - band)
    p_bear_raw = norm_cdf(-band - z_p)
    p_base_raw = max(0.0, 1.0 - p_bull_raw - p_bear_raw)

    # گرد کردن دقیق به‌طوری که مجموع حتماً ۱۰۰ باشد
    bull_pct = int(round(p_bull_raw * 100.0))
    bear_pct = int(round(p_bear_raw * 100.0))
    base_pct = 100 - bull_pct - bear_pct
    if base_pct < 0:
        if bull_pct >= bear_pct:
            bull_pct += base_pct
        else:
            bear_pct += base_pct
        base_pct = 0

    # اهداف قیمتی هر سناریو در پایان ۱۰ روز معاملاتی
    base_low = ref_price * math.exp(-band * sigma_10d)
    base_high = ref_price * math.exp(+band * sigma_10d)
    bull_target = ref_price * math.exp(max(0.85, z_p + 0.75) * sigma_10d)
    bear_target = ref_price * math.exp(min(-0.85, z_p - 0.75) * sigma_10d)

    # ضرایب نامتقارن دم ضخیم تجربی (Empirical Fat-Tail)
    mults = tail_multipliers if tail_multipliers is not None else compute_empirical_tail_multipliers(ind_df)
    k68_lo = float(mults.get("k68_lo", 1.00))
    k68_hi = float(mults.get("k68_hi", 1.00))
    k95_lo = float(mults.get("k95_lo", 1.96))
    k95_hi = float(mults.get("k95_hi", 1.96))

    # مخروط اطمینان دم ضخیم برای گام‌های h = 0..10 روز معاملاتی
    last_ts = ind_df.index[-1]
    future_dates = pd.bdate_range(start=last_ts + timedelta(days=1), periods=HORIZON_DAYS)
    cone_dates = [last_ts.date()] + [d.date() for d in future_dates]

    mid_line, c68_lo, c68_hi, c95_lo, c95_hi = [], [], [], [], []
    for h in range(0, HORIZON_DAYS + 1):
        drift_h = mu_10d * (h / float(HORIZON_DAYS))
        sd_h = sigma_d * math.sqrt(h)
        mid_line.append(ref_price * math.exp(drift_h))
        c68_lo.append(ref_price * math.exp(drift_h - k68_lo * sd_h))
        c68_hi.append(ref_price * math.exp(drift_h + k68_hi * sd_h))
        c95_lo.append(ref_price * math.exp(drift_h - k95_lo * sd_h))
        c95_hi.append(ref_price * math.exp(drift_h + k95_hi * sd_h))

    # سطوح کلیدی حمایت و مقاومت از پیوت‌های ۲۰ و ۵۰ روزه و EMA20/50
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

    # سطح ابطال تحلیل (Invalidation Level) بر پایه جهت غالب مدل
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
        "expected_ret_10d_pct": (math.exp(mu_10d) - 1.0) * 100.0,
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
            "end_95": (c95_lo[-1], c95_hi[-1]),
            "is_fat_tail": True,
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
) -> Dict:
    """
    تولید «جمع‌بندی اجرایی ۳ خطی» (Executive Verdict) شفاف و تخصصی به زبان فارسی:
    - خط ۱: جهت غالب مدل + درصد احتمال + وضعیت اعتبار آماری Brier Score (با هشدار صریح در اعتبار پایین)
    - خط ۲: تطابق یا تضاد سیگنال مدل با رژیم کلان فعلی و وضعیت همگرایی فصلی ۱۵ ساله / الگوهای ۱۴۰۰
    - خط ۳: توصیه عملیاتی مدیریت ریسک شامل سطح ابطال دقیق و یادآوری انتخاب ابزار کم‌اصطکاک بورسی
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

    # --- خط ۱: جهت غالب مدل + احتمال + وضعیت اعتبار آماری ---
    if bias_code == "bull":
        dir_phrase = f"جهت غالب مدل برای {metal_name} در افق ۱۰ روز معاملاتی «صعودی» با احتمال صعود {p_up_pct:.1f}٪ است"
    elif bias_code == "bear":
        dir_phrase = f"جهت غالب مدل برای {metal_name} در افق ۱۰ روز معاملاتی «نزولی» با احتمال افت {p_down_pct:.1f}٪ (صعود {p_up_pct:.1f}٪) است"
    else:
        dir_phrase = f"جهت غالب مدل برای {metal_name} در افق ۱۰ روز معاملاتی «خنثی/نوسانی» با احتمال صعود {p_up_pct:.1f}٪ است"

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

    # --- خط ۲: تطابق/تضاد با رژیم کلان + همگرایی فصلی ۱۵ ساله و الگوهای ۱۴۰۰ ---
    macro_code = str(macro_regime.get("code", "neutral"))
    macro_label = str(macro_regime.get("label", "رژیم کلان متعادل / انتقالی"))

    # تعیین اثر بنیادی رژیم کلان بر هر فلز (+1 حمایتی، -1 فشاری، 0 خنثی)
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
        macro_relation = f"در تعادل با رژیم کلان «{macro_label}» قرار دارد"
    elif model_dir == macro_dir:
        macro_relation = f"با رژیم کلان «{macro_label}» هم‌راستا و دارای تأیید بنیادی است"
    else:
        macro_relation = f"در تضاد با رژیم کلان «{macro_label}» قرار گرفته که ریسک نوسان خلاف جهت را بالا می‌برد"

    seas_wr = float(seasonality.get("win_rate_pct", 50.0))
    seas_n = int(seasonality.get("n_years", 0))
    analog_p = float(analogs.get("kernel_prob_up", 0.5)) * 100.0
    analog_n = int(analogs.get("n_candidates", 0))

    seas_dir = 1 if seas_wr >= 55.0 else (-1 if seas_wr <= 45.0 else 0)
    analog_dir = 1 if analog_p >= 55.0 else (-1 if analog_p <= 45.0 else 0)

    if model_dir != 0 and seas_dir == model_dir and analog_dir == model_dir:
        conv_text = "هر دو لایه فصلی ۱۵ ساله و الگوهای دوره مدرن ۱۴۰۰ با مدل همگرا هستند"
    elif model_dir != 0 and (seas_dir == -model_dir and analog_dir == -model_dir):
        conv_text = "لایه فصلی ۱۵ ساله و الگوهای ۱۴۰۰ هر دو نسبت به مدل واگرا هستند"
    elif seas_dir == analog_dir and seas_dir != 0:
        conv_text = "لایه فصلی ۱۵ ساله و الگوهای ۱۴۰۰ با یکدیگر هم‌جهت اما نسبت به مدل محتاط‌ترند"
    else:
        conv_text = "میان حافظه فصلی ۱۵ ساله و الگوهای ۱۴۰۰ همگرایی کامل دیده نمی‌شود"

    line_2 = (
        f"سیگنال مدل {macro_relation}؛ از منظر حافظه بازار نیز {conv_text} "
        f"(نرخ برد فصلی {seas_wr:.0f}٪ در {seas_n} سال، کرنل الگوهای ۱۴۰۰ معادل {analog_p:.0f}٪ روی {analog_n} پنجره)."
    )

    # --- خط ۳: توصیه عملیاتی مدیریت ریسک + سطح ابطال دقیق + ابزار کم‌اصطکاک بورسی ---
    levels = projection.get("levels", {})
    inv_level = float(levels.get("invalidation", 0.0))
    inv_str = _format_level_price(inv_level, metal)

    if bias_code == "bull":
        inv_action = f"بسته شدن روزانه زیر سطح ابطال {inv_str} سناریوی صعودی را باطل کرده و خروج/تعدیل ریسک را الزامی می‌کند"
    elif bias_code == "bear":
        inv_action = f"بسته شدن روزانه بالای سطح ابطال {inv_str} سناریوی نزولی را باطل کرده و مستلزم بازنگری فوری موقعیت است"
    else:
        inv_action = f"به‌دلیل وضعیت خنثی، سطح {inv_str} را به‌عنوان مرجع کنترل ریسک در نظر بگیرید و از حجم‌گذاری تهاجمی پرهیز کنید"

    sizing_note = "با حجم محافظه‌کارانه (به دلیل اعتبار پایین مدل) عمل کنید و " if tier == "low" else ""
    line_3 = (
        f"مدیریت ریسک عملیاتی: {sizing_note}{inv_action}؛ "
        f"همچنین برای افق کوتاه‌مدت ۲ هفته‌ای، به‌جای معامله فیزیکی پرهزینه (با شکاف خریدوفروش و اجرت)، "
        f"از ابزارهای کم‌اصطکاک بورسی (صندوق‌های کالایی، گواهی سپرده یا مشتقات نقدشونده) استفاده کنید."
    )

    # --- تیتر و رنگ قالب جمع‌بندی ---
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
# 7. پایپ‌لاین دو مرحله‌ای کش (Daily Core + Live Quote Projection) و Wrapper سازگار
# ==============================================================================
def compute_daily_quant_core(metal: str, master_data: Dict) -> Dict:
    """
    مرحله ۱ (سنگین و قابل کش روزانه در app.py — بدون هیچ وابستگی به quotes زنده):
    - محاسبه اندیکاتورهای واقعی OHLCV
    - ساخت ماتریس ویژگی‌های اختصاصی فلز (METAL_FEATURES[metal])
    - ماژول ۱: موتور فصلی ۱۵ ساله + Wilson 95% CI
    - ماژول ۲: موتور تطبیق الگوی ۱۴۰۰ تا T-15 + ۴ دوره غیرهم‌پوشان
    - ماژول ۳: رگرسیون لجستیک منظم‌شده L2 + Walk-Forward Brier Score + گیت اعتبارسنجی
    - استخراج ضرایب دم ضخیم تجربی (Empirical Fat-Tail Multipliers)
    """
    meta = METALS_META[metal]
    ohlcv_df = master_data["ohlcv"][metal]

    if ohlcv_df.empty or len(ohlcv_df) < 120:
        return {"error": f"داده کافی برای تحلیل {meta['short']} در دسترس نیست.", "m": metal, "meta": meta}

    # ساخت ماتریس ویژگی‌های اختصاصی فلز و اندیکاتورها
    X, y, ind_df = build_feature_matrix(metal, master_data)
    ref_date = ind_df.index[-1].date()
    daily_close = float(ind_df["Close"].iloc[-1])

    # ماژول ۱: فصلی ۱۵ ساله
    seasonality = compute_seasonality_15y(ind_df["Close"], ref_date, lookback_years=SEASONALITY_YEARS)

    # ماژول ۲: تطبیق الگوی ۱۴۰۰ تا T-15
    analogs = find_analog_patterns(ind_df, start_date=MODERN_START_DATE, embargo_days=ANALOG_EMBARGO_DAYS, top_k=4)

    # ماژول ۳: رگرسیون لجستیک منظم‌شده L2 + Walk-Forward Brier Score + گیت اعتبارسنجی
    wf_model = run_walk_forward_logistic(X, y, ind_df["Close"])

    # ضرایب دم ضخیم تجربی برای مخروط اطمینان
    tail_multipliers = compute_empirical_tail_multipliers(ind_df)

    # پنجره ۲ هفته اخیر (۱۱ کندل = ۱۰ روز معاملاتی بازده)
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
    }

    active_cols = list(X.columns)
    feature_snapshot = {k: float(X[k].iloc[-1]) for k in active_cols}

    return {
        "m": metal,
        "meta": meta,
        "ref_date": ref_date,
        "daily_close": daily_close,
        "ind_df": ind_df,
        "past_2w_df": past_2w_df,
        "past_2w_ret": past_2w_ret,
        "indicators": latest_ind,
        "seasonality": seasonality,
        "analogs": analogs,
        "model": wf_model,
        "tail_multipliers": tail_multipliers,
        "n_trading_days": int(len(ind_df)),
        "active_features": active_cols,
        "feature_snapshot": feature_snapshot,
    }


def attach_live_quote_projection(core_res: Dict, master_data: Dict, quotes: Dict) -> Dict:
    """
    مرحله ۲ (فوق‌سبک برای به‌روزرسانی لحظه‌ای قیمت روی خروجی کش‌شده compute_daily_quant_core):
    - طبقه‌بندی رژیم کلان با نرخ‌های لحظه‌ای
    - محاسبه سناریوها، مخروط اطمینان دم ضخیم و سطوح ابطال با ref_price زنده
    - تولید جمع‌بندی اجرایی ۳ خطی (executive_verdict)
    - بازگرداندن ساختار کامل و سازگار res بدون تغییر دادن (mutate نکردن) دیکشنری کش‌شده core_res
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

    quote = quotes.get(metal, {})
    live_px = float(quote.get("price", 0.0)) if quote else 0.0
    ref_price = live_px if live_px > 0.0 else float(core_res["daily_close"])

    # رژیم کلان فعلی با قیمت‌های زنده
    macro_regime = classify_macro_regime(master_data, quotes)

    # سناریوها، مخروط اطمینان دم ضخیم و سطوح کلیدی روی ref_price لحظه‌ای
    projection = compute_scenarios_cone_and_levels(
        ref_price=ref_price,
        ind_df=ind_df,
        p_up=wf_model["p_up_live"],
        tail_multipliers=tail_multipliers,
    )

    # جمع‌بندی اجرایی ۳ خطی
    executive_verdict = build_executive_verdict(
        metal=metal,
        wf_model=wf_model,
        projection=projection,
        macro_regime=macro_regime,
        seasonality=seasonality,
        analogs=analogs,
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
        "seasonality": seasonality,
        "analogs": analogs,
        "model": wf_model,
        "macro_regime": macro_regime,
        "projection": projection,
        "executive_verdict": executive_verdict,
        "n_trading_days": core_res["n_trading_days"],
        "active_features": core_res["active_features"],
        "feature_snapshot": core_res["feature_snapshot"],
    }


def analyze_metal_quant(metal: str, master_data: Dict, quotes: Dict) -> Dict:
    """
    Wrapper سازگار با نسخه‌های قبلی: اجرای مرحله‌ای هسته کمی روزانه و اتصال قیمت لحظه‌ای.
    """
    core_res = compute_daily_quant_core(metal, master_data)
    return attach_live_quote_projection(core_res, master_data, quotes)
