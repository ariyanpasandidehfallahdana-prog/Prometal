"""
MetalsPro Quant v10 — Decision Engine
=====================================
تبدیل خروجی‌های ریاضی و آماری `quant_engine` به تصمیم معاملاتی ساده،
منضبط، قابل اجرا و مجهز به مدیریت ریسک (گیت چهارقفله، رتبه‌بندی فرصت‌های روز
و ماشین‌حساب حجم معامله بر مبنای سطح ابطال).

توابع اصلی:
    1. evaluate_4_gates
    2. rank_today_opportunities
    3. calculate_position_size
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

try:
    from meta_supervisor import evaluate_meta_supervisor
except Exception:
    evaluate_meta_supervisor = None


# =============================================================================
# ثابت‌ها و پیکربندی مرجع بازار فلزات و ابزارهای بورسی ایران
# =============================================================================

DEFAULT_ETF_COSTS_PCT: Dict[str, float] = {
    "xau": 0.24,  # طلا: صندوق‌های طلای بورسی
    "xag": 0.48,  # نقره: گواهی سپرده شمش نقره / صندوق نقره
    "cu": 0.55,   # مس: گواهی سپرده کاتد مس / نمادهای پیشرو مس
}

METAL_ALIASES: Dict[str, str] = {
    "xau": "xau",
    "xauusd": "xau",
    "gold": "xau",
    "gc": "xau",
    "طلا": "xau",
    "xag": "xag",
    "xagusd": "xag",
    "silver": "xag",
    "si": "xag",
    "نقره": "xag",
    "cu": "cu",
    "copper": "cu",
    "hg": "cu",
    "مس": "cu",
}

METAL_NAMES_FA: Dict[str, str] = {
    "xau": "طلا (XAU)",
    "xag": "نقره (XAG)",
    "cu": "مس (CU)",
}

RECOMMENDED_INSTRUMENTS_FA: Dict[str, str] = {
    "xau": "صندوق‌های طلای بورسی (مانند عیار، طلا، کهربا یا مثقال) با هزینه رفت‌وبرگشت حدود 0.24٪",
    "xag": "گواهی سپرده شمش نقره در بورس کالا (یا صندوق نقره) با هزینه رفت‌وبرگشت حدود 0.48٪",
    "cu": "گواهی سپرده کاتد مس بورس کالا (یا سهام پیشرو مس مانند فملی) با هزینه اصطکاک حدود 0.55٪",
}

ACTION_META: Dict[str, Dict[str, str]] = {
    "buy": {
        "action_label_fa": "🟢 ورود پله‌ای (دارای مزیت)",
        "badge_color": "#10b981",
    },
    "caution_bear": {
        "action_label_fa": "🔴 فشار نزولی / پرریسک",
        "badge_color": "#ef4444",
    },
    "wait": {
        "action_label_fa": "🟡 صبر / بدون مزیت آماری",
        "badge_color": "#f59e0b",
    },
}

# آستانه‌های گیت چهارقفله
MIN_BRIER_SKILL: float = 0.0
MIN_PROFIT_FACTOR: float = 1.10
MIN_AUDIT_SAMPLES: int = 30
BULL_PROB_THRESHOLD: float = 0.58
BEAR_PROB_THRESHOLD: float = 0.42
COST_EDGE_MULTIPLIER: float = 2.5
MIN_REWARD_RISK_BUY: float = 1.20

# آستانه‌های هشدار فاصله حد ضرر (درصد)
TIGHT_STOP_WARN_PCT: float = 1.0
WIDE_STOP_WARN_PCT: float = 15.0
HIGH_TRADE_RISK_WARN_PCT: float = 3.0


# =============================================================================
# توابع کمکی استخراج امن و نرمال‌سازی داده‌ها
# =============================================================================

def _normalize_metal_key(metal: Optional[str]) -> str:
    """نرمال‌سازی نام یا نماد فلز به یکی از کلیدهای استاندارد xau / xag / cu."""
    if not metal:
        return ""
    cleaned = str(metal).strip().lower().replace("/", "").replace("-", "").replace("_", "")
    return METAL_ALIASES.get(cleaned, cleaned)


def _get_nested(data: Dict[str, Any], *paths: str, default: Any = None) -> Any:
    """استخراج امن مقدار از دیکشنری تخت یا تو در تو (با مسیرهای نقطه‌ای)."""
    if not isinstance(data, dict):
        return default
    for path in paths:
        cur: Any = data
        found = True
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur and cur[part] is not None:
                cur = cur[part]
            else:
                found = False
                break
        if found:
            return cur
    return default


def _to_float(value: Any, default: float = 0.0) -> float:
    """تبدیل ایمن به float؛ در صورت NaN یا مقدار نامعتبر، مقدار پیش‌فرض برمی‌گرداند."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return default
        return num
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    """تبدیل ایمن به int."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return default
        return int(round(num))
    except (TypeError, ValueError):
        return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _normalize_probability(raw_p: Any, default: float = 0.50) -> float:
    """نرمال‌سازی احتمال به بازه [0, 1] (پشتیبانی از هر دو فرمت 0.62 و 62.0)."""
    p = _to_float(raw_p, default=default)
    if p > 1.0 and p <= 100.0:
        p = p / 100.0
    return _clamp(p, 0.0, 1.0)


def _interpret_directional_signal(
    raw_value: Any,
    metal_key: str = "",
    kind: str = "trend",
) -> Tuple[int, int, str]:
    """
    تبدیل وضعیت روند هفتگی (wk_trend) یا رژیم کلان (macro_regime) به بردار جهت.

    خروجی:
        (direction, strength, label_fa)
        direction: +1 (صعودی/حمایتی)، -1 (نزولی/مخالف)، 0 (خنثی/نامشخص)
        strength: 1 (عادی) یا 2 (شدید)
        label_fa: برچسب خوانای فارسی
    """
    if raw_value is None:
        return 0, 1, "نامشخص / خنثی"

    # حالت عددی
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        val = _to_float(raw_value, 0.0)
        if val > 0.02:
            strength = 2 if val >= 1.5 else 1
            return 1, strength, "صعودی قوی" if strength == 2 else "صعودی"
        if val < -0.02:
            strength = 2 if val <= -1.5 else 1
            return -1, strength, "نزولی شدید" if strength == 2 else "نزولی"
        return 0, 1, "خنثی / رنج"

    # حالت متنی
    text = str(raw_value).strip().lower()
    if not text:
        return 0, 1, "نامشخص / خنثی"

    strong_bull_tokens = (
        "strong_up", "strong_bull", "strong_bullish", "surge", "breakout",
        "very_supportive", "strong_tailwind", "صعودی قوی", "حمایت قوی",
    )
    strong_bear_tokens = (
        "strong_down", "strong_bear", "strong_bearish", "crash", "breakdown",
        "severe_headwind", "hostile", "crisis_selloff", "نزولی شدید", "فشار شدید",
    )
    bull_tokens = (
        "up", "bull", "bullish", "uptrend", "positive", "supportive", "favorable",
        "tailwind", "expansion", "reflation", "dovish", "risk_on", "risk-on",
        "easing", "accumulation", "صعودی", "مثبت", "حمایتی", "انبساطی",
    )
    bear_tokens = (
        "down", "bear", "bearish", "downtrend", "negative", "unfavorable",
        "headwind", "contraction", "deflation", "hawkish", "risk_off", "risk-off",
        "tightening", "distribution", "recession", "نزولی", "منفی", "انقباضی", "مخالف",
    )
    neutral_tokens = (
        "neutral", "sideways", "flat", "range", "ranging", "mixed", "choppy",
        "transition", "balanced", "unknown", "خنثی", "رنج", "متعادل", "نامشخص",
    )

    # نگاشت دقیق کدهای رژیم کلان quant_engine بر اساس منطق اقتصادی هر فلز
    if kind == "macro":
        if text == "reflation":
            return 1, 1, "تسهیل مالی / افت نرخ واقعی (حمایتی)"
        if text == "tightening":
            return -1, 1, "انقباض پولی / دلار و بهره بالا (فشاری)"
        if text == "industrial_expansion":
            if metal_key in ("cu", "xag"):
                return 1, 1, "رونق چرخه صنعتی (حمایتی)"
            return 0, 1, "رونق چرخه صنعتی (خنثی برای طلا)"
        if text == "risk_off":
            if metal_key == "xau":
                return 1, 1, "ریسک‌گریزی / تقاضای پناهگاه امن (حمایتی برای طلا)"
            if metal_key == "cu":
                return -1, 1, "ریسک‌گریزی (فشار بر مس صنعتی)"
            return 0, 1, "ریسک‌گریزی (متعادل برای نقره)"
        if text == "neutral":
            return 0, 1, "رژیم کلان متعادل / انتقالی"
        if metal_key == "xau" and "stagflation" in text:
            return 1, 1, "رکود تورمی (حمایتی برای طلا)"
        if metal_key == "cu" and "stagflation" in text:
            return -1, 1, "رکود تورمی (فشار بر مس)"

    if any(tok in text for tok in strong_bull_tokens):
        return 1, 2, "صعودی / حمایتی قوی"
    if any(tok in text for tok in strong_bear_tokens):
        return -1, 2, "نزولی / مخالف شدید"
    if any(tok in text for tok in neutral_tokens):
        return 0, 1, "خنثی / متعادل"
    if any(tok in text for tok in bull_tokens):
        return 1, 1, "صعودی" if kind == "trend" else "حمایتی"
    if any(tok in text for tok in bear_tokens):
        return -1, 1, "نزولی" if kind == "trend" else "مخالف / فشار کلان"

    return 0, 1, f"خنثی ({raw_value})"


def _get_recommended_instrument(metal_key: str, best_etf_cost_pct: float) -> str:
    """برگرداندن بهترین ابزار کم‌اصطکاک بازار ایران برای فلز هدف."""
    if metal_key in RECOMMENDED_INSTRUMENTS_FA:
        return RECOMMENDED_INSTRUMENTS_FA[metal_key]
    return f"ابزار بورسی کم‌کارمزد متناظر (هزینه رفت‌وبرگشت حدود {best_etf_cost_pct:.2f}٪)"


def _build_one_line_reason_fa(
    action_code: str,
    g1_passed: bool,
    g2_passed: bool,
    g3_passed: bool,
    g4_passed: bool,
    direction: str,
    expected_ret_10d_pct: float,
    min_required_ret_pct: float,
    reward_risk_ratio: float,
) -> str:
    """تولید جمله تک‌خطی ملموس، ساده و عاری از اصطلاحات آکادمیک برای توضیح حکم نهایی."""
    if action_code == "buy":
        return (
            "احتمال رشد قیمت بالاست، روند بازار هم‌جهت است و سود مورد انتظار به‌مراتب بیش از "
            "هزینه معامله و ریسک آن برآورد می‌شود؛ شرایط برای ورود پله‌ای مهیاست."
        )

    if action_code == "caution_bear":
        return (
            "احتمال افت قیمت بالاست و روند و فضای کلی بازار نیز فشار فروش را تأیید می‌کنند؛ "
            "زمان مناسبی برای خرید جدید نیست و باید محتاط بود."
        )

    # حالت صبر (wait): بیان مهم‌ترین دلیل بازدارنده به زبان ساده
    if not g1_passed:
        return (
            "سابقه دقت و سودآوری این مدل در گذشته هنوز به حد اطمینان نرسیده است؛ "
            "تا تثبیت اعتبار نتایج، دست نگه داشتن امن‌تر است."
        )
    if not g2_passed:
        return (
            "جهت حرکت بازار هنوز روشن نیست و شانس صعود و نزول نزدیک به هم است؛ "
            "صبر تا مشخص شدن برتری یکی از طرفین بهترین کار است."
        )
    if not g3_passed:
        if direction == "bull":
            return (
                "هرچند مدل احتمال رشد می‌دهد، اما روند هفتگی یا فضای کلی بازار در خلاف جهت آن است؛ "
                "ورود خلاف جریان ریسک غیرضروری دارد."
            )
        return (
            "نشانه‌های فشار نزولی با روند کلی و فضای بازار هم‌خوانی کامل ندارد؛ "
            "بهتر است پیش از تصمیم‌گیری، جهت بازار شفاف‌تر شود."
        )
    if not g4_passed:
        if direction == "bull":
            if expected_ret_10d_pct <= min_required_ret_pct:
                return (
                    "سود مورد انتظار این حرکت در مقایسه با کارمزد خرید و فروش چندان جذاب نیست؛ "
                    "ارزش درگیر کردن سرمایه را ندارد."
                )
            if reward_risk_ratio < MIN_REWARD_RISK_BUY:
                return (
                    "نسبت سود احتمالی به زیان احتمالی در این قیمت‌ها به‌صرفه نیست؛ "
                    "بهتر است منتظر نقطه ورود کم‌ریسک‌تر بمانید."
                )
        return (
            "اندازه حرکت پیش‌بینی‌شده نسبت به هزینه معامله و ریسک بازار توجیه کافی ندارد؛ "
            "صبر و حفظ نقدینگی منطقی‌تر است."
        )

    return "در حال حاضر برتری روشنی برای معامله وجود ندارد؛ صبر و حفظ نقدینگی بهترین انتخاب است."


def _compute_opportunity_score(
    action_code: str,
    brier_skill: float,
    profit_factor: float,
    n_audit: int,
    p_up: float,
    alignment_score: int,
    expected_ret_10d_pct: float,
    best_etf_cost_pct: float,
    reward_risk_ratio: float,
    g1_passed: bool,
    g3_passed: bool,
) -> float:
    """
    محاسبه امتیاز کیفیت فرصت خرید از 0 تا 100 برای رتبه‌بندی شفاف فلزات.
    ساختار امتیازدهی تضمین می‌کند:
      - وضعیت buy همیشه بالاتر از wait قرار می‌گیرد (65 تا 100).
      - وضعیت wait حداکثر 62 امتیاز می‌گیرد.
      - وضعیت caution_bear حداکثر 25 امتیاز می‌گیرد (چون فرصت خرید نیست و پرریسک است).
    """
    # 1) امتیاز اعتبار آماری و اقتصادی (حداکثر 25)
    bss_pts = _clamp(brier_skill / 0.12, 0.0, 1.0) * 10.0
    pf_pts = _clamp((profit_factor - 1.0) / 0.70, 0.0, 1.0) * 10.0
    n_pts = _clamp(n_audit / 80.0, 0.0, 1.0) * 5.0
    s_g1 = bss_pts + pf_pts + n_pts
    if not g1_passed:
        s_g1 = min(s_g1, 10.0)

    # 2) امتیاز قاطعیت احتمال برای فرصت صعودی (حداکثر 25)
    if p_up >= 0.50:
        s_g2 = 5.0 + _clamp((p_up - 0.50) / 0.25, 0.0, 1.0) * 20.0
    else:
        s_g2 = _clamp((p_up - 0.30) / 0.20, 0.0, 1.0) * 5.0

    # 3) امتیاز همگرایی ساختاری برای سناریوی صعودی (حداکثر 20)
    if p_up >= 0.50:
        # alignment_score در بازه [-4, +4]، معمولاً [-2, +2]
        s_g3 = _clamp((alignment_score + 2.0) / 4.0, 0.0, 1.0) * 20.0
        if not g3_passed:
            s_g3 = min(s_g3, 5.0)
    else:
        s_g3 = 3.0 if not g3_passed else 0.0

    # 4) امتیاز توجیه اقتصادی و ریسک/ریوارد (حداکثر 30)
    denom_cost = max(best_etf_cost_pct, 0.05)
    edge_multiple = expected_ret_10d_pct / denom_cost
    ret_pts = _clamp(edge_multiple / 7.5, 0.0, 1.0) * 15.0
    rr_pts = _clamp((reward_risk_ratio - 0.5) / 2.0, 0.0, 1.0) * 15.0
    s_g4 = ret_pts + rr_pts

    raw_score = s_g1 + s_g2 + s_g3 + s_g4

    if action_code == "buy":
        final_score = _clamp(max(65.0, raw_score), 65.0, 100.0)
    elif action_code == "caution_bear":
        final_score = _clamp(min(25.0, raw_score * 0.45), 0.0, 25.0)
    else:
        final_score = _clamp(min(62.0, raw_score), 0.0, 62.0)

    return round(final_score, 1)


# =============================================================================
# تابع اصلی ۱: گیت چهارقفله اقدام / صبر
# =============================================================================

def evaluate_4_gates(
    res: Dict[str, Any],
    best_etf_cost_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """
    ارزیابی خروجی یک فلز از `quant_engine` با سیستم گیت چهارقفله اقدام / صبر.

    پارامترها:
        res: دیکشنری خروجی یک فلز از quant_engine.
        best_etf_cost_pct: هزینه رفت‌وبرگشت ابزار بورسی مرجع (درصد).
            مقادیر مرجع: طلا 0.24، نقره 0.48، مس 0.55. در صورت None بودن،
            به‌طور خودکار از نام فلز داخل `res` استخراج می‌شود.

    خروجی:
        دیکشنری شامل:
            - action_code: "buy" | "caution_bear" | "wait"
            - action_label_fa: برچسب فارسی تصمیم
            - badge_color: کد رنگ Hex
            - score_0_100: امتیاز کیفیت فرصت از 0 تا 100
            - gates: لیست 4 دیکشنری (title, passed, detail_fa)
            - one_line_reason_fa: دلیل تک‌خطی ساده و غیرآکادمیک
            - recommended_instrument_fa: بهترین ابزار کم‌اصطکاک بازار ایران
    """
    res = res if isinstance(res, dict) else {}

    # شناسایی فلز و هزینه اصطکاک مرجع (سازگار با خروجی quant_engine v10)
    raw_metal = _get_nested(res, "m", "metal", "symbol", "asset", "code", "ticker", "meta.short", default="")
    metal_key = _normalize_metal_key(raw_metal)

    if best_etf_cost_pct is None:
        etf_cost = _to_float(
            _get_nested(res, "best_etf_cost_pct", "etf_cost_pct"),
            default=DEFAULT_ETF_COSTS_PCT.get(metal_key, 0.50),
        )
    else:
        etf_cost = max(0.0, _to_float(best_etf_cost_pct, 0.50))

    # استخراج متغیرهای کلیدی (پشتیبانی کامل از ساختار quant_engine v10 + ساختار تخت)
    brier_skill = _to_float(
        _get_nested(
            res,
            "model.brier_skill",
            "model.reliability.brier_skill",
            "brier_skill",
            "bss",
            "audit.brier_skill",
            "backtest.brier_skill",
        ),
        default=0.0,
    )
    profit_factor = _to_float(
        _get_nested(
            res,
            "model.profit_factor",
            "model.backtest.profit_factor",
            "profit_factor",
            "pf",
            "audit.profit_factor",
            "backtest.profit_factor",
        ),
        default=0.0,
    )
    n_audit = _to_int(
        _get_nested(
            res,
            "model.n_audit",
            "model.reliability.n_audit",
            "n_audit",
            "n_samples",
            "audit.n_audit",
            "audit.n",
            "backtest.n_trades",
        ),
        default=0,
    )
    p_up = _normalize_probability(
        _get_nested(
            res,
            "projection.p_up_effective",
            "fundamental_overlay.p_up_fused",
            "model.p_up_live",
            "p_up",
            "prob_up",
            "probability_up",
            "forecast.p_up",
            "signal.p_up",
        ),
        default=0.50,
    )
    wk_trend_raw = _get_nested(
        res,
        "indicators.wk_trend",
        "feature_snapshot.wk_trend",
        "technical_regime.metrics.wk_trend",
        "wk_trend",
        "weekly_trend",
        "trend.weekly",
        "structure.wk_trend",
        default="neutral",
    )
    macro_regime_raw = _get_nested(
        res,
        "macro_regime.code",
        "macro_regime",
        "regime",
        "macro.regime",
        "macro_bias",
        "macro_score",
        default="neutral",
    )
    if isinstance(macro_regime_raw, dict):
        macro_regime_raw = macro_regime_raw.get("code") or macro_regime_raw.get("label") or "neutral"

    expected_ret_10d_pct = _to_float(
        _get_nested(
            res,
            "projection.expected_ret_10d_pct",
            "expected_ret_10d_pct",
            "exp_ret_10d_pct",
            "expected_return_10d_pct",
            "forecast.expected_ret_10d_pct",
        ),
        default=0.0,
    )
    reward_risk_ratio = _to_float(
        _get_nested(
            res,
            "projection.reward_risk_ratio",
            "reward_risk_ratio",
            "rr_ratio",
            "risk_reward",
            "rr",
            "risk.reward_risk_ratio",
        ),
        default=0.0,
    )

    # استخراج چندک‌های قیمتی و سطح ابطال برای مصرف یکپارچه در app.py
    ref_price = _to_float(_get_nested(res, "ref_price", "quote.price", "daily_close"), default=0.0)
    invalidation_px = _to_float(
        _get_nested(res, "projection.levels.invalidation", "invalidation", default=ref_price),
        default=ref_price,
    )
    q10_ret = _to_float(_get_nested(res, "projection.quantiles.q10_ret_pct", "model.q10_ret_pct"), default=0.0)
    q50_ret = _to_float(_get_nested(res, "projection.quantiles.q50_ret_pct", "model.q50_ret_pct"), default=0.0)
    q90_ret = _to_float(_get_nested(res, "projection.quantiles.q90_ret_pct", "model.q90_ret_pct"), default=0.0)
    q10_price = _to_float(
        _get_nested(res, "projection.quantiles.q10_price", "projection.q10_price"),
        default=ref_price * (1.0 + q10_ret / 100.0) if ref_price > 0 else 0.0,
    )
    q90_price = _to_float(
        _get_nested(res, "projection.quantiles.q90_price", "projection.q90_price"),
        default=ref_price * (1.0 + q90_ret / 100.0) if ref_price > 0 else 0.0,
    )

    # -------------------------------------------------------------------------
    # Gate 1: اعتبار آماری و اقتصادی
    # -------------------------------------------------------------------------
    g1_bss_ok = brier_skill > MIN_BRIER_SKILL
    g1_pf_ok = profit_factor >= MIN_PROFIT_FACTOR
    g1_n_ok = n_audit >= MIN_AUDIT_SAMPLES
    g1_passed = g1_bss_ok and g1_pf_ok and g1_n_ok

    if g1_passed:
        g1_detail = (
            f"تأیید شد — مهارت پیش‌بینی ({brier_skill:+.3f} > 0)، ضریب سود ({profit_factor:.2f} ≥ 1.10) "
            f"و تعداد نمونه ممیزی ({n_audit} ≥ 30) هر سه معتبرند."
        )
    else:
        failed_parts = []
        if not g1_bss_ok:
            failed_parts.append(f"مهارت پیش‌بینی ({brier_skill:+.3f} ≤ 0)")
        if not g1_pf_ok:
            failed_parts.append(f"ضریب سود ({profit_factor:.2f} < 1.10)")
        if not g1_n_ok:
            failed_parts.append(f"تعداد نمونه ({n_audit} < 30)")
        g1_detail = "رد شد — کمبود در: " + "، ".join(failed_parts) + "."

    # -------------------------------------------------------------------------
    # Gate 2: قاطعیت احتمال
    # -------------------------------------------------------------------------
    if p_up >= BULL_PROB_THRESHOLD:
        direction = "bull"
        g2_passed = True
        g2_detail = (
            f"تأیید شد (جهت صعودی) — احتمال صعود {p_up * 100:.1f}٪ است "
            f"که از آستانه قاطعیت خرید (58٪) بالاتر قرار دارد."
        )
    elif p_up <= BEAR_PROB_THRESHOLD:
        direction = "bear"
        g2_passed = True
        g2_detail = (
            f"تأیید شد (هشدار نزولی) — احتمال صعود تنها {p_up * 100:.1f}٪ (احتمال افت {(1 - p_up) * 100:.1f}٪) "
            f"و پایین‌تر از آستانه هشدار (42٪) است."
        )
    else:
        direction = "neutral"
        g2_passed = False
        g2_detail = (
            f"رد شد — احتمال صعود {p_up * 100:.1f}٪ در ناحیه خاکستری (بین 42٪ تا 58٪) قرار دارد "
            f"و برتری قاطعی دیده نمی‌شود."
        )

    # -------------------------------------------------------------------------
    # Gate 3: همگرایی ساختاری (جهت مدل، روند هفتگی و رژیم کلان)
    # -------------------------------------------------------------------------
    wk_dir, wk_strength, wk_label_fa = _interpret_directional_signal(
        wk_trend_raw, metal_key=metal_key, kind="trend"
    )
    macro_dir, macro_strength, macro_label_fa = _interpret_directional_signal(
        macro_regime_raw, metal_key=metal_key, kind="macro"
    )

    model_dir = 1 if (direction == "bull" or (direction == "neutral" and p_up >= 0.50)) else -1
    weighted_wk = wk_dir * wk_strength
    weighted_macro = macro_dir * macro_strength
    alignment_score = model_dir * (weighted_wk + weighted_macro)

    # تضاد شدید: یا هر دو عامل در خلاف جهت مدل باشند، یا مجموع هم‌جهتی منفی باشد
    explicit_conflict = bool(_get_nested(res, "structural_conflict", default=False))
    has_severe_conflict = explicit_conflict or (alignment_score < 0)
    g3_passed = not has_severe_conflict

    model_dir_fa = "صعودی" if model_dir == 1 else "نزولی"
    if g3_passed:
        if alignment_score >= 2:
            g3_detail = (
                f"تأیید شد (همگرایی کامل) — جهت مدل ({model_dir_fa}) با روند هفتگی ({wk_label_fa}) "
                f"و رژیم کلان ({macro_label_fa}) هم‌راستا است."
            )
        elif alignment_score > 0:
            g3_detail = (
                f"تأیید شد — تضاد شدیدی بین جهت مدل ({model_dir_fa})، روند هفتگی ({wk_label_fa}) "
                f"و رژیم کلان ({macro_label_fa}) دیده نمی‌شود."
            )
        else:
            g3_detail = (
                f"تأیید مشروط — روند هفتگی ({wk_label_fa}) و رژیم کلان ({macro_label_fa}) در تعادل/خنثی هستند "
                f"و تضاد شدید علیه جهت مدل ({model_dir_fa}) ثبت نشده است."
            )
    else:
        g3_detail = (
            f"رد شد (تضاد ساختاری) — جهت مدل ({model_dir_fa}) در تقابل با روند هفتگی ({wk_label_fa}) "
            f"و/یا رژیم کلان ({macro_label_fa}) قرار دارد."
        )

    # -------------------------------------------------------------------------
    # Gate 4: توجیه اقتصادی و نسبت ریسک/ریوارد
    # -------------------------------------------------------------------------
    min_required_ret_pct = COST_EDGE_MULTIPLIER * etf_cost

    if direction == "bear":
        # در سناریوی هشدار نزولی: افت مورد انتظار باید بزرگ‌تر از 2.5 برابر هزینه اصطکاک باشد
        g4_passed = expected_ret_10d_pct < -min_required_ret_pct
        if g4_passed:
            g4_detail = (
                f"تأیید هشدار — بازده انتظاری 10 روزه ({expected_ret_10d_pct:+.2f}٪) فشار افتی "
                f"بیش از 2.5 برابر هزینه اصطکاک ({min_required_ret_pct:.2f}٪) را نشان می‌دهد."
            )
        else:
            g4_detail = (
                f"رد شد — افت مورد انتظار 10 روزه ({expected_ret_10d_pct:+.2f}٪) به اندازه کافی عمیق "
                f"(کمتر از -{min_required_ret_pct:.2f}٪) برای صدور هشدار جدی نیست."
            )
    else:
        # سناریوی خرید (یا ارزیابی استاندارد در حالت خنثی)
        ret_ok = expected_ret_10d_pct > min_required_ret_pct
        rr_ok = reward_risk_ratio >= MIN_REWARD_RISK_BUY
        g4_passed = ret_ok and rr_ok

        if g4_passed:
            g4_detail = (
                f"تأیید شد — بازده انتظاری 10 روزه ({expected_ret_10d_pct:+.2f}٪ > {min_required_ret_pct:.2f}٪) "
                f"و نسبت سود به ریسک ({reward_risk_ratio:.2f} ≥ 1.20) توجیه اقتصادی دارند."
            )
        else:
            reasons = []
            if not ret_ok:
                reasons.append(
                    f"بازده انتظاری ({expected_ret_10d_pct:+.2f}٪ ≤ حداقل لازم {min_required_ret_pct:.2f}٪)"
                )
            if not rr_ok:
                reasons.append(f"نسبت سود به ریسک ({reward_risk_ratio:.2f} < 1.20)")
            g4_detail = "رد شد — " + " و ".join(reasons) + "."

    # -------------------------------------------------------------------------
    # تصمیم نهایی بر اساس هر ۴ قفل
    # -------------------------------------------------------------------------
    all_gates_passed = g1_passed and g2_passed and g3_passed and g4_passed

    # ممیزی ناظر ارشد و محافظ حجم (Meta-Supervisor + Volume Guard Veto)
    sup_info = res.get("supervisor")
    if not isinstance(sup_info, dict) and evaluate_meta_supervisor is not None and "model" in res:
        try:
            sup_info = evaluate_meta_supervisor(res)
        except Exception:
            sup_info = None

    sup_mult = _to_float((sup_info or {}).get("capital_multiplier"), default=1.0)
    sup_cb = bool((sup_info or {}).get("circuit_breaker_active", False))
    sup_trust = _to_float((sup_info or {}).get("trust_score_pct"), default=60.0)
    sup_emp = _to_float((sup_info or {}).get("empirical_confidence_pct"), default=50.0)
    sup_vol_status = str((sup_info or {}).get("volume_guard_status", "ok"))

    if direction == "bull" and all_gates_passed:
        # حق وتو ناظر ارشد: اگر مدارشکن فعال یا محافظ حجم مسدود باشد، خرید به صبر تغییر می‌کند
        if sup_cb or sup_mult <= 0.0 or sup_vol_status == "blocked":
            action_code = "wait"
        else:
            action_code = "buy"
    elif direction == "bear" and all_gates_passed:
        action_code = "caution_bear"
    else:
        action_code = "wait"

    score_0_100 = _compute_opportunity_score(
        action_code=action_code,
        brier_skill=brier_skill,
        profit_factor=profit_factor,
        n_audit=n_audit,
        p_up=p_up,
        alignment_score=alignment_score,
        expected_ret_10d_pct=expected_ret_10d_pct,
        best_etf_cost_pct=etf_cost,
        reward_risk_ratio=reward_risk_ratio,
        g1_passed=g1_passed,
        g3_passed=g3_passed,
    )

    gates = [
        {
            "title": "گیت ۱: اعتبار آماری و اقتصادی",
            "passed": g1_passed,
            "detail_fa": g1_detail,
        },
        {
            "title": "گیت ۲: قاطعیت احتمال",
            "passed": g2_passed,
            "detail_fa": g2_detail,
        },
        {
            "title": "گیت ۳: همگرایی ساختاری",
            "passed": g3_passed,
            "detail_fa": g3_detail,
        },
        {
            "title": "گیت ۴: توجیه اقتصادی و ریسک/ریوارد",
            "passed": g4_passed,
            "detail_fa": g4_detail,
        },
    ]

    if direction == "bull" and all_gates_passed and (sup_cb or sup_mult <= 0.0 or sup_vol_status == "blocked"):
        cb_txt = "؛ ".join((sup_info or {}).get("circuit_breaker_reasons") or []) or "هشدار محافظ حجم و دستکاری بازار"
        one_line_reason_fa = f"مدارشکن ناظر ارشد ورود را متوقف کرد: {cb_txt} — حفظ نقدینگی تا عادی شدن شرایط."
    else:
        one_line_reason_fa = _build_one_line_reason_fa(
            action_code=action_code,
            g1_passed=g1_passed,
            g2_passed=g2_passed,
            g3_passed=g3_passed,
            g4_passed=g4_passed,
            direction=direction,
            expected_ret_10d_pct=expected_ret_10d_pct,
            min_required_ret_pct=min_required_ret_pct,
            reward_risk_ratio=reward_risk_ratio,
        )

    meta = ACTION_META[action_code]

    return {
        "action_code": action_code,
        "action_label_fa": meta["action_label_fa"],
        "badge_color": meta["badge_color"],
        "score_0_100": score_0_100,
        "gates": gates,
        "one_line_reason_fa": one_line_reason_fa,
        "recommended_instrument_fa": _get_recommended_instrument(metal_key, etf_cost),
        "passed_gates_count": sum(1 for g in gates if g["passed"]),
        "best_etf_cost_pct": round(etf_cost, 3),
        "p_up": round(p_up, 4),
        "expected_ret_10d_pct": round(expected_ret_10d_pct, 4),
        "reward_risk_ratio": round(reward_risk_ratio, 3),
        "invalidation": invalidation_px,
        "q10": q10_price,
        "q90": q90_price,
        "q10_ret_pct": round(q10_ret, 4),
        "q50_ret_pct": round(q50_ret, 4),
        "q90_ret_pct": round(q90_ret, 4),
        "supervisor_trust_pct": round(sup_trust, 1),
        "empirical_confidence_pct": round(sup_emp, 1),
        "capital_multiplier": round(sup_mult, 2),
        "circuit_breaker_active": sup_cb,
        "volume_guard_status": sup_vol_status,
        "supervisor": sup_info,
    }


# =============================================================================
# تابع اصلی ۲: رتبه‌بندی «بهترین فرصت امروز»
# =============================================================================

def rank_today_opportunities(
    evals: Dict[str, Dict[str, Any]],
    etf_costs_pct: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    ارزیابی هر سه فلز (xau, xag, cu) با گیت چهارقفله و رتبه‌بندی آن‌ها بر اساس score_0_100.

    پارامترها:
        evals: دیکشنری شامل خروجی‌های `quant_engine` برای کلیدهای xau، xag و cu.
        etf_costs_pct: دیکشنری اختیاری جهت بازنویسی هزینه رفت‌وبرگشت ابزار مرجع هر فلز.

    خروجی:
        دیکشنری شامل:
            - has_clear_opportunity: bool (آیا حداقل یک فلز در وضعیت "buy" است؟)
            - headline_fa: تیتر تصمیم روز به فارسی
            - best_metal: کلید برترین فلز واجد شرایط خرید (یا None در نبود فرصت)
            - best_metal_name_fa: نام فارسی برترین فلز (یا None)
            - best_opportunity: دیکشنری جزئیات برترین فرصت (یا None)
            - ranked: لیست مرتب‌شده تمام فلزات از بیشترین به کمترین امتیاز
            - evaluations: دیکشنری خروجی کامل evaluate_4_gates به تفکیک کلید فلز
    """
    evals = evals if isinstance(evals, dict) else {}
    custom_costs = {
        _normalize_metal_key(k): _to_float(v, 0.50)
        for k, v in (etf_costs_pct or {}).items()
    }

    action_priority = {"buy": 2, "wait": 1, "caution_bear": 0}
    ranked_items: List[Dict[str, Any]] = []
    evaluations_by_metal: Dict[str, Dict[str, Any]] = {}

    for raw_key, res in evals.items():
        metal_key = _normalize_metal_key(raw_key) or str(raw_key).lower()
        res_copy = dict(res) if isinstance(res, dict) else {}
        if not res_copy.get("metal") and not res_copy.get("symbol"):
            res_copy["metal"] = metal_key

        cost_pct = custom_costs.get(
            metal_key,
            DEFAULT_ETF_COSTS_PCT.get(metal_key, 0.50),
        )
        gate_eval = evaluate_4_gates(res_copy, best_etf_cost_pct=cost_pct)
        evaluations_by_metal[metal_key] = gate_eval

        ranked_items.append(
            {
                "metal": metal_key,
                "metal_name_fa": METAL_NAMES_FA.get(metal_key, metal_key.upper()),
                "action_code": gate_eval["action_code"],
                "action_label_fa": gate_eval["action_label_fa"],
                "badge_color": gate_eval["badge_color"],
                "score_0_100": gate_eval["score_0_100"],
                "passed_gates_count": gate_eval["passed_gates_count"],
                "one_line_reason_fa": gate_eval["one_line_reason_fa"],
                "recommended_instrument_fa": gate_eval["recommended_instrument_fa"],
                "evaluation": gate_eval,
            }
        )

    # مرتب‌سازی نزولی بر اساس امتیاز (با اولویت وضعیت buy و تعداد گیت پاس‌شده در تساوی)
    ranked_items.sort(
        key=lambda item: (
            item["score_0_100"],
            action_priority.get(item["action_code"], 0),
            item["passed_gates_count"],
        ),
        reverse=True,
    )

    for idx, item in enumerate(ranked_items, start=1):
        item["rank"] = idx

    buy_candidates = [item for item in ranked_items if item["action_code"] == "buy"]

    if not buy_candidates:
        return {
            "has_clear_opportunity": False,
            "headline_fa": "امروز هیچ فلزی شرایط ورود کم‌ریسک ندارد — صبر و حفظ نقدینگی بهترین تصمیم است",
            "best_metal": None,
            "best_metal_name_fa": None,
            "best_opportunity": None,
            "buy_count": 0,
            "ranked": ranked_items,
            "evaluations": evaluations_by_metal,
        }

    top = buy_candidates[0]
    headline_fa = (
        f"بهترین فرصت امروز: {top['metal_name_fa']} (امتیاز {top['score_0_100']:.1f}/100) — "
        f"{top['one_line_reason_fa']}"
    )

    return {
        "has_clear_opportunity": True,
        "headline_fa": headline_fa,
        "best_metal": top["metal"],
        "best_metal_name_fa": top["metal_name_fa"],
        "best_opportunity": top,
        "buy_count": len(buy_candidates),
        "ranked": ranked_items,
        "evaluations": evaluations_by_metal,
    }


# =============================================================================
# تابع اصلی ۳: ماشین‌حساب حجم معامله بر مبنای سطح ابطال
# =============================================================================

def calculate_position_size(
    capital_toman: float,
    max_risk_pct: float,
    entry_price_usd: float,
    invalidation_usd: float,
    local_unit_price_toman: float,
    max_allocation_cap_pct: float = 40.0,
    supervisor_multiplier: float = 1.0,
) -> Dict[str, Any]:
    """
    محاسبه منضبط حجم معامله بر مبنای سرمایه کل، حداکثر ریسک مجاز و فاصله تا سطح ابطال.

    پارامترها:
        capital_toman: سرمایه کل سبد به تومان.
        max_risk_pct: حداکثر درصد ریسک مجاز در این معامله (مثلاً 1.5 برای 1.5٪).
        entry_price_usd: قیمت ورود دلاری (مثلاً انس طلا/نقره یا تن مس).
        invalidation_usd: سطح ابطال / حد ضرر دلاری.
        local_unit_price_toman: قیمت ریالی/تومانی هر واحد ابزار داخلی
            (مثلاً 1 گرم طلا، 1 واحد صندوق یا 1 کیلو مس).
        max_allocation_cap_pct: سقف مجاز تخصیص سرمایه به یک معامله (پیش‌فرض 40.0٪).

    خروجی:
        دیکشنری شامل:
            - position_toman: حجم پیشنهادی معامله به تومان
            - portfolio_weight_pct: وزن این معامله از کل سرمایه (درصد)
            - stop_dist_pct: فاصله درصدی قیمت ورود تا سطح ابطال (درصد)
            - max_loss_toman: حداکثر زیان واقعی در صورت فعال شدن حد ضرر (تومان)
            - unit_qty: تعداد واحد قابل خرید از ابزار داخلی
            - warning_fa: هشدار متنی فارسی (در صورت نبود هشدار، None)
            - warnings_fa: لیست کامل هشدارها
            - was_capped: آیا حجم معامله به سقف مجاز تخصیص محدود شد؟
            - is_valid: آیا ورودی‌ها برای محاسبه معتبر بودند؟
    """
    capital = _to_float(capital_toman, 0.0)
    risk_pct = _to_float(max_risk_pct, 0.0)
    entry = _to_float(entry_price_usd, 0.0)
    inv = _to_float(invalidation_usd, 0.0)
    unit_price = _to_float(local_unit_price_toman, 0.0)
    cap_pct = _to_float(max_allocation_cap_pct, 40.0)

    def _invalid_result(msg: str) -> Dict[str, Any]:
        return {
            "position_toman": 0.0,
            "portfolio_weight_pct": 0.0,
            "stop_dist_pct": 0.0,
            "max_loss_toman": 0.0,
            "unit_qty": 0.0,
            "warning_fa": msg,
            "warnings_fa": [msg],
            "was_capped": False,
            "is_valid": False,
        }

    # اعتبارسنجی ورودی‌های پایه
    if capital <= 0:
        return _invalid_result("خطا: سرمایه کل باید عددی بزرگ‌تر از صفر باشد.")
    if risk_pct <= 0 or risk_pct > 100:
        return _invalid_result("خطا: درصد ریسک مجاز باید بین 0 تا 100 باشد.")
    if entry <= 0 or inv <= 0:
        return _invalid_result("خطا: قیمت ورود و سطح ابطال باید هر دو بزرگ‌تر از صفر باشند.")
    if unit_price <= 0:
        return _invalid_result("خطا: قیمت هر واحد ابزار داخلی باید بزرگ‌تر از صفر باشد.")
    if cap_pct <= 0 or cap_pct > 100:
        return _invalid_result("خطا: سقف تخصیص سرمایه باید بین 0 تا 100 درصد باشد.")

    stop_dist_ratio = abs(entry - inv) / entry
    if stop_dist_ratio <= 1e-9:
        return _invalid_result(
            "خطا: قیمت ورود و سطح ابطال یکسان هستند؛ محاسبه فاصله حد ضرر و حجم معامله ممکن نیست."
        )

    stop_dist_pct = stop_dist_ratio * 100.0
    risk_amount_toman = capital * (risk_pct / 100.0)

    # حجم خام بر مبنای ریسک و اعمال سقف تخصیص (برای جلوگیری از اهرم ناخواسته در حدضرر تنگ)
    raw_position_toman = risk_amount_toman / stop_dist_ratio
    max_position_toman = capital * (cap_pct / 100.0)

    sup_mult = _clamp(_to_float(supervisor_multiplier, 1.0), 0.0, 1.0)
    was_capped = raw_position_toman > max_position_toman
    base_position_toman = min(raw_position_toman, max_position_toman)
    position_toman = base_position_toman * sup_mult
    portfolio_weight_pct = (position_toman / capital) * 100.0

    # حداکثر زیان واقعی در سطح ابطال (با لحاظ ضریب تعدیل ناظر ارشد)
    actual_max_loss_toman = position_toman * stop_dist_ratio
    unit_qty = position_toman / unit_price

    # بررسی هشدارهای منطقی مدیریت ریسک
    warnings_fa: List[str] = []

    if inv > entry:
        warnings_fa.append(
            "توجه: سطح ابطال بالاتر از قیمت ورود وارد شده است (مناسب سناریوی فروش/شورت؛ "
            "برای معامله خرید، سطح ابطال باید پایین‌تر از قیمت ورود باشد)."
        )

    if stop_dist_pct < TIGHT_STOP_WARN_PCT:
        warnings_fa.append(
            f"هشدار حد ضرر بسیار تنگ: فاصله تا سطح ابطال فقط {stop_dist_pct:.2f}٪ است "
            f"و احتمال فعال شدن آن با نوسانات عادی روزانه بسیار بالاست."
        )
    elif stop_dist_pct > WIDE_STOP_WARN_PCT:
        warnings_fa.append(
            f"هشدار حد ضرر بسیار باز: فاصله تا سطح ابطال {stop_dist_pct:.2f}٪ است "
            f"که حجم معامله را به‌شدت کوچک کرده و نشان‌دهنده نقطه ورود پرریسک است."
        )

    if was_capped:
        warnings_fa.append(
            f"به دلیل تنگ بودن حد ضرر، حجم معامله برای جلوگیری از تمرکز ریسک روی سقف "
            f"{cap_pct:.1f}٪ کل سرمایه محدود شد (زیان واقعی کمتر از بودجه ریسک خواهد بود)."
        )

    if risk_pct > HIGH_TRADE_RISK_WARN_PCT:
        warnings_fa.append(
            f"هشدار مدیریت سرمایه: ریسک {risk_pct:.1f}٪ در یک معامله بالاتر از محدوده "
            f"استاندارد محافظه‌کارانه (۱ تا ۲ درصد) است."
        )

    if sup_mult <= 0.0:
        warnings_fa.append(
            "مدارشکن ناظر ارشد فعال است (ضریب 0.0x): ورود جدید به این فلز تا بهبود شرایط متوقف شده است."
        )
    elif sup_mult < 1.0:
        warnings_fa.append(
            f"تعدیل هوشمند ناظر ارشد اعمال شد: حجم مجاز با ضریب {sup_mult:.2f}x کاهش یافت "
            f"(حجم پایه پیش از تعدیل: {base_position_toman:,.0f} تومان)."
        )

    if position_toman > 0 and position_toman < unit_price:
        warnings_fa.append(
            "حجم پیشنهادی کمتر از قیمت یک واحد ابزار داخلی است؛ با این بودجه ریسک، "
            "خرید حتی یک واحد کامل از حد ریسک مجاز فراتر می‌رود."
        )

    return {
        "position_toman": round(position_toman, 0),
        "portfolio_weight_pct": round(portfolio_weight_pct, 2),
        "stop_dist_pct": round(stop_dist_pct, 2),
        "max_loss_toman": round(actual_max_loss_toman, 0),
        "unit_qty": round(unit_qty, 4),
        "warning_fa": " | ".join(warnings_fa) if warnings_fa else None,
        "warnings_fa": warnings_fa,
        "was_capped": was_capped,
        "supervisor_multiplier": round(sup_mult, 2),
        "base_position_toman": round(base_position_toman, 0),
        "risk_budget_toman": round(risk_amount_toman, 0),
        "is_valid": True,
    }


__all__ = [
    "DEFAULT_ETF_COSTS_PCT",
    "METAL_NAMES_FA",
    "RECOMMENDED_INSTRUMENTS_FA",
    "evaluate_4_gates",
    "rank_today_opportunities",
    "calculate_position_size",
]
