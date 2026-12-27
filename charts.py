# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v10.0 — Executive Charts Edition
"""
charts.py
نمودارهای تعاملی، مینیمال و سازمانی Plotly (Obsidian Executive Theme · Mobile-First RTL)
برای MetalsPro Quant v10.0:
1. chart_price_and_cone: کندل‌های ۲ هفته اخیر + مخروط محدوده احتمالی ۶۸٪/۹۵٪ + سطوح کلیدی و نشان ریسک خبر کلان
2. chart_simple_price_bar: نوار قیمتی مینیمال (۱۲۵px) ویژه حالت ساده با ۴ نقطه کلیدی ضدهم‌پوشانی
3. chart_analog_overlay: مقایسه مسیر اخیر با ۴ دوره مشابه (۱۴۰۰ تا امروز) + مسیر ۲ هفته بعد و میانه
4. chart_seasonality_15y: تغییر قیمت در همین ۲ هفته طی ۱۵ سال گذشته با محور خوانای موبایل
5. chart_walk_forward_brier: روند خطای مدل در گذشته با تفکیک بصری ناحیه مطلوب و نامطلوب
6. chart_walk_forward_equity: منحنی سرمایه تجمعی خالص (پس از کارمزد) با خط مبنای ۱۰۰ و Drawdown
7. chart_calibration_reliability: نمودار صداقت احتمالات (کالیبراسیون) با بازه محور پویا و باند خطای مجاز
8. chart_feature_weights: وزن عوامل مؤثر در تصمیم مدل با ارتفاع پویا و برچسب‌های روان
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from jalali_utils import date_to_jalali_str, fmt_dec, to_fa
from quant_engine import FEATURE_LABELS_FA

# ==============================================================================
# پالت رنگی هماهنگ با Obsidian Executive Theme در app.py v10
# ==============================================================================
BG_PAPER = "#0b1220"
BG_PLOT = "#080e1a"
BG_HOVER = "#0f172a"
BD_HOVER = "#334155"
GRID_CLR = "rgba(148, 163, 184, 0.09)"
ZERO_CLR = "rgba(148, 163, 184, 0.30)"
TXT_MAIN = "#f1f5f9"
TXT_SUB = "#cbd5e1"
TXT_MUT = "#94a3b8"
UP_CLR = "#10b981"
UP_SOFT = "rgba(16, 185, 129, 0.78)"
DN_CLR = "#ef4444"
DN_SOFT = "rgba(239, 68, 68, 0.78)"
WARN_CLR = "#f59e0b"
ACCENT_CLR = "#38bdf8"
FONT_FAMILY = "Vazirmatn, Tahoma, sans-serif"

HOVER_STYLE = dict(
    bgcolor=BG_HOVER,
    bordercolor=BD_HOVER,
    font=dict(family=FONT_FAMILY, size=11.5, color="#f8fafc"),
    align="right",
)

# برچسب‌های روان‌تر برای نمودار وزن عوامل (با پوشش کامل FEATURE_LABELS_FA)
PLAIN_FEATURE_LABELS: Dict[str, str] = {
    "f_seas": "سابقه فصلی ۱۵ ساله",
    "f_analog": "شباهت به دوره‌های ۱۴۰۰+",
    "rsi_norm": "قدرت نسبی (RSI 14)",
    "ema_trend": "جهت روند میانگین‌ها",
    "macd_norm": "شتاب حرکت (MACD)",
    "atr_ratio_log": "تغییر نوسان بازار (ATR)",
    "dxy_20d": "روند ۲۰ روزه شاخص دلار",
    "tips_20d": "تغییر نرخ بهره واقعی آمریکا",
    "intermarket": "نسبت بین‌بازاری فلزات",
    "er_10": "قدرت روند کافمن (ER 10)",
    "bb_squeeze": "فشردگی نوسان (Bollinger Squeeze)",
    "wk_trend": "روند تایم‌فریم هفتگی",
    "clv_5": "فشار خریدار/فروشنده کندل (CLV)",
    "vol_z20": "جهش حجم معاملات (۲۰ روزه)",
    "vix_z": "شاخص ترس بازار (VIX)",
    "t10yie_20d": "تغییر تورم انتظاری آمریکا",
    "yc_20d": "شیب منحنی بازده (10Y-2Y)",
    "etf_flow_20d": "جریان نقدینگی ETFها",
    "comex_lme_spread": "شکاف قیمتی COMEX و LME",
    "usdcnh_20d": "روند ۲۰ روزه یوان چین",
}


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _tick_format_for_metal(metal: str) -> str:
    if metal == "xau":
        return ",.0f"
    if metal == "xag":
        return ",.2f"
    return ",.3f"


def _rel_level_dist(val_a: float, val_b: float) -> float:
    denom = max((abs(val_a) + abs(val_b)) * 0.5, 1e-9)
    return abs(val_a - val_b) / denom


def _ltr_usd(val: float, dec: int) -> str:
    """قالب‌بندی عدد دلاری با ایزوله‌سازی چپ‌به‌راست تا در کنار متن فارسی به‌هم نریزد."""
    return f"\u200e${fmt_dec(val, dec)}\u200e"


def _ltr_pct(val: float, dec: int = 1) -> str:
    """قالب‌بندی درصد فارسی با علامت استاندارد و بدون به‌هم‌ریختگی RTL."""
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return f"\u200e{sign}{to_fa(f'{abs(val):.{dec}f}')}٪\u200e"


def _as_last_float(val) -> Optional[float]:
    """استخراج ایمن آخرین مقدار عددی از اسکالر، لیست یا آرایه."""
    if val is None:
        return None
    if isinstance(val, (list, tuple, np.ndarray, pd.Series)):
        if len(val) == 0:
            return None
        val = val[-1]
    try:
        out = float(val)
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _extract_simple_bar_points(res: Dict) -> Tuple[float, float, float, float, float, str]:
    """
    استخراج ایمن نقاط کلیدی نمودار ساده:
    (invalidation, q10, cur_price, target_val, q90, target_label)
    """
    pw = res.get("past_2w_df")
    proj = res["projection"]
    cone = proj["cone"]
    lvls = proj["levels"]
    quantiles = proj.get("quantiles") or {}

    cur_price = (
        _as_last_float(res.get("ref_price"))
        or _as_last_float(proj.get("current_price"))
        or _as_last_float(res.get("current_price"))
        or _as_last_float(res.get("price"))
        or (float(pw["Close"].iloc[-1]) if pw is not None and len(pw) > 0 else None)
        or _as_last_float(cone.get("mid"))
    )
    if cur_price is None:
        cur_price = 1.0

    inv_val = float(lvls["invalidation"])
    mid_end = _as_last_float(cone.get("mid")) or cur_price
    l68 = _as_last_float(cone.get("ci68_low")) or mid_end
    h68 = _as_last_float(cone.get("ci68_high")) or mid_end
    l95 = _as_last_float(cone.get("ci95_low")) or l68
    h95 = _as_last_float(cone.get("ci95_high")) or h68

    def _resolve_quantile(q_key: str, fallback_price: float) -> float:
        for cand in (
            proj.get(f"{q_key}_price"),
            proj.get(f"price_{q_key}"),
            quantiles.get(f"{q_key}_price"),
            quantiles.get(q_key),
            lvls.get(q_key),
            proj.get(q_key),
            cone.get(q_key),
        ):
            v = _as_last_float(cand)
            if v is not None and v > cur_price * 0.25:
                return v
        for pct_cand in (
            proj.get(f"{q_key}_ret_pct"),
            quantiles.get(f"{q_key}_ret_pct"),
            proj.get(f"{q_key}_pct"),
            quantiles.get(f"{q_key}_pct"),
        ):
            p = _as_last_float(pct_cand)
            if p is not None:
                return cur_price * (1.0 + p / 100.0)
        return fallback_price

    # درون‌یابی دقیق صدک ۱۰ و ۹۰ از باندهای ۶۸٪ (1σ) و ۹۵٪ (1.96σ): (1.2816 - 1.0) / 0.96 ≈ 0.2933
    q10_fallback = l68 + 0.2933 * (l95 - l68)
    q90_fallback = h68 + 0.2933 * (h95 - h68)
    q10 = _resolve_quantile("q10", q10_fallback)
    q90 = _resolve_quantile("q90", q90_fallback)
    if q10 > q90:
        q10, q90 = q90, q10

    # هدف میانه/خوش‌بینانه
    explicit_target = (
        _as_last_float(lvls.get("target"))
        or _as_last_float(lvls.get("target_1"))
        or _resolve_quantile("q50", mid_end)
    )
    if _rel_level_dist(explicit_target, cur_price) < 0.0015:
        target_val = h68 if h68 > cur_price else q90
        target_label = "هدف خوش‌بینانه"
    else:
        target_val = explicit_target
        target_label = "هدف میانه"

    return inv_val, q10, cur_price, target_val, q90, target_label


# ==============================================================================
# 1. نمودار ۲ هفته اخیر + مخروط محدوده احتمالی ۲ هفته آینده (۶۸٪ و ۹۵٪)
# ==============================================================================
def chart_price_and_cone(res: Dict) -> go.Figure:
    """
    نمودار اجرایی یکپارچه (بدون شکاف تعطیلات):
    - نیمه چپ (x = -10..0): کندل‌های واقعی ۲ هفته اخیر
    - نیمه راست (x = 0..+10): محدوده احتمالی ۹۵٪ و ۶۸٪ (با تعدیل دم ضخیم و ریسک خبر کلان) + مسیر میانه مدل
    - برچسب‌های تمیز و ضدهم‌پوشانی برای مقاومت ۱، حمایت ۱ و مرز هشدار (ابطال)
    """
    meta = res["meta"]
    pw = res["past_2w_df"]
    proj = res["projection"]
    cone = proj["cone"]
    lvls = proj["levels"]
    dec = int(meta["dec"])
    accent = meta["color"]
    is_fat_tail = bool(cone.get("is_fat_tail", False))

    macro_events = proj.get("macro_events") or {}
    event_risk_level = str(macro_events.get("event_risk_level", "")).strip().lower()
    is_macro_risk = event_risk_level in {"high", "elevated"}

    n_past = len(pw)
    x_past = list(range(-(n_past - 1), 1))
    x_fut = list(range(0, len(cone["mid"])))

    past_dates_fa = [date_to_jalali_str(d.date(), short=True) for d in pw.index]
    past_dates_full = [date_to_jalali_str(d.date()) for d in pw.index]
    fut_dates_fa = [date_to_jalali_str(d, short=True) for d in cone["dates"]]
    fut_dates_full = [date_to_jalali_str(d) for d in cone["dates"]]

    fig = go.Figure()

    # پس‌زمینه لطیف برای تفکیک ناحیه آینده از گذشته
    fig.add_vrect(
        x0=0,
        x1=x_fut[-1] + 0.35,
        fillcolor="rgba(56, 189, 248, 0.035)",
        line_width=0,
        layer="below",
    )

    # باند حداکثری ۹۵٪
    fig.add_trace(
        go.Scatter(
            x=x_fut + x_fut[::-1],
            y=cone["ci95_high"] + cone["ci95_low"][::-1],
            fill="toself",
            fillcolor=_hex_to_rgba(accent, 0.09),
            line=dict(color=_hex_to_rgba(accent, 0.22), width=0.8, dash="dot"),
            name="بازه حداکثری (۹۵٪)",
            hoverinfo="skip",
        )
    )

    # باند محتمل ۶۸٪
    fig.add_trace(
        go.Scatter(
            x=x_fut + x_fut[::-1],
            y=cone["ci68_high"] + cone["ci68_low"][::-1],
            fill="toself",
            fillcolor=_hex_to_rgba(accent, 0.22),
            line=dict(color=_hex_to_rgba(accent, 0.42), width=0.9),
            name="بازه محتمل (۶۸٪)",
            hoverinfo="skip",
        )
    )

    # مسیر میانه مدل با جزئیات کامل در هاور
    fut_hover = [
        f"<b>{dt_fa}</b> (روز {to_fa(h)}+)<br>"
        f"میانه مدل: <b>{_ltr_usd(m, dec)}</b><br>"
        f"بازه محتمل ۶۸٪: {_ltr_usd(l68, dec)} تا {_ltr_usd(h68, dec)}<br>"
        f"بازه حداکثری ۹۵٪: {_ltr_usd(l95, dec)} تا {_ltr_usd(h95, dec)}"
        for h, dt_fa, m, l68, h68, l95, h95 in zip(
            x_fut,
            fut_dates_full,
            cone["mid"],
            cone["ci68_low"],
            cone["ci68_high"],
            cone["ci95_low"],
            cone["ci95_high"],
        )
    ]

    fig.add_trace(
        go.Scatter(
            x=x_fut,
            y=cone["mid"],
            mode="lines+markers",
            name="مسیر میانه مدل",
            line=dict(color=accent, width=2.4, dash="dash"),
            marker=dict(size=4.5, color=accent, line=dict(color=BG_PLOT, width=1)),
            text=fut_hover,
            hoverinfo="text",
        )
    )

    # نقطه شاخص پایان پیش‌بینی (روز +۱۰)
    end_mid = float(cone["mid"][-1])
    fig.add_trace(
        go.Scatter(
            x=[x_fut[-1]],
            y=[end_mid],
            mode="markers",
            marker=dict(size=8, color=accent, line=dict(color="#f8fafc", width=1.6)),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # کندل‌های واقعی ۲ هفته اخیر
    candle_hover = [
        f"<b>{dt_fa}</b> ({d.strftime('%Y-%m-%d')})<br>"
        f"باز: {_ltr_usd(o, dec)} | بالا: {_ltr_usd(hi, dec)}<br>"
        f"پایین: {_ltr_usd(lo, dec)} | بسته: <b>{_ltr_usd(cl, dec)}</b>"
        for dt_fa, d, o, hi, lo, cl in zip(
            past_dates_full,
            pw.index,
            pw["Open"].values,
            pw["High"].values,
            pw["Low"].values,
            pw["Close"].values,
        )
    ]

    fig.add_trace(
        go.Candlestick(
            x=x_past,
            open=pw["Open"].values,
            high=pw["High"].values,
            low=pw["Low"].values,
            close=pw["Close"].values,
            increasing=dict(line=dict(color=UP_CLR, width=1.4), fillcolor="rgba(16, 185, 129, 0.62)"),
            decreasing=dict(line=dict(color=DN_CLR, width=1.4), fillcolor="rgba(239, 68, 68, 0.62)"),
            name="قیمت واقعی ۲ هفته اخیر",
            text=candle_hover,
            hoverinfo="text",
        )
    )

    # خط عمودی جداکننده امروز (x = 0)
    fig.add_vline(
        x=0,
        line_width=1.2,
        line_dash="dot",
        line_color="rgba(248, 250, 252, 0.38)",
    )

    # برچسب‌های لطیف بالای دو ناحیه گذشته و آینده (بدون تداخل با عنوان نمودار در t=58)
    fig.add_annotation(
        x=x_past[len(x_past) // 2],
        y=1.015,
        xref="x",
        yref="paper",
        yanchor="bottom",
        text="۲ هفته گذشته",
        showarrow=False,
        font=dict(size=9.5, color=TXT_MUT, family=FONT_FAMILY),
    )
    fig.add_annotation(
        x=x_fut[len(x_fut) // 2],
        y=1.015,
        xref="x",
        yref="paper",
        yanchor="bottom",
        text="۲ هفته آینده" + (" (تعدیل دم ضخیم)" if is_fat_tail else ""),
        showarrow=False,
        font=dict(size=9.5, color=ACCENT_CLR, family=FONT_FAMILY),
    )

    # برچسب هشدار ریسک خبر کلان روی ناحیه آینده
    if is_macro_risk:
        risk_txt_clr = "#fca5a5" if event_risk_level == "high" else WARN_CLR
        risk_bd_clr = "rgba(239, 68, 68, 0.60)" if event_risk_level == "high" else "rgba(245, 158, 11, 0.58)"
        fig.add_annotation(
            x=x_fut[len(x_fut) // 2],
            y=0.97,
            xref="x",
            yref="paper",
            xanchor="center",
            yanchor="top",
            text=" تعدیل‌شده با ریسک خبر کلان ",
            showarrow=False,
            font=dict(size=9.5, color=risk_txt_clr, family=FONT_FAMILY),
            bgcolor="rgba(8, 14, 26, 0.90)",
            bordercolor=risk_bd_clr,
            borderwidth=0.9,
            borderpad=3,
        )

    # خطوط افقی مقاومت ۱، حمایت ۱ و مرز هشدار با ضدهم‌پوشانی کامل
    r1_val = float(lvls["resistance_1"])
    s1_val = float(lvls["support_1"])
    inv_val = float(lvls["invalidation"])
    cur_price = float(pw["Close"].iloc[-1]) if len(pw) > 0 else float(cone["mid"][0])

    prox_thresh = 0.005  # 0.5%
    close_r1_s1 = _rel_level_dist(r1_val, s1_val) < prox_thresh
    close_inv_r1 = _rel_level_dist(inv_val, r1_val) < prox_thresh
    close_inv_s1 = _rel_level_dist(inv_val, s1_val) < prox_thresh

    inv_pos = "top right" if inv_val > cur_price else "bottom right"
    r1_yshift = 8 if (close_r1_s1 or close_inv_r1) else 2
    s1_yshift = -8 if (close_r1_s1 or close_inv_s1) else -2
    inv_yshift = (8 if inv_val > cur_price else -8) if (close_inv_r1 or close_inv_s1) else 0

    level_specs = [
        (r1_val, "مقاومت ۱", "rgba(56, 189, 248, 0.65)", "#7dd3fc", "dot", "top left", r1_yshift),
        (s1_val, "حمایت ۱", "rgba(52, 211, 153, 0.65)", "#6ee7b7", "dot", "bottom left", s1_yshift),
        (inv_val, "مرز هشدار", "rgba(248, 113, 113, 0.85)", "#fca5a5", "dashdot", inv_pos, inv_yshift),
    ]

    for y_val, lbl, line_clr, txt_clr, dsh, pos, yshift_px in level_specs:
        fig.add_hline(
            y=y_val,
            line_width=1.1,
            line_dash=dsh,
            line_color=line_clr,
            annotation_text=f" {lbl}  {_ltr_usd(y_val, dec)} ",
            annotation_position=pos,
            annotation_font=dict(size=10, color=txt_clr, family=FONT_FAMILY),
            annotation_bgcolor="rgba(8, 14, 26, 0.88)",
            annotation_bordercolor=line_clr,
            annotation_borderwidth=0.8,
            annotation_borderpad=2.5,
            annotation_yshift=yshift_px,
        )

    # بازه عمودی متوازن با فضای تنفس بیشتر در بالا هنگام نمایش نشان ریسک خبر کلان
    all_y = (
        list(pw["High"].values)
        + list(pw["Low"].values)
        + cone["ci95_high"]
        + cone["ci95_low"]
        + [s1_val, r1_val, inv_val]
    )
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    span = max(y_max - y_min, 1e-4)
    pad_bot = span * 0.10
    pad_top = span * (0.15 if is_macro_risk else 0.10)

    # برچسب‌های مختصر محور افقی برای جلوگیری کامل از تداخل روی موبایل
    tick_vals = [x_past[0], 0, 5, x_fut[-1]]
    tick_texts = [
        past_dates_fa[0],
        "امروز",
        "+۵ روز",
        f"+۱۰ روز ({fut_dates_fa[-1]})",
    ]

    fig.update_layout(
        title=dict(
            text=f"مسیر ۲ هفته اخیر و محدوده احتمالی ۲ هفته آینده — {meta['short']}",
            font=dict(size=13, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
            y=0.96,
            yanchor="top",
        ),
        height=380,
        margin=dict(l=54, r=14, t=58, b=58),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(
            range=[x_past[0] - 0.5, x_fut[-1] + 0.5],
            showgrid=False,
            rangeslider=dict(visible=False),
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_texts,
            tickfont=dict(size=10, color=TXT_MUT),
            automargin=True,
        ),
        yaxis=dict(
            range=[y_min - pad_bot, y_max + pad_top],
            gridcolor=GRID_CLR,
            tickprefix="$",
            tickformat=_tick_format_for_metal(res["m"]),
            side="left",
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color=TXT_SUB),
            itemwidth=35,
        ),
        hovermode="x",
        dragmode=False,
    )
    return fig


# ==============================================================================
# 2. نمودار افقی مینیمال ویژه حالت ساده (ارتفاع ۱۲۵ پیکسل · ۴ نقطه کلیدی)
# ==============================================================================
def chart_simple_price_bar(res: Dict) -> go.Figure:
    """
    نمودار افقی بسیار مینیمال (ارتفاع ۱۲۵px) مخصوص «حالت ساده»:
    نمایش شفاف ۴ مؤلفه روی یک خط قیمت بدون شلوغی:
    1. مرز خروج / ابطال (قرمز)
    2. بازه بدبینانه تا خوش‌بینانه (q10..q90)
    3. قیمت فعلی (نقطه سفید درشت)
    4. هدف میانه / خوش‌بینانه (سبز)
    """
    meta = res["meta"]
    dec = int(meta["dec"])
    accent = meta["color"]

    inv_val, q10, cur_price, target_val, q90, target_label = _extract_simple_bar_points(res)

    all_pts = [inv_val, q10, cur_price, target_val, q90]
    p_min, p_max = float(min(all_pts)), float(max(all_pts))
    span = max(p_max - p_min, abs(cur_price) * 0.015, 1e-4)
    x_lo = p_min - span * 0.14
    x_hi = p_max + span * 0.14
    x_span = max(x_hi - x_lo, 1e-4)

    fig = go.Figure()

    # خط مبنای کل بازه قیمتی
    fig.add_trace(
        go.Scatter(
            x=[p_min, p_max],
            y=[0.0, 0.0],
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.24)", width=3.0),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # بازه بدبینانه تا خوش‌بینانه (q10..q90)
    q_mid = (q10 + q90) * 0.5
    q_hover = (
        f"<b>بازه بدبینانه تا خوش‌بینانه (q10..q90)</b><br>"
        f"بدبینانه (q10): <b>{_ltr_usd(q10, dec)}</b><br>"
        f"خوش‌بینانه (q90): <b>{_ltr_usd(q90, dec)}</b>"
    )
    fig.add_trace(
        go.Scatter(
            x=[q10, q_mid, q90],
            y=[0.0, 0.0, 0.0],
            mode="lines+markers",
            line=dict(color=_hex_to_rgba(accent, 0.34), width=11.0),
            marker=dict(
                size=[7, 0.1, 7],
                symbol=["line-ns", "circle", "line-ns"],
                line=dict(color=_hex_to_rgba(accent, 0.85), width=2.0),
                color=_hex_to_rgba(accent, 0.85),
            ),
            text=[q_hover, q_hover, q_hover],
            hoverinfo="text",
            showlegend=False,
        )
    )

    # نقطه مرز خروج / ابطال (قرمز)
    inv_diff_pct = (inv_val / max(cur_price, 1e-9) - 1.0) * 100.0
    fig.add_trace(
        go.Scatter(
            x=[inv_val],
            y=[0.0],
            mode="markers",
            marker=dict(
                size=11,
                color=DN_CLR,
                symbol="diamond",
                line=dict(color="#fecaca", width=1.4),
            ),
            text=[
                f"<b>مرز خروج / ابطال</b><br>"
                f"قیمت: <b>{_ltr_usd(inv_val, dec)}</b> ({_ltr_pct(inv_diff_pct, 2)})"
            ],
            hoverinfo="text",
            showlegend=False,
        )
    )

    # نقطه هدف میانه / خوش‌بینانه (سبز)
    tgt_diff_pct = (target_val / max(cur_price, 1e-9) - 1.0) * 100.0
    fig.add_trace(
        go.Scatter(
            x=[target_val],
            y=[0.0],
            mode="markers",
            marker=dict(
                size=11.5,
                color=UP_CLR,
                symbol="circle",
                line=dict(color="#a7f3d0", width=1.5),
            ),
            text=[
                f"<b>{target_label}</b><br>"
                f"قیمت: <b>{_ltr_usd(target_val, dec)}</b> ({_ltr_pct(tgt_diff_pct, 2)})"
            ],
            hoverinfo="text",
            showlegend=False,
        )
    )

    # نقطه قیمت فعلی (سفید درشت روی لایه بالایی)
    fig.add_trace(
        go.Scatter(
            x=[cur_price],
            y=[0.0],
            mode="markers",
            marker=dict(
                size=14,
                color="#ffffff",
                symbol="circle",
                line=dict(color=BG_PLOT, width=2.4),
            ),
            text=[f"<b>قیمت فعلی ({meta['short']})</b><br><b>{_ltr_usd(cur_price, dec)}</b>"],
            hoverinfo="text",
            showlegend=False,
        )
    )

    # جایگذاری ضدهم‌پوشانی برچسب‌ها در بالا و پایین خط قیمت
    def _norm_x(val: float) -> float:
        return (val - x_lo) / x_span

    def _xanchor_for(nx: float) -> str:
        if nx < 0.14:
            return "left"
        if nx > 0.86:
            return "right"
        return "center"

    placed_top: List[float] = []
    placed_bot: List[float] = []

    def _place_label(val: float, text: str, clr: str, prefer_top: bool, bold: bool = False) -> None:
        nx = _norm_x(val)
        top_conflict = any(abs(nx - p) < 0.17 for p in placed_top)
        bot_conflict = any(abs(nx - p) < 0.17 for p in placed_bot)

        if prefer_top:
            use_top = not top_conflict or bot_conflict
        else:
            use_top = bot_conflict and not top_conflict

        if use_top:
            y_pos, y_anch = 0.28, "bottom"
            placed_top.append(nx)
        else:
            y_pos, y_anch = -0.30, "top"
            placed_bot.append(nx)

        disp_txt = f"<b>{text}</b>" if bold else text
        fig.add_annotation(
            x=val,
            y=y_pos,
            xref="x",
            yref="y",
            xanchor=_xanchor_for(nx),
            yanchor=y_anch,
            text=disp_txt,
            showarrow=False,
            font=dict(size=10 if bold else 9.5, color=clr, family=FONT_FAMILY),
        )

    _place_label(cur_price, f"فعلی {_ltr_usd(cur_price, dec)}", "#f8fafc", prefer_top=True, bold=True)
    _place_label(target_val, f"{target_label} {_ltr_usd(target_val, dec)}", "#6ee7b7", prefer_top=True, bold=False)
    _place_label(inv_val, f"خروج {_ltr_usd(inv_val, dec)}", "#fca5a5", prefer_top=False, bold=False)

    # برچسب‌های لطیف دو سر بازه q10..q90 فقط در صورت نبود تداخل افقی
    for q_val, q_lbl in ((q10, f"q10 {_ltr_usd(q10, dec)}"), (q90, f"q90 {_ltr_usd(q90, dec)}")):
        nx_q = _norm_x(q_val)
        if all(abs(nx_q - p) >= 0.15 for p in placed_bot):
            placed_bot.append(nx_q)
            fig.add_annotation(
                x=q_val,
                y=-0.34,
                xref="x",
                yref="y",
                xanchor=_xanchor_for(nx_q),
                yanchor="top",
                text=q_lbl,
                showarrow=False,
                font=dict(size=8.8, color=TXT_MUT, family=FONT_FAMILY),
            )
        elif all(abs(nx_q - p) >= 0.15 for p in placed_top):
            placed_top.append(nx_q)
            fig.add_annotation(
                x=q_val,
                y=0.32,
                xref="x",
                yref="y",
                xanchor=_xanchor_for(nx_q),
                yanchor="bottom",
                text=q_lbl,
                showarrow=False,
                font=dict(size=8.8, color=TXT_MUT, family=FONT_FAMILY),
            )

    fig.update_layout(
        height=125,
        margin=dict(l=14, r=14, t=10, b=10),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(
            range=[x_lo, x_hi],
            visible=False,
            fixedrange=True,
        ),
        yaxis=dict(
            range=[-1.15, 1.15],
            visible=False,
            fixedrange=True,
        ),
        showlegend=False,
        hovermode="closest",
        dragmode=False,
    )
    return fig


# ==============================================================================
# 3. نمودار مقایسه مسیر اخیر با ۴ دوره مشابه (۱۴۰۰ تا امروز) + ۲ هفته بعد
# ==============================================================================
def chart_analog_overlay(res: Dict) -> go.Figure:
    """
    مقایسه هندسی ۲ هفته اخیر (x = -10..0، لنگر ۰٪ در امروز) با ۴ دوره شبیه‌ترین
    از فروردین ۱۴۰۰ تا T-15 و نمایش مسیر واقعی ۱۰ روز معاملاتی پس از هر دوره (x = 0..+10).
    """
    meta = res["meta"]
    analogs_pack = res["analogs"]
    top_analogs: List[Dict] = analogs_pack.get("top_analogs", [])
    cur_path = analogs_pack.get("current_path_pct", np.zeros(11))

    x_past = list(range(-(len(cur_path) - 1), 1))
    x_fut = list(range(0, 11))
    x_full = x_past + x_fut[1:]

    fig = go.Figure()

    fig.add_vrect(
        x0=0,
        x1=10.3,
        fillcolor="rgba(56, 189, 248, 0.035)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(y=0.0, line_width=1.0, line_color=ZERO_CLR)
    fig.add_vline(x=0, line_width=1.2, line_dash="dot", line_color="rgba(248, 250, 252, 0.42)")

    # برچسب‌های دو ناحیه با فاصله مطمئن از عنوان در حاشیه بالای t=58
    fig.add_annotation(
        x=-5,
        y=1.015,
        xref="x",
        yref="paper",
        yanchor="bottom",
        text="۲ هفته گذشته",
        showarrow=False,
        font=dict(size=9.5, color=TXT_MUT, family=FONT_FAMILY),
    )
    fig.add_annotation(
        x=5,
        y=1.015,
        xref="x",
        yref="paper",
        yanchor="bottom",
        text="مسیر ۲ هفته بعد دوره‌های مشابه",
        showarrow=False,
        font=dict(size=9.5, color=ACCENT_CLR, family=FONT_FAMILY),
    )

    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fb7185"]
    fut_matrix = []

    for idx, an in enumerate(top_analogs):
        clr = palette[idx % len(palette)]
        past_y = list(an["past_path_pct"])
        fut_y = list(an["fut_path_pct"])
        full_y = past_y + fut_y[1:]
        fut_matrix.append(fut_y)

        lbl = f"{an['jalali_end']} ({_ltr_pct(an['next_pct'], 1)})"
        fig.add_trace(
            go.Scatter(
                x=x_full,
                y=full_y,
                mode="lines",
                name=lbl,
                line=dict(color=clr, width=1.6, dash="dot" if idx >= 2 else "solid"),
                opacity=0.78,
                hovertemplate=f"<b>{an['jalali_end']}</b> (شباهت {to_fa(an['sim'])}٪)<br>روز %{{x:+d}}: <b>%{{y:+.2f}}%</b><extra></extra>",
            )
        )

    # میانه مسیر ۲ هفته آینده در ۴ دوره مشابه + برچسب عدد پایانی
    if fut_matrix:
        med_fut = np.median(np.array(fut_matrix, dtype=float), axis=0)
        end_med_pct = float(med_fut[-1])
        fig.add_trace(
            go.Scatter(
                x=x_fut,
                y=med_fut,
                mode="lines+markers",
                name=f"میانه ۴ دوره ({_ltr_pct(end_med_pct, 1)})",
                line=dict(color="#f8fafc", width=2.4, dash="dash"),
                marker=dict(size=4.5, color="#f8fafc"),
                hovertemplate="<b>میانه ۴ دوره مشابه</b><br>روز +%{x}: <b>%{y:+.2f}%</b><extra></extra>",
            )
        )

    # مسیر ۲ هفته اخیر بازار (پررنگ با رنگ اصلی فلز)
    fig.add_trace(
        go.Scatter(
            x=x_past,
            y=list(cur_path),
            mode="lines+markers",
            name="مسیر ۲ هفته اخیر (امروز)",
            line=dict(color=meta["color"], width=3.2),
            marker=dict(size=5.5, color=meta["color"], line=dict(color=BG_PLOT, width=1)),
            hovertemplate="<b>۲ هفته اخیر (امروز)</b><br>روز %{x}: <b>%{y:+.2f}%</b><extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="مقایسه مسیر اخیر با ۴ دوره مشابه (۱۴۰۰ تا امروز)",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
            y=0.96,
            yanchor="top",
        ),
        height=348,
        margin=dict(l=46, r=14, t=58, b=74),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(
            range=[-10.4, 10.4],
            showgrid=False,
            tickmode="array",
            tickvals=[-10, -5, 0, 5, 10],
            ticktext=["۱۰-", "۵-", "امروز", "۵+", "۱۰+"],
            tickfont=dict(size=10, color=TXT_MUT),
            automargin=True,
        ),
        yaxis=dict(
            gridcolor=GRID_CLR,
            ticksuffix="%",
            tickformat="+.1f",
            side="left",
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.19,
            xanchor="center",
            x=0.5,
            font=dict(size=9.5, color=TXT_SUB),
        ),
        hovermode="x unified",
        dragmode=False,
    )
    return fig


# ==============================================================================
# 4. نمودار میله‌ای سابقه فصلی ۱۵ ساله (خوانایی کامل روی موبایل بدون تداخل سال‌ها)
# ==============================================================================
def chart_seasonality_15y(res: Dict) -> go.Figure:
    """بازده ۱۰ روز معاملاتی آینده در همین بازه تقویمی طی ۱۰ تا ۱۵ سال گذشته."""
    seas = res["seasonality"]
    records = seas.get("records", [])

    fig = go.Figure()
    if not records:
        fig.update_layout(
            height=275,
            paper_bgcolor=BG_PAPER,
            plot_bgcolor=BG_PLOT,
            annotations=[
                dict(
                    text="داده فصلی کافی برای این تاریخ یافت نشد",
                    showarrow=False,
                    font=dict(color=TXT_MUT, family=FONT_FAMILY, size=12),
                )
            ],
        )
        return fig

    years_fa = [to_fa(r["jy"]) for r in records]
    rets = [float(r["next_pct"]) for r in records]
    colors = [UP_SOFT if v > 0 else DN_SOFT for v in rets]
    hovers = [
        f"<b>سال {to_fa(r['jy'])}</b> ({r['gy']})<br>"
        f"تغییر ۲ هفته قبل: {_ltr_pct(r['past_pct'], 2)}<br>"
        f"تغییر ۲ هفته بعد: <b>{_ltr_pct(r['next_pct'], 2)}</b>"
        for r in records
    ]

    fig.add_trace(
        go.Bar(
            x=years_fa,
            y=rets,
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.1f}%" for v in rets],
            textposition="outside",
            textfont=dict(size=9, color=TXT_SUB, family=FONT_FAMILY),
            cliponaxis=False,
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    med = float(seas["median_ret"])
    fig.add_hline(y=0.0, line_width=1.0, line_color=ZERO_CLR)
    fig.add_hline(
        y=med,
        line_width=1.35,
        line_dash="dash",
        line_color=WARN_CLR,
    )

    # قرار دادن برچسب میانه در گوشه بالای نمودار تا هرگز روی میله‌ها نیفتد
    fig.add_annotation(
        x=0.01,
        y=0.98,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="top",
        text=f" میانه {to_fa(seas['n_years'])} ساله: {_ltr_pct(med, 2)} ",
        showarrow=False,
        font=dict(size=10, color=WARN_CLR, family=FONT_FAMILY),
        bgcolor="rgba(8, 14, 26, 0.90)",
        bordercolor="rgba(245, 158, 11, 0.55)",
        borderwidth=0.9,
        borderpad=3,
    )

    y_abs = max(abs(min(rets)), abs(max(rets)), 1.5)
    fig.update_layout(
        title=dict(
            text=f"تغییر قیمت در همین ۲ هفته طی {to_fa(seas['n_years'])} سال گذشته",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=310,
        margin=dict(l=44, r=14, t=44, b=54),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(
            type="category",
            showgrid=False,
            tickangle=-45,
            tickfont=dict(size=9.5, color=TXT_MUT),
            automargin=True,
        ),
        yaxis=dict(
            range=[-y_abs * 1.32, y_abs * 1.38],
            gridcolor=GRID_CLR,
            ticksuffix="%",
            tickformat="+.0f",
            side="left",
            automargin=True,
        ),
        dragmode=False,
    )
    return fig


# ==============================================================================
# 5. نمودارهای تب ممیزی و دقت مدل (Walk-Forward Audit & Equity)
# ==============================================================================
def chart_walk_forward_brier(audit_df: pd.DataFrame, metal_label: str, color: str) -> go.Figure:
    """روند Walk-Forward Brier Score تجمعی با ناحیه‌بندی سبز/قرمز نسبت به مرز ۰.۲۵۰۰."""
    fig = go.Figure()
    if audit_df is None or audit_df.empty:
        fig.update_layout(height=280, paper_bgcolor=BG_PAPER, plot_bgcolor=BG_PLOT)
        return fig

    y_vals = audit_df["cum_brier"].values
    y_lo = min(0.185, float(np.min(y_vals)) - 0.015)
    y_hi = max(0.275, float(np.max(y_vals)) + 0.015)

    # ناحیه مطلوب (بهتر از شانس) زیر 0.2500 و ناحیه ضعیف بالای 0.2500
    fig.add_hrect(y0=y_lo, y1=0.25, fillcolor="rgba(16, 185, 129, 0.045)", line_width=0, layer="below")
    fig.add_hrect(y0=0.25, y1=y_hi, fillcolor="rgba(239, 68, 68, 0.045)", line_width=0, layer="below")

    fig.add_hline(
        y=0.25,
        line_width=1.4,
        line_dash="dash",
        line_color="rgba(248, 113, 113, 0.80)",
        annotation_text=" مرز پرتاب سکه (0.250) ",
        annotation_position="top left",
        annotation_font=dict(size=9.5, color="#fca5a5", family=FONT_FAMILY),
        annotation_bgcolor="rgba(8, 14, 26, 0.85)",
    )

    hover = [
        f"<b>{j}</b> ({d.strftime('%Y-%m-%d')})<br>"
        f"خطای تجمعی (Brier): <b>{cb:.4f}</b><br>"
        f"احتمال مدل: {p*100:.1f}% | نتیجه: {'صعود' if y == 1 else 'نزول'} ({ret:+.2f}%)"
        for j, d, cb, p, y, ret in zip(
            audit_df["jalali"],
            audit_df["date"],
            audit_df["cum_brier"],
            audit_df["p_pred"],
            audit_df["y_true"],
            audit_df["fwd_ret_pct"],
        )
    ]

    fig.add_trace(
        go.Scatter(
            x=audit_df["date"],
            y=audit_df["cum_brier"],
            mode="lines",
            name="Brier تجمعی",
            line=dict(color=color, width=2.4),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(color, 0.09),
            text=hover,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"روند خطای مدل در گذشته (Brier) — {metal_label}",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=300,
        margin=dict(l=52, r=14, t=44, b=36),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(showgrid=False, automargin=True),
        yaxis=dict(
            range=[y_lo, y_hi],
            gridcolor=GRID_CLR,
            tickformat=".3f",
            side="left",
            automargin=True,
        ),
        showlegend=False,
        hovermode="x",
        dragmode=False,
    )
    return fig


def chart_walk_forward_equity(audit_df: pd.DataFrame, metal_label: str, color: str) -> go.Figure:
    """
    منحنی سرمایه تجمعی خالص (پس از کارمزد) در آزمون برون‌نمونه‌ای Walk-Forward
    همراه با خط مبنای ۱۰۰ و هاور فارسی شامل تاریخ جلالی، بازده تجمعی و افت از سقف (Drawdown).
    """
    fig = go.Figure()
    if audit_df is None or audit_df.empty:
        fig.update_layout(
            height=300,
            paper_bgcolor=BG_PAPER,
            plot_bgcolor=BG_PLOT,
            annotations=[
                dict(
                    text="داده کافی برای ترسیم منحنی سرمایه یافت نشد",
                    showarrow=False,
                    font=dict(color=TXT_MUT, family=FONT_FAMILY, size=11.5),
                )
            ],
        )
        return fig

    df = audit_df.copy()

    # استخراج یا محاسبه ایمن منحنی سرمایه خالص بر مبنای ۱۰۰
    eq_col = next(
        (c for c in ("equity_net", "net_equity", "cum_equity_net", "equity", "cum_equity") if c in df.columns),
        None,
    )
    if eq_col is not None:
        equity = df[eq_col].astype(float).values
        if len(equity) > 0 and 0.2 <= equity[0] <= 2.5:
            equity = equity * 100.0
    else:
        ret_col = next(
            (c for c in ("net_ret_pct", "strat_ret_net_pct", "strat_ret_pct") if c in df.columns),
            None,
        )
        if ret_col is not None:
            net_ret_pct = df[ret_col].astype(float).fillna(0.0).values
        else:
            p_pred = df["p_pred"].astype(float).values
            fwd_ret = df["fwd_ret_pct"].astype(float).fillna(0.0).values
            signal = np.where(p_pred > 0.52, 1.0, np.where(p_pred < 0.48, -1.0, 0.0))
            fee_pct = 0.10  # 10bps کارمزد رفت‌وبرگشت در هر سیگنال فعال
            net_ret_pct = signal * fwd_ret - np.abs(signal) * fee_pct
        equity = 100.0 * np.cumprod(1.0 + net_ret_pct / 100.0)

    # بازده تجمعی و افت از سقف (Drawdown) با در نظر گرفتن مبنای ۱۰۰
    cum_ret_pct = equity - 100.0
    peaks = np.maximum.accumulate(np.insert(equity, 0, 100.0))[1:]
    if "drawdown_pct" in df.columns:
        dd_raw = df["drawdown_pct"].astype(float).values
        drawdown_pct = -np.abs(dd_raw)
    elif "dd_pct" in df.columns:
        dd_raw = df["dd_pct"].astype(float).values
        drawdown_pct = -np.abs(dd_raw)
    else:
        drawdown_pct = (equity / np.maximum(peaks, 1e-9) - 1.0) * 100.0

    dates = pd.to_datetime(df["date"])
    if "jalali" in df.columns:
        jalali_strs = df["jalali"].astype(str).tolist()
    else:
        jalali_strs = [date_to_jalali_str(d.date()) for d in dates]

    y_min = min(98.0, float(np.min(equity)))
    y_max = max(102.0, float(np.max(equity)))
    y_span = max(y_max - y_min, 4.0)
    y_lo = y_min - y_span * 0.12
    y_hi = y_max + y_span * 0.16

    # تفکیک لطیف ناحیه سود (بالای ۱۰۰) و زیان (زیر ۱۰۰)
    fig.add_hrect(y0=100.0, y1=y_hi, fillcolor="rgba(16, 185, 129, 0.035)", line_width=0, layer="below")
    fig.add_hrect(y0=y_lo, y1=100.0, fillcolor="rgba(239, 68, 68, 0.035)", line_width=0, layer="below")

    # خط مبنای ۱۰۰
    fig.add_hline(
        y=100.0,
        line_width=1.35,
        line_dash="dash",
        line_color="rgba(148, 163, 184, 0.58)",
        annotation_text=" مبنای ۱۰۰ ",
        annotation_position="bottom left",
        annotation_font=dict(size=9.5, color=TXT_SUB, family=FONT_FAMILY),
        annotation_bgcolor="rgba(8, 14, 26, 0.85)",
    )

    hover = [
        f"<b>{j}</b> ({d.strftime('%Y-%m-%d')})<br>"
        f"شاخص سرمایه خالص: <b>{to_fa(f'{eq:.1f}')}</b><br>"
        f"بازده تجمعی: <b>{_ltr_pct(cr, 2)}</b><br>"
        f"افت از سقف (Drawdown): <b>{_ltr_pct(dd, 2)}</b>"
        for j, d, eq, cr, dd in zip(jalali_strs, dates, equity, cum_ret_pct, drawdown_pct)
    ]

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=equity,
            mode="lines",
            name="سرمایه خالص",
            line=dict(color=color, width=2.4),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(color, 0.09),
            text=hover,
            hoverinfo="text",
        )
    )

    # نقطه پایانی منحنی سرمایه
    final_eq = float(equity[-1])
    final_ret = float(cum_ret_pct[-1])
    max_dd = float(np.min(drawdown_pct))

    fig.add_trace(
        go.Scatter(
            x=[dates.iloc[-1]],
            y=[final_eq],
            mode="markers",
            marker=dict(size=7.5, color=color, line=dict(color="#f8fafc", width=1.5)),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # نشان خلاصه عملکرد خالص و حداکثر افت در گوشه بالا چپ
    summary_clr = UP_CLR if final_ret >= 0 else DN_CLR
    fig.add_annotation(
        x=0.01,
        y=0.98,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="top",
        text=f" بازده خالص: {_ltr_pct(final_ret, 1)}  |  حداکثر افت: {_ltr_pct(max_dd, 1)} ",
        showarrow=False,
        font=dict(size=9.8, color=summary_clr, family=FONT_FAMILY),
        bgcolor="rgba(8, 14, 26, 0.90)",
        bordercolor=_hex_to_rgba(summary_clr, 0.50),
        borderwidth=0.9,
        borderpad=3,
    )

    fig.update_layout(
        title=dict(
            text=f"منحنی سرمایه خالص برون‌نمونه‌ای (پس از کارمزد) — {metal_label}",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=305,
        margin=dict(l=52, r=14, t=44, b=36),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(showgrid=False, automargin=True),
        yaxis=dict(
            range=[y_lo, y_hi],
            gridcolor=GRID_CLR,
            tickformat=".0f",
            side="left",
            automargin=True,
        ),
        showlegend=False,
        hovermode="x",
        dragmode=False,
    )
    return fig


def chart_calibration_reliability(cal_df: pd.DataFrame, color: str) -> go.Figure:
    """
    نمودار صداقت احتمالات (کالیبراسیون): احتمال پیش‌بینی‌شده مدل در برابر تحقق واقعی
    با بازه محورهای پویا (حداقل [15, 85] و گسترش خودکار تا [0, 100]).
    """
    fig = go.Figure()
    if cal_df is None or cal_df.empty:
        fig.update_layout(height=300, paper_bgcolor=BG_PAPER, plot_bgcolor=BG_PLOT)
        return fig

    x_vals = cal_df["mean_pred"].astype(float).values
    y_vals = cal_df["actual_up"].astype(float).values
    data_min = float(min(np.min(x_vals), np.min(y_vals)))
    data_max = float(max(np.max(x_vals), np.max(y_vals)))

    # بازه پویا: حداقل [15, 85] و گسترش خودکار تا [0, 100] برای جلوگیری از بیرون‌زدگی نقاط و برچسب n
    axis_lo = 15.0 if data_min >= 20.0 else max(0.0, float(np.floor((data_min - 6.0) / 5.0) * 5.0))
    axis_hi = 85.0 if data_max <= 78.0 else min(100.0, float(np.ceil((data_max + 9.0) / 5.0) * 5.0))

    # باند تلورانس ±5% پیرامون خط کالیبراسیون ایده‌آل در تمام بازه پویا
    fig.add_trace(
        go.Scatter(
            x=[axis_lo, axis_hi, axis_hi, axis_lo],
            y=[
                min(100.0, axis_lo + 5.0),
                min(100.0, axis_hi + 5.0),
                max(0.0, axis_hi - 5.0),
                max(0.0, axis_lo - 5.0),
            ],
            fill="toself",
            fillcolor="rgba(148, 163, 184, 0.06)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # خط کالیبراسیون ایده‌آل y = x
    fig.add_trace(
        go.Scatter(
            x=[axis_lo, axis_hi],
            y=[axis_lo, axis_hi],
            mode="lines",
            name="کالیبراسیون ایده‌آل",
            line=dict(color="rgba(148, 163, 184, 0.45)", width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )

    counts = cal_df["count"].values.astype(float)
    max_c = max(float(np.max(counts)), 1.0)
    sizes = [8.0 + 8.0 * (c / max_c) for c in counts]
    text_positions = ["bottom center" if y > axis_hi - 7.5 else "top center" for y in y_vals]

    hover = [
        f"بازه احتمال {b}<br>"
        f"میانگین پیش‌بینی مدل: <b>{mp:.1f}%</b><br>"
        f"تحقق واقعی رشد: <b>{au:.1f}%</b><br>"
        f"تعداد نمونه: {to_fa(int(cnt))}"
        for b, mp, au, cnt in zip(cal_df["bin"], cal_df["mean_pred"], cal_df["actual_up"], cal_df["count"])
    ]

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines+markers+text",
            name="عملکرد واقعی مدل",
            line=dict(color=color, width=2.4),
            marker=dict(size=sizes, color=color, line=dict(color=BG_PLOT, width=1.5)),
            text=[f"n={to_fa(int(c))}" for c in cal_df["count"]],
            textposition=text_positions,
            textfont=dict(size=9.5, color=TXT_SUB, family=FONT_FAMILY),
            cliponaxis=False,
            hovertext=hover,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(
            text="میزان صداقت احتمالات مدل (کالیبراسیون)",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=300,
        margin=dict(l=48, r=14, t=44, b=44),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(
            title="احتمال اعلام‌شده توسط مدل (٪)",
            range=[axis_lo, axis_hi],
            gridcolor=GRID_CLR,
            ticksuffix="%",
            automargin=True,
        ),
        yaxis=dict(
            title="تحقق واقعی در بازار (٪)",
            range=[axis_lo, axis_hi],
            gridcolor=GRID_CLR,
            ticksuffix="%",
            side="left",
            automargin=True,
        ),
        showlegend=False,
        dragmode=False,
    )
    return fig


def chart_feature_weights(weights: Dict[str, float]) -> go.Figure:
    """نمودار افقی اثر عوامل کلان، تکنیکال و تاریخی در تصمیم مدل (با ارتفاع پویا)."""
    items = sorted(weights.items(), key=lambda kv: abs(kv[1]))
    labels = [
        PLAIN_FEATURE_LABELS.get(k, FEATURE_LABELS_FA.get(k, k))
        for k, _ in items
    ]
    vals = [float(v) for _, v in items]
    colors = [UP_SOFT if v >= 0 else DN_SOFT for v in vals]
    dynamic_height = max(300, 31 * len(items) + 68)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            textfont=dict(size=10, color=TXT_SUB, family=FONT_FAMILY),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>ضریب اثر در مدل: <b>%{x:+.4f}</b><extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.0, line_color=ZERO_CLR)

    x_abs = max((abs(v) for v in vals), default=0.15)
    fig.update_layout(
        title=dict(
            text="سهم و جهت اثرگذاری عوامل در تصمیم مدل (سبز: حامی رشد · قرمز: فشار نزولی)",
            font=dict(size=12, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=dynamic_height,
        margin=dict(l=38, r=14, t=44, b=34),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(
            range=[-x_abs * 1.38, x_abs * 1.38],
            gridcolor=GRID_CLR,
            tickformat="+.2f",
            automargin=True,
        ),
        yaxis=dict(
            showgrid=False,
            side="right",
            automargin=True,
            dtick=1,
            tickfont=dict(size=10.5, color=TXT_SUB, family=FONT_FAMILY),
        ),
        showlegend=False,
        dragmode=False,
    )
    return fig


# ==============================================================================
# 9. نمودار سفر در زمان: مقایسه پیش‌بینی صفر-نشت در تاریخ دلخواه با واقعیت ۱۰ روز بعد
# ==============================================================================
def chart_time_machine_verification(sim_res: Dict) -> go.Figure:
    """
    نمایش بصری آزمون تاریخی روی هر تاریخ دلخواه (بدون نگاه به آینده):
    - کندل‌های ۲ هفته قبل از تاریخ انتخابی (x = -10..0)
    - مخروط احتمالی ۶۸٪/۹۵٪ و مسیر میانه پیش‌بینی‌شده توسط مدل در آن روز (x = 0..+10)
    - خط سطح ابطال پیش‌بینی‌شده
    - کندل‌های واقعی بازار در ۱۰ روز بعد (x = +1..+10) برای مقایسه عینی با واقعیت
    """
    meta = sim_res["meta"]
    pw = sim_res["past_2w_df"]
    act_df = sim_res["actual_next_2w_df"]
    proj = sim_res["projection"]
    cone = proj["cone"]
    lvls = proj["levels"]
    dec = int(meta["dec"])
    accent = meta["color"]

    n_past = len(pw)
    x_past = list(range(-(n_past - 1), 1))
    x_fut = list(range(0, len(cone["mid"])))

    # کندل‌های واقعی ۱۰ روز بعد (از روز +۱ تا +۱۰)
    act_fut = act_df.iloc[1:]
    x_act = list(range(1, len(act_fut) + 1))

    fig = go.Figure()

    fig.add_vrect(
        x0=0,
        x1=max(x_fut[-1], len(x_act)) + 0.35,
        fillcolor="rgba(56, 189, 248, 0.035)",
        line_width=0,
        layer="below",
    )

    # بازه ۹۵٪ پیش‌بینی‌شده
    fig.add_trace(
        go.Scatter(
            x=x_fut + x_fut[::-1],
            y=cone["ci95_high"] + cone["ci95_low"][::-1],
            fill="toself",
            fillcolor=_hex_to_rgba(accent, 0.08),
            line=dict(color=_hex_to_rgba(accent, 0.22), width=0.8, dash="dot"),
            name="بازه ۹۵٪ پیش‌بینی‌شده",
            hoverinfo="skip",
        )
    )

    # بازه ۶۸٪ پیش‌بینی‌شده
    fig.add_trace(
        go.Scatter(
            x=x_fut + x_fut[::-1],
            y=cone["ci68_high"] + cone["ci68_low"][::-1],
            fill="toself",
            fillcolor=_hex_to_rgba(accent, 0.18),
            line=dict(color=_hex_to_rgba(accent, 0.40), width=0.9),
            name="بازه ۶۸٪ پیش‌بینی‌شده",
            hoverinfo="skip",
        )
    )

    # مسیر میانه پیش‌بینی‌شده
    fig.add_trace(
        go.Scatter(
            x=x_fut,
            y=cone["mid"],
            mode="lines",
            name="میانه پیش‌بینی مدل",
            line=dict(color=accent, width=2.2, dash="dash"),
            hovertemplate="روز +%{x}<br>میانه پیش‌بینی: <b>$%{y:,.2f}</b><extra></extra>",
        )
    )

    # کندل‌های واقعی ۲ هفته قبل از تاریخ مرجع
    fig.add_trace(
        go.Candlestick(
            x=x_past,
            open=pw["Open"].values,
            high=pw["High"].values,
            low=pw["Low"].values,
            close=pw["Close"].values,
            increasing=dict(line=dict(color="rgba(148, 163, 184, 0.78)", width=1.2), fillcolor="rgba(148, 163, 184, 0.35)"),
            decreasing=dict(line=dict(color="rgba(100, 116, 139, 0.78)", width=1.2), fillcolor="rgba(100, 116, 139, 0.35)"),
            name="۲ هفته قبل (داده ورودی مدل)",
        )
    )

    # کندل‌های واقعی بازار در ۱۰ روز بعد (تست عینی واقعیت!)
    if not act_fut.empty:
        act_hover = [
            f"<b>{date_to_jalali_str(d.date())}</b> (روز +{idx})<br>"
            f"واقعیت بازار — بسته: <b>{_ltr_usd(cl, dec)}</b><br>"
            f"بالا: {_ltr_usd(hi, dec)} | پایین: {_ltr_usd(lo, dec)}"
            for idx, (d, hi, lo, cl) in enumerate(
                zip(act_fut.index, act_fut["High"].values, act_fut["Low"].values, act_fut["Close"].values),
                start=1,
            )
        ]
        fig.add_trace(
            go.Candlestick(
                x=x_act,
                open=act_fut["Open"].values,
                high=act_fut["High"].values,
                low=act_fut["Low"].values,
                close=act_fut["Close"].values,
                increasing=dict(line=dict(color=UP_CLR, width=1.6), fillcolor="rgba(16, 185, 129, 0.78)"),
                decreasing=dict(line=dict(color=DN_CLR, width=1.6), fillcolor="rgba(239, 68, 68, 0.78)"),
                name="واقعیت واقعی ۱۰ روز بعد",
                text=act_hover,
                hoverinfo="text",
            )
        )

    # خط تاریخ مرجع (x=0) و خط ابطال
    fig.add_vline(x=0, line_width=1.4, line_dash="dot", line_color="rgba(248, 250, 252, 0.55)")
    inv_val = float(lvls["invalidation"])
    fig.add_hline(
        y=inv_val,
        line_width=1.2,
        line_dash="dashdot",
        line_color="rgba(248, 113, 113, 0.85)",
        annotation_text=f" مرز ابطال {_ltr_usd(inv_val, dec)} ",
        annotation_position="bottom right",
        annotation_font=dict(size=9.5, color="#fca5a5", family=FONT_FAMILY),
        annotation_bgcolor="rgba(8, 14, 26, 0.88)",
    )

    fig.add_annotation(
        x=x_past[len(x_past) // 2],
        y=1.015,
        xref="x",
        yref="paper",
        yanchor="bottom",
        text="داده دیده‌شده توسط مدل",
        showarrow=False,
        font=dict(size=9.5, color=TXT_MUT, family=FONT_FAMILY),
    )
    fig.add_annotation(
        x=5,
        y=1.015,
        xref="x",
        yref="paper",
        yanchor="bottom",
        text="مخروط پیش‌بینی مدل در برابر واقعیت ۱۰ روز بعد",
        showarrow=False,
        font=dict(size=9.5, color=ACCENT_CLR, family=FONT_FAMILY),
    )

    all_y = (
        list(pw["High"].values)
        + list(pw["Low"].values)
        + list(act_df["High"].values)
        + list(act_df["Low"].values)
        + cone["ci95_high"]
        + cone["ci95_low"]
        + [inv_val]
    )
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    pad = max((y_max - y_min) * 0.11, 1e-4)

    fig.update_layout(
        title=dict(
            text=f"آزمون سفر در زمان — {meta['short']} از تاریخ {sim_res['anchor_jalali']} تا {sim_res['actual_end_jalali']}",
            font=dict(size=12.8, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
            y=0.96,
            yanchor="top",
        ),
        height=385,
        margin=dict(l=54, r=14, t=58, b=58),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(
            range=[x_past[0] - 0.5, max(x_fut[-1], len(x_act)) + 0.5],
            showgrid=False,
            rangeslider=dict(visible=False),
            tickmode="array",
            tickvals=[x_past[0], 0, 5, 10],
            ticktext=["۱۰- روز", f"مبنا ({sim_res['anchor_jalali']})", "+۵ روز", f"+۱۰ روز ({sim_res['actual_end_jalali']})"],
            tickfont=dict(size=9.8, color=TXT_MUT),
            automargin=True,
        ),
        yaxis=dict(
            range=[y_min - pad, y_max + pad],
            gridcolor=GRID_CLR,
            tickprefix="$",
            tickformat=_tick_format_for_metal(sim_res["m"]),
            side="left",
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=9.5, color=TXT_SUB),
        ),
        hovermode="x",
        dragmode=False,
    )
    return fig


# ==============================================================================
# 10. نمودار جدول مرجع اطمینان تجربی Walk-Forward به تفکیک رژیم بازار
# ==============================================================================
def chart_regime_confidence_bars(lookup: Dict, metal_label: str, color: str) -> go.Figure:
    """نمایش نرخ اعتماد تجربی واقعی Walk-Forward در کل تاریخچه، ۲۰ دوره اخیر و رژیم‌های بازار."""
    fig = go.Figure()
    if not lookup or int(lookup.get("n_total", 0)) == 0:
        fig.update_layout(height=260, paper_bgcolor=BG_PAPER, plot_bgcolor=BG_PLOT)
        return fig

    rows = []
    ov = lookup.get("overall") or {}
    rec = lookup.get("recent_20") or {}
    by_r = lookup.get("by_tech_regime") or {}

    rows.append(("کل تاریخچه (Walk-Forward)", float(ov.get("empirical_confidence_pct", 50.0)), int(ov.get("n", 0))))
    rows.append(("۲۰ دوره اخیر (Model Drift)", float(rec.get("empirical_confidence_pct", 50.0)), int(rec.get("n", 0))))
    for rk, r_lbl in (("trending", "رژیم رونددار (Trending)"), ("ranging", "رژیم رنج (Ranging)"), ("shock", "رژیم شوک (Shock)")):
        st_r = by_r.get(rk) or {}
        if int(st_r.get("n", 0)) > 0:
            rows.append((r_lbl, float(st_r.get("empirical_confidence_pct", 50.0)), int(st_r.get("n", 0))))

    labels = [f"{lbl} (n={to_fa(n)})" for (lbl, _, n) in rows][::-1]
    vals = [v for (_, v, _) in rows][::-1]
    colors = [UP_SOFT if v >= 55.0 else (WARN_CLR if v >= 49.0 else DN_SOFT) for v in vals]

    fig.add_trace(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{to_fa(f'{v:.1f}')}٪" for v in vals],
            textposition="outside",
            textfont=dict(size=10, color=TXT_SUB, family=FONT_FAMILY),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>اعتماد تجربی واقعی: <b>%{x:.1f}%</b><extra></extra>",
        )
    )
    fig.add_vline(
        x=50.0,
        line_width=1.3,
        line_dash="dash",
        line_color="rgba(248, 113, 113, 0.75)",
        annotation_text=" مرز ۵۰٪ ",
        annotation_position="top right",
        annotation_font=dict(size=9.5, color="#fca5a5", family=FONT_FAMILY),
    )

    fig.update_layout(
        title=dict(
            text=f"جدول مرجع اعتماد تجربی به تفکیک رژیم بازار — {metal_label}",
            font=dict(size=12.3, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=max(260, 44 * len(rows) + 75),
        margin=dict(l=38, r=14, t=46, b=34),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10, color=TXT_MUT),
        hoverlabel=HOVER_STYLE,
        xaxis=dict(range=[0, 100], gridcolor=GRID_CLR, ticksuffix="%", automargin=True),
        yaxis=dict(showgrid=False, side="right", automargin=True, tickfont=dict(size=10.5, color=TXT_SUB, family=FONT_FAMILY)),
        showlegend=False,
        dragmode=False,
    )
    return fig
