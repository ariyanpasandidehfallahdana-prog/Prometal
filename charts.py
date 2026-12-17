# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v9.2 — Executive Charts Edition
"""
charts.py
نمودارهای تعاملی، مینیمال و سازمانی Plotly (Obsidian Executive Theme · Mobile-First RTL)
برای MetalsPro Quant v9.2:
1. chart_price_and_cone: کندل‌های ۲ هفته اخیر + مخروط محدوده احتمالی ۶۸٪/۹۵٪ + سطوح کلیدی ضدهم‌پوشانی
2. chart_analog_overlay: مقایسه مسیر اخیر با ۴ دوره مشابه (۱۴۰۰ تا امروز) + مسیر ۲ هفته بعد و میانه
3. chart_seasonality_15y: تغییر قیمت در همین ۲ هفته طی ۱۵ سال گذشته با محور خوانای موبایل
4. chart_walk_forward_brier: روند خطای مدل در گذشته با تفکیک بصری ناحیه مطلوب و نامطلوب
5. chart_calibration_reliability: نمودار صداقت احتمالات (کالیبراسیون) با باند خطای مجاز
6. chart_feature_weights: وزن عوامل مؤثر در تصمیم مدل با ارتفاع پویا و برچسب‌های روان
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from jalali_utils import date_to_jalali_str, fmt_dec, to_fa
from quant_engine import FEATURE_LABELS_FA

# ==============================================================================
# پالت رنگی هماهنگ با Obsidian Executive Theme در app.py v9.2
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
    "etf_flow_20d": "جریان نقدینگی ETFها",
    "comex_lme_spread": "شکاف قیمتی COMEX و LME",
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


# ==============================================================================
# 1. نمودار ۲ هفته اخیر + مخروط محدوده احتمالی ۲ هفته آینده (۶۸٪ و ۹۵٪)
# ==============================================================================
def chart_price_and_cone(res: Dict) -> go.Figure:
    """
    نمودار اجرایی یکپارچه (بدون شکاف تعطیلات):
    - نیمه چپ (x = -10..0): کندل‌های واقعی ۲ هفته اخیر
    - نیمه راست (x = 0..+10): محدوده احتمالی ۹۵٪ و ۶۸٪ (با تعدیل دم ضخیم) + مسیر میانه مدل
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

    # برچسب‌های لطیف بالای دو ناحیه گذشته و آینده
    fig.add_annotation(
        x=x_past[len(x_past) // 2],
        y=1.02,
        xref="x",
        yref="paper",
        text="۲ هفته گذشته",
        showarrow=False,
        font=dict(size=9.5, color=TXT_MUT, family=FONT_FAMILY),
    )
    fig.add_annotation(
        x=x_fut[len(x_fut) // 2],
        y=1.02,
        xref="x",
        yref="paper",
        text="۲ هفته آینده" + (" (تعدیل دم ضخیم)" if is_fat_tail else ""),
        showarrow=False,
        font=dict(size=9.5, color=ACCENT_CLR, family=FONT_FAMILY),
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

    # بازه عمودی متوازن با فضای تنفس بالا و پایین
    all_y = (
        list(pw["High"].values)
        + list(pw["Low"].values)
        + cone["ci95_high"]
        + cone["ci95_low"]
        + [s1_val, r1_val, inv_val]
    )
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    pad = max((y_max - y_min) * 0.10, 1e-4)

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
        ),
        height=375,
        margin=dict(l=54, r=14, t=54, b=58),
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
            range=[y_min - pad, y_max + pad],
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
# 2. نمودار مقایسه مسیر اخیر با ۴ دوره مشابه (۱۴۰۰ تا امروز) + ۲ هفته بعد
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

    fig.add_annotation(
        x=-5,
        y=1.03,
        xref="x",
        yref="paper",
        text="۲ هفته گذشته",
        showarrow=False,
        font=dict(size=9.5, color=TXT_MUT, family=FONT_FAMILY),
    )
    fig.add_annotation(
        x=5,
        y=1.03,
        xref="x",
        yref="paper",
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
        ),
        height=340,
        margin=dict(l=46, r=14, t=52, b=74),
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
# 3. نمودار میله‌ای سابقه فصلی ۱۵ ساله (خوانایی کامل روی موبایل بدون تداخل سال‌ها)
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
# 4. نمودارهای تب ممیزی و دقت مدل (Walk-Forward Audit)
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


def chart_calibration_reliability(cal_df: pd.DataFrame, color: str) -> go.Figure:
    """نمودار صداقت احتمالات (کالیبراسیون): احتمال پیش‌بینی‌شده مدل در برابر تحقق واقعی."""
    fig = go.Figure()
    if cal_df is None or cal_df.empty:
        fig.update_layout(height=300, paper_bgcolor=BG_PAPER, plot_bgcolor=BG_PLOT)
        return fig

    # باند تلورانس ±5% پیرامون خط کالیبراسیون ایده‌آل
    fig.add_trace(
        go.Scatter(
            x=[20, 80, 80, 20],
            y=[25, 85, 75, 15],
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
            x=[20, 80],
            y=[20, 80],
            mode="lines",
            name="کالیبراسیون ایده‌آل",
            line=dict(color="rgba(148, 163, 184, 0.45)", width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )

    counts = cal_df["count"].values.astype(float)
    max_c = max(float(np.max(counts)), 1.0)
    sizes = [8.0 + 8.0 * (c / max_c) for c in counts]

    hover = [
        f"بازه احتمال {b}<br>"
        f"میانگین پیش‌بینی مدل: <b>{mp:.1f}%</b><br>"
        f"تحقق واقعی رشد: <b>{au:.1f}%</b><br>"
        f"تعداد نمونه: {to_fa(int(cnt))}"
        for b, mp, au, cnt in zip(cal_df["bin"], cal_df["mean_pred"], cal_df["actual_up"], cal_df["count"])
    ]

    fig.add_trace(
        go.Scatter(
            x=cal_df["mean_pred"],
            y=cal_df["actual_up"],
            mode="lines+markers+text",
            name="عملکرد واقعی مدل",
            line=dict(color=color, width=2.4),
            marker=dict(size=sizes, color=color, line=dict(color=BG_PLOT, width=1.5)),
            text=[f"n={to_fa(int(c))}" for c in cal_df["count"]],
            textposition="top center",
            textfont=dict(size=9.5, color=TXT_SUB, family=FONT_FAMILY),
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
            range=[20, 80],
            gridcolor=GRID_CLR,
            ticksuffix="%",
            automargin=True,
        ),
        yaxis=dict(
            title="تحقق واقعی در بازار (٪)",
            range=[20, 80],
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
