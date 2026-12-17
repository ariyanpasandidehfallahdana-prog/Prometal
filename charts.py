# -*- coding: utf-8 -*-
"""
charts.py
نمودارهای تعاملی سازمانی Plotly (تم تیره مینیمال + فونت Vazirmatn + اعداد هم‌عرض)
برای MetalsPro Quant v9.1:
1. نمودار ۲ هفته اخیر (Candlestick/Price) + مخروط اطمینان ۲ هفته آینده (۶۸٪ و ۹۵٪ / تعدیل دم ضخیم) + سطوح کلیدی و ابطال بدون هم‌پوشانی
2. نمودار هم‌پوشان ۴ دوره شبیه‌ترین از ۱۴۰۰ تا T-15 و مسیر ۲ هفته بعد آن‌ها
3. نمودار میله‌ای بازده فصلی ۱۵ ساله با میانه تاریخی
4. نمودارهای تب شفافیت و ممیزی آماری (روند Walk-Forward Brier، کالیبراسیون و وزن ویژگی‌ها با ارتفاع پویا)
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from jalali_utils import date_to_jalali_str, fmt_dec, to_fa
from quant_engine import FEATURE_LABELS_FA

BG_PAPER = "#0c1424"
BG_PLOT = "#09101d"
GRID_CLR = "rgba(148, 163, 184, 0.11)"
TXT_MAIN = "#e2e8f0"
TXT_MUT = "#94a3b8"
UP_CLR = "#10b981"
DN_CLR = "#ef4444"
WARN_CLR = "#f59e0b"
FONT_FAMILY = "Vazirmatn, Tahoma, sans-serif"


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


# ==============================================================================
# 1. نمودار ۲ هفته اخیر + مخروط اطمینان ۶۸٪ و ۹۵٪ (۱۰ روز معاملاتی آینده)
# ==============================================================================
def chart_price_and_cone(res: Dict) -> go.Figure:
    """
    نمودار یکپارچه بدون شکاف تعطیلات:
    - نیمه چپ (x = -10..0): کندل‌های واقعی ۲ هفته اخیر
    - نیمه راست (x = 0..+10): مخروط اطمینان ۹۵٪ و ۶۸٪ (با پشتیبانی از تعدیل دم ضخیم) + مسیر میانه مورد انتظار مدل
    - خطوط ساختاری حمایت اول، مقاومت اول و سطح ابطال تحلیل با چیدمان ضدهم‌پوشانی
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
    x_past = list(range(-(n_past - 1), 1))  # مثلاً -10 .. 0
    x_fut = list(range(0, len(cone["mid"])))  # 0 .. +10

    past_dates_fa = [date_to_jalali_str(d.date(), short=True) for d in pw.index]
    past_dates_full = [date_to_jalali_str(d.date()) for d in pw.index]
    fut_dates_fa = [date_to_jalali_str(d, short=True) for d in cone["dates"]]
    fut_dates_full = [date_to_jalali_str(d) for d in cone["dates"]]

    ci95_name = "بازه ۹۵٪ (تعدیل دم ضخیم)" if is_fat_tail else "بازه اطمینان ۹۵٪"
    ci68_name = "بازه ۶۸٪ (تعدیل دم ضخیم)" if is_fat_tail else "بازه اطمینان ۶۸٪"

    fig = go.Figure()

    # پس‌زمینه ملایم برای ناحیه پیش‌بینی (آینده)
    fig.add_vrect(
        x0=0,
        x1=x_fut[-1],
        fillcolor="rgba(30, 41, 59, 0.28)",
        line_width=0,
        layer="below",
    )

    # باند اطمینان ۹۵٪
    fig.add_trace(
        go.Scatter(
            x=x_fut + x_fut[::-1],
            y=cone["ci95_high"] + cone["ci95_low"][::-1],
            fill="toself",
            fillcolor=_hex_to_rgba(accent, 0.10),
            line=dict(color="rgba(0,0,0,0)"),
            name=ci95_name,
            hoverinfo="skip",
        )
    )

    # باند اطمینان ۶۸٪
    fig.add_trace(
        go.Scatter(
            x=x_fut + x_fut[::-1],
            y=cone["ci68_high"] + cone["ci68_low"][::-1],
            fill="toself",
            fillcolor=_hex_to_rgba(accent, 0.24),
            line=dict(color="rgba(0,0,0,0)"),
            name=ci68_name,
            hoverinfo="skip",
        )
    )

    # مرزهای نامرئی/ظریف برای نمایش دقیق اعداد در هاور
    tail_note = " (تعدیل دم ضخیم)" if is_fat_tail else ""
    fut_hover = [
        f"<b>{dt_fa}</b> (روز +{h})<br>"
        f"میانه مدل: <b>${m:,.{dec}f}</b><br>"
        f"بازه ۶۸٪{tail_note}: ${l68:,.{dec}f} تا ${h68:,.{dec}f}<br>"
        f"بازه ۹۵٪{tail_note}: ${l95:,.{dec}f} تا ${h95:,.{dec}f}"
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
            marker=dict(size=4.5, color=accent),
            text=fut_hover,
            hoverinfo="text",
        )
    )

    # کندل‌های واقعی ۲ هفته گذشته
    candle_hover = [
        f"<b>{dt_fa}</b> ({d.strftime('%Y-%m-%d')})<br>"
        f"باز: ${o:,.{dec}f} | بالا: ${hi:,.{dec}f}<br>"
        f"پایین: ${lo:,.{dec}f} | بسته: <b>${cl:,.{dec}f}</b>"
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
            increasing=dict(line=dict(color=UP_CLR, width=1.4), fillcolor="rgba(16,185,129,0.55)"),
            decreasing=dict(line=dict(color=DN_CLR, width=1.4), fillcolor="rgba(239,68,68,0.55)"),
            name="کندل واقعی ۲ هفته اخیر",
            text=candle_hover,
            hoverinfo="text",
        )
    )

    # خط عمودی جداکننده امروز (x = 0)
    fig.add_vline(
        x=0,
        line_width=1.2,
        line_dash="dot",
        line_color="rgba(248, 250, 252, 0.45)",
    )

    # خطوط افقی مقاومت اول، حمایت اول و سطح ابطال با جلوگیری کامل از هم‌پوشانی برچسب‌ها
    r1_val = float(lvls["resistance_1"])
    s1_val = float(lvls["support_1"])
    inv_val = float(lvls["invalidation"])
    cur_price = float(pw["Close"].iloc[-1]) if len(pw) > 0 else float(cone["mid"][0])

    prox_thresh = 0.0035  # 0.35%
    close_r1_s1 = _rel_level_dist(r1_val, s1_val) < prox_thresh
    close_inv_r1 = _rel_level_dist(inv_val, r1_val) < prox_thresh
    close_inv_s1 = _rel_level_dist(inv_val, s1_val) < prox_thresh

    r1_is_close = close_r1_s1 or close_inv_r1
    s1_is_close = close_r1_s1 or close_inv_s1
    inv_is_close = close_inv_r1 or close_inv_s1

    inv_pos = "top right" if inv_val > cur_price else "bottom right"

    # تنظیم yshift ظریف در صورت نزدیکی کمتر از 0.35% بین دو سطح
    r1_yshift = 7 if r1_is_close else 0
    s1_yshift = -7 if s1_is_close else 0
    if inv_is_close:
        if close_inv_r1 and not close_inv_s1:
            inv_yshift = 7 if inv_val >= r1_val else -7
        elif close_inv_s1 and not close_inv_r1:
            inv_yshift = 7 if inv_val >= s1_val else -7
        else:
            inv_yshift = 7 if inv_val > cur_price else -7
    else:
        inv_yshift = 0

    level_specs = [
        (
            r1_val,
            "مقاومت ۱",
            "rgba(56, 189, 248, 0.70)",
            "#7dd3fc",
            "dot",
            "top left",
            r1_is_close,
            r1_yshift,
        ),
        (
            s1_val,
            "حمایت ۱",
            "rgba(52, 211, 153, 0.70)",
            "#6ee7b7",
            "dot",
            "bottom left",
            s1_is_close,
            s1_yshift,
        ),
        (
            inv_val,
            "سطح ابطال",
            "rgba(248, 113, 113, 0.85)",
            "#fca5a5",
            "dashdot",
            inv_pos,
            inv_is_close,
            inv_yshift,
        ),
    ]

    for y_val, lbl, line_clr, crisp_txt_clr, dsh, pos, is_close, yshift_px in level_specs:
        hline_kwargs = dict(
            y=y_val,
            line_width=1.15,
            line_dash=dsh,
            line_color=line_clr,
            annotation_text=f"{lbl}: ${fmt_dec(y_val, dec)}",
            annotation_position=pos,
            annotation_font=dict(
                size=10,
                color=crisp_txt_clr if is_close else line_clr,
                family=FONT_FAMILY,
            ),
            annotation_bgcolor="rgba(6, 10, 20, 0.86)" if is_close else "rgba(6, 10, 20, 0.72)",
            annotation_bordercolor=line_clr if is_close else "rgba(0, 0, 0, 0)",
            annotation_borderwidth=1 if is_close else 0,
            annotation_borderpad=3 if is_close else 2,
            annotation_yshift=yshift_px,
        )
        fig.add_hline(**hline_kwargs)

    # محاسبه بازه عمودی مناسب
    all_y = (
        list(pw["High"].values)
        + list(pw["Low"].values)
        + cone["ci95_high"]
        + cone["ci95_low"]
        + [s1_val, r1_val, inv_val]
    )
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    pad = max((y_max - y_min) * 0.08, 1e-4)

    # برچسب‌های تمیز و کم‌تراکم محور افقی
    tick_vals = [x_past[0], x_past[len(x_past) // 2], 0, 5, x_fut[-1]]
    tick_texts = [
        past_dates_fa[0],
        past_dates_fa[len(past_dates_fa) // 2],
        f"امروز ({past_dates_fa[-1]})",
        f"+۵ روز ({fut_dates_fa[5]})",
        f"+۱۰ روز ({fut_dates_fa[-1]})",
    ]

    title_text = f"مسیر واقعی ۲ هفته اخیر و مخروط اطمینان ۲ هفته آینده — {meta['short']}"
    if is_fat_tail:
        title_text += (
            f"<br><span style='font-size:10.5px;color:{WARN_CLR};'>"
            "مخروط اطمینان با تعدیل دم ضخیم (Fat-Tail Adjusted) محاسبه شده است"
            "</span>"
        )

    fig.update_layout(
        title=dict(
            text=title_text,
            font=dict(size=13.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=400 if is_fat_tail else 390,
        margin=dict(l=58, r=18, t=58 if is_fat_tail else 46, b=54),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=11, color=TXT_MUT),
        xaxis=dict(
            showgrid=False,
            rangeslider=dict(visible=False),
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_texts,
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
            y=-0.15,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5, color=TXT_MAIN),
        ),
        hovermode="x",
        dragmode=False,
    )
    return fig


# ==============================================================================
# 2. نمودار هم‌پوشان ۴ دوره شبیه‌ترین از ۱۴۰۰ + مسیر ۲ هفته بعد آن‌ها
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
    x_full = x_past + x_fut[1:]  # -10 .. +10

    fig = go.Figure()

    fig.add_vrect(
        x0=0,
        x1=10,
        fillcolor="rgba(30, 41, 59, 0.25)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(y=0.0, line_width=1.0, line_color="rgba(148, 163, 184, 0.35)")
    fig.add_vline(x=0, line_width=1.2, line_dash="dot", line_color="rgba(248, 250, 252, 0.5)")

    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fb7185"]
    fut_matrix = []

    for idx, an in enumerate(top_analogs):
        clr = palette[idx % len(palette)]
        past_y = list(an["past_path_pct"])
        fut_y = list(an["fut_path_pct"])
        full_y = past_y + fut_y[1:]
        fut_matrix.append(fut_y)

        lbl = f"{an['jalali_end']} (شباهت {to_fa(an['sim'])}٪ · بعد: {an['next_pct']:+.1f}٪)"
        fig.add_trace(
            go.Scatter(
                x=x_full,
                y=full_y,
                mode="lines",
                name=lbl,
                line=dict(color=clr, width=1.8, dash="dot" if idx >= 2 else "solid"),
                opacity=0.82,
                hovertemplate=f"<b>{an['jalali_end']}</b><br>روز %{{x:+d}}: %{{y:+.2f}}%<extra></extra>",
            )
        )

    # میانه مسیر ۲ هفته آینده در ۴ دوره مشابه
    if fut_matrix:
        med_fut = np.median(np.array(fut_matrix, dtype=float), axis=0)
        fig.add_trace(
            go.Scatter(
                x=x_fut,
                y=med_fut,
                mode="lines+markers",
                name="میانه مسیر ۴ الگو (آینده)",
                line=dict(color="#f8fafc", width=2.4, dash="dash"),
                marker=dict(size=4.5, color="#f8fafc"),
                hovertemplate="میانه ۴ الگو (روز +%{x}): %{y:+.2f}%<extra></extra>",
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
            marker=dict(size=5.5, color=meta["color"]),
            hovertemplate="امروز (روز %{x}): %{y:+.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="تطبیق چندبعدی ۱۴۰۰ تا T-15 و مسیر ۲ هفته بعد ۴ دوره برتر (مبنای ۰٪ در روز تطبیق)",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=345,
        margin=dict(l=48, r=16, t=44, b=66),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        xaxis=dict(
            showgrid=False,
            tickmode="array",
            tickvals=[-10, -5, 0, 5, 10],
            ticktext=["۱۰- روز", "۵- روز", "امروز (۰)", "۵+ روز", "۱۰+ روز"],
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
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(size=9.5, color=TXT_MAIN),
        ),
        hovermode="x unified",
        dragmode=False,
    )
    return fig


# ==============================================================================
# 3. نمودار میله‌ای فصلی ۱۵ ساله
# ==============================================================================
def chart_seasonality_15y(res: Dict) -> go.Figure:
    """بازده ۱۰ روز معاملاتی آینده در همین بازه تقویمی طی ۱۰ تا ۱۵ سال گذشته."""
    seas = res["seasonality"]
    records = seas.get("records", [])

    fig = go.Figure()
    if not records:
        fig.update_layout(
            height=270,
            paper_bgcolor=BG_PAPER,
            plot_bgcolor=BG_PLOT,
            annotations=[
                dict(
                    text="داده فصلی کافی یافت نشد",
                    showarrow=False,
                    font=dict(color=TXT_MUT, family=FONT_FAMILY, size=12),
                )
            ],
        )
        return fig

    years_fa = [to_fa(r["jy"]) for r in records]
    rets = [float(r["next_pct"]) for r in records]
    colors = [UP_CLR if v > 0 else DN_CLR for v in rets]
    hovers = [
        f"<b>سال {to_fa(r['jy'])}</b> ({r['gy']})<br>"
        f"بازده ۲ هفته قبل: {r['past_pct']:+.2f}%<br>"
        f"بازده ۲ هفته بعد: <b>{r['next_pct']:+.2f}%</b>"
        for r in records
    ]

    fig.add_trace(
        go.Bar(
            x=years_fa,
            y=rets,
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.1f}%" for v in rets],
            textposition="outside",
            textfont=dict(size=9.5, color=TXT_MAIN, family=FONT_FAMILY),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    med = float(seas["median_ret"])
    fig.add_hline(y=0.0, line_width=1.0, line_color="rgba(148,163,184,0.4)")
    fig.add_hline(
        y=med,
        line_width=1.3,
        line_dash="dash",
        line_color=WARN_CLR,
        annotation_text=f"میانه ۱۵ ساله: {med:+.2f}%",
        annotation_position="top left",
        annotation_font=dict(size=10, color=WARN_CLR, family=FONT_FAMILY),
        annotation_bgcolor="rgba(6, 10, 20, 0.72)",
    )

    y_abs = max(abs(min(rets)), abs(max(rets)), 1.5)
    fig.update_layout(
        title=dict(
            text=f"بازده ۲ هفته بعد در همین تاریخ ({to_fa(seas['n_years'])} سال اخیر)",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=295,
        margin=dict(l=46, r=14, t=42, b=36),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        xaxis=dict(showgrid=False, tickangle=0, automargin=True),
        yaxis=dict(
            range=[-y_abs * 1.28, y_abs * 1.28],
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
# 4. نمودارهای تب شفافیت و ممیزی آماری (Live Walk-Forward Audit)
# ==============================================================================
def chart_walk_forward_brier(audit_df: pd.DataFrame, metal_label: str, color: str) -> go.Figure:
    """روند Walk-Forward Brier Score تجمعی در برابر خط مبنای پرتاب سکه (0.2500)."""
    fig = go.Figure()
    if audit_df is None or audit_df.empty:
        fig.update_layout(height=280, paper_bgcolor=BG_PAPER, plot_bgcolor=BG_PLOT)
        return fig

    fig.add_hline(
        y=0.25,
        line_width=1.5,
        line_dash="dash",
        line_color=DN_CLR,
        annotation_text="مرز تصادفی ۵۰/۵۰ (0.2500)",
        annotation_position="top left",
        annotation_font=dict(size=10, color=DN_CLR, family=FONT_FAMILY),
    )

    hover = [
        f"<b>{j}</b> ({d.strftime('%Y-%m-%d')})<br>"
        f"Brier تجمعی: <b>{cb:.4f}</b><br>"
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
            name="Brier تجمعی Walk-Forward",
            line=dict(color=color, width=2.4),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(color, 0.10),
            text=hover,
            hoverinfo="text",
        )
    )

    y_vals = audit_df["cum_brier"].values
    y_lo = min(0.18, float(np.min(y_vals)) - 0.015)
    y_hi = max(0.275, float(np.max(y_vals)) + 0.015)

    fig.update_layout(
        title=dict(
            text=f"روند Walk-Forward Brier Score تجمعی (خارج از نمونه) — {metal_label}",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=300,
        margin=dict(l=52, r=16, t=42, b=36),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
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
    """نمودار کالیبراسیون (Reliability Diagram): احتمال پیش‌بینی‌شده در برابر درصد تحقق واقعی."""
    fig = go.Figure()
    if cal_df is None or cal_df.empty:
        fig.update_layout(height=300, paper_bgcolor=BG_PAPER, plot_bgcolor=BG_PLOT)
        return fig

    # خط کالیبراسیون ایده‌آل y = x
    fig.add_trace(
        go.Scatter(
            x=[20, 80],
            y=[20, 80],
            mode="lines",
            name="کالیبراسیون ایده‌آل",
            line=dict(color="rgba(148,163,184,0.5)", width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )

    hover = [
        f"سطل {b}<br>میانگین احتمال مدل: <b>{mp:.1f}%</b><br>"
        f"تحقق واقعی صعود: <b>{au:.1f}%</b><br>تعداد نمونه: {cnt}"
        for b, mp, au, cnt in zip(cal_df["bin"], cal_df["mean_pred"], cal_df["actual_up"], cal_df["count"])
    ]

    fig.add_trace(
        go.Scatter(
            x=cal_df["mean_pred"],
            y=cal_df["actual_up"],
            mode="lines+markers+text",
            name="عملکرد واقعی مدل",
            line=dict(color=color, width=2.4),
            marker=dict(size=9, color=color, line=dict(color="#060a14", width=1.5)),
            text=[f"n={to_fa(c)}" for c in cal_df["count"]],
            textposition="top center",
            textfont=dict(size=9.5, color=TXT_MAIN, family=FONT_FAMILY),
            hovertext=hover,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(
            text="نمودار کالیبراسیون احتمالات (Reliability Diagram)",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=300,
        margin=dict(l=48, r=16, t=42, b=42),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        xaxis=dict(
            title="میانگین احتمال پیش‌بینی‌شده مدل (٪)",
            range=[20, 80],
            gridcolor=GRID_CLR,
            ticksuffix="%",
            automargin=True,
        ),
        yaxis=dict(
            title="درصد تحقق واقعی صعود (٪)",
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
    """نمودار ضرایب استانداردشده مدل رگرسیون لجستیک منظم‌شده L2 با ارتفاع پویا."""
    items = sorted(weights.items(), key=lambda kv: abs(kv[1]))
    labels = [FEATURE_LABELS_FA.get(k, k) for k, _ in items]
    vals = [float(v) for _, v in items]
    colors = [UP_CLR if v >= 0 else DN_CLR for v in vals]
    dynamic_height = max(290, 28 * len(items) + 60)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            textfont=dict(size=10, color=TXT_MAIN, family=FONT_FAMILY),
            cliponaxis=False,
            hovertemplate="%{y}: <b>%{x:+.4f}</b><extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.0, line_color="rgba(148,163,184,0.45)")

    x_abs = max((abs(v) for v in vals), default=0.15)
    fig.update_layout(
        title=dict(
            text="ضرایب استانداردشده ویژگی‌ها در مدل لجستیک منظم‌شده (L2)",
            font=dict(size=12.5, color=TXT_MAIN, family=FONT_FAMILY),
            x=0.99,
            xanchor="right",
        ),
        height=dynamic_height,
        margin=dict(l=36, r=16, t=42, b=34),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family=FONT_FAMILY, size=10.5, color=TXT_MUT),
        xaxis=dict(
            range=[-x_abs * 1.36, x_abs * 1.36],
            gridcolor=GRID_CLR,
            tickformat="+.2f",
            automargin=True,
        ),
        yaxis=dict(
            showgrid=False,
            side="right",
            automargin=True,
            dtick=1,
            tickfont=dict(size=10.5, color=TXT_MAIN, family=FONT_FAMILY),
        ),
        showlegend=False,
        dragmode=False,
    )
    return fig
