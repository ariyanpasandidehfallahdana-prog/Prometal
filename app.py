# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v9.2 — Executive Edition
"""
app.py
MetalsPro Quant v9.2 — ترمینال اجرایی و مینیمال تحلیل و پیش‌بینی ۲ هفته‌ای (۱۰ روز معاملاتی)
فلزات جهانی: طلا (GC=F)، نقره (SI=F) و مس (HG=F)
- لایه اول: خلاصه تصمیم ساده، ملموس و قابل فهم در ۵ ثانیه
- لایه دوم: جزئیات کامل کمی، ممیزی Walk-Forward و موتور بازار داخلی ایران
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from charts import (
    chart_analog_overlay,
    chart_calibration_reliability,
    chart_feature_weights,
    chart_price_and_cone,
    chart_seasonality_15y,
    chart_walk_forward_brier,
)
from data_pipeline import (
    LB_TO_MT,
    LB_TO_TOZ,
    METALS_META,
    fetch_live_quotes,
    load_master_dataset,
)
from jalali_utils import date_to_jalali_str, fmt_dec, fmt_pct, live_date_labels, to_fa
from market_extensions import render_iran_market_tab
from quant_engine import (
    ANALOG_EMBARGO_DAYS,
    HORIZON_DAYS,
    SEASONALITY_YEARS,
    attach_live_quote_projection,
    compute_daily_quant_core,
)


def render_html(html: str) -> None:
    """خطی کردن امن HTML با حفظ فاصله میان واژگان برای جلوگیری از چسبیدن کلمات در CommonMark."""
    compact = " ".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


# ==============================================================================
# 1. تنظیمات صفحه و طراحی مینیمال سازمانی (Obsidian Executive Theme · RTL)
# ==============================================================================
st.set_page_config(
    page_title="MetalsPro | پیش‌بینی هوشمند فلزات",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

EXECUTIVE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800;900&display=swap');

:root {
  --bg: #050911;
  --surface: #0b1220;
  --surface-2: #0f1829;
  --sub: #080e1a;
  --bd: rgba(148, 163, 184, 0.14);
  --bd-strong: rgba(148, 163, 184, 0.22);
  --bd-soft: rgba(148, 163, 184, 0.10);
  --txt: #f8fafc;
  --txt-2: #cbd5e1;
  --mut: #94a3b8;
  --up: #10b981;
  --dn: #ef4444;
  --warn: #f59e0b;
  --accent: #38bdf8;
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
  font-variant-numeric: tabular-nums !important;
  -webkit-font-smoothing: antialiased;
}

#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {
  visibility: hidden !important;
  display: none !important;
}

.block-container {
  max-width: 1120px !important;
  padding: 0.85rem 1rem 3.5rem 1rem !important;
}

.num {
  font-variant-numeric: tabular-nums !important;
  direction: ltr;
  unicode-bidi: embed;
  display: inline-block;
}

.up { color: #34d399; }
.dn { color: #f87171; }
.warn { color: #fbbf24; }
.mut { color: var(--mut); }
.b { font-weight: 700; }
.xb { font-weight: 800; }

/* Flex Helpers */
.qt-flex {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.qt-inline {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

/* Top Brand Bar */
.ex-header {
  background: linear-gradient(180deg, rgba(15, 24, 41, 0.92), rgba(11, 18, 32, 0.96));
  border: 1px solid var(--bd);
  border-radius: 16px;
  padding: 14px 18px;
  margin-bottom: 10px;
}

.ex-brand {
  font-size: 18px;
  font-weight: 900;
  letter-spacing: -0.3px;
  color: #f8fafc;
}

.ex-subbrand {
  font-size: 11.5px;
  color: var(--mut);
  font-weight: 500;
  margin-top: 2px;
}

.ex-live-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  white-space: nowrap;
  background: rgba(16, 185, 129, 0.10);
  color: #34d399;
  border: 1px solid rgba(16, 185, 129, 0.28);
}

.ex-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}

.ex-dot-live {
  background: #10b981;
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.75);
}

.qt-rel-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.qt-rel-green { background: #10b981; box-shadow: 0 0 6px rgba(16, 185, 129, 0.6); }
.qt-rel-yellow { background: #f59e0b; box-shadow: 0 0 6px rgba(245, 158, 11, 0.6); }
.qt-rel-red { background: #ef4444; box-shadow: 0 0 6px rgba(239, 68, 68, 0.6); }

.ex-date-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 10px;
  padding-top: 9px;
  border-top: 1px solid var(--bd-soft);
  font-size: 11.5px;
  color: var(--txt-2);
}

/* Slim Macro Weather Strip */
.ex-macro-strip {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-right: 3px solid var(--warn);
  border-radius: 13px;
  padding: 10px 14px;
  margin-bottom: 12px;
}

.ex-macro-items {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 7px;
}

.ex-chip {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 8px;
  padding: 4px 9px;
  font-size: 11px;
  font-weight: 600;
  color: var(--txt-2);
  white-space: nowrap;
}

/* 3-Asset Price Cards */
.ex-quotes-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
@media (max-width: 760px) {
  .ex-quotes-grid { grid-template-columns: 1fr; }
}

.ex-quote-card {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-top: 3px solid var(--bd);
  border-radius: 14px;
  padding: 13px 15px;
  transition: border-color 0.2s ease;
}
.mp-au { border-top-color: var(--au); }
.mp-ag { border-top-color: var(--ag); }
.mp-cu { border-top-color: var(--cu); }

.ex-chg-pill {
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 800;
  white-space: nowrap;
}
.ex-chg-up { background: rgba(16, 185, 129, 0.12); color: #34d399; }
.ex-chg-dn { background: rgba(239, 68, 68, 0.12); color: #f87171; }

.ex-quote-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--bd-soft);
  font-size: 11px;
}

/* Hero Executive Decision Card */
.ex-hero {
  background: linear-gradient(155deg, rgba(15, 24, 41, 0.96), rgba(9, 14, 26, 0.98));
  border: 1px solid var(--bd-strong);
  border-radius: 16px;
  padding: 16px 18px;
  margin-bottom: 12px;
}

.ex-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 800;
  white-space: nowrap;
}

.ex-decision-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-top: 12px;
}
@media (max-width: 780px) {
  .ex-decision-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.ex-metric-tile {
  background: rgba(5, 9, 17, 0.65);
  border: 1px solid var(--bd);
  border-radius: 12px;
  padding: 11px 12px;
}

.ex-metric-tile-warn {
  border-color: rgba(239, 68, 68, 0.42);
  background: rgba(239, 68, 68, 0.06);
}

.ex-metric-lbl {
  font-size: 11px;
  color: var(--mut);
  font-weight: 600;
}

.ex-metric-val {
  font-size: 15.5px;
  font-weight: 800;
  margin-top: 4px;
  color: var(--txt);
}

.ex-metric-sub {
  font-size: 10.5px;
  color: var(--mut);
  margin-top: 3px;
  line-height: 1.5;
}

/* Clean Probability Bar */
.ex-prob-wrap {
  margin-top: 13px;
  padding: 11px 13px;
  background: rgba(5, 9, 17, 0.55);
  border: 1px solid var(--bd);
  border-radius: 12px;
}

.ex-prob-bar {
  width: 100%;
  height: 10px;
  border-radius: 999px;
  overflow: hidden;
  display: flex;
  background: #1e293b;
  margin: 8px 0;
}

.ex-scen-row {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
}
@media (max-width: 680px) {
  .ex-scen-row { grid-template-columns: 1fr; }
}

.ex-scen-mini {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 10px;
  padding: 9px 11px;
}

/* Calm Caution Note */
.ex-note-caution {
  margin-top: 11px;
  padding: 10px 13px;
  border-radius: 11px;
  background: rgba(245, 158, 11, 0.08);
  border: 1px solid rgba(245, 158, 11, 0.32);
  border-right: 3px solid #f59e0b;
  font-size: 12px;
  line-height: 1.75;
  color: #fde68a;
}

/* 3-Line Simple Takeaway */
.ex-takeaway {
  margin-top: 11px;
  padding-top: 10px;
  border-top: 1px solid var(--bd-soft);
}

.ex-takeaway-list {
  list-style: none;
  margin: 6px 0 0 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ex-takeaway-list li {
  position: relative;
  padding-right: 14px;
  font-size: 12.2px;
  line-height: 1.75;
  color: var(--txt-2);
}

.ex-takeaway-list li::before {
  content: "▪";
  position: absolute;
  right: 0;
  top: 0;
  color: var(--accent);
}

/* Standard Cards (Also Shared with market_extensions.py for Tab 2) */
.qt-card {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-radius: 14px;
  padding: 14px 16px;
  margin-bottom: 12px;
}

.qt-section-title {
  font-size: 13.5px;
  font-weight: 800;
  color: #f1f5f9;
  margin-bottom: 8px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.qt-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
}
@media (max-width: 680px) {
  .qt-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.qt-kpi {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 11px;
  padding: 9px 11px;
}

/* 4-Box Balanced Levels Grid (2x2 on Mobile, 4x1 on Desktop) */
.ex-levels-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin: 10px 0 14px 0;
}
@media (max-width: 680px) {
  .ex-levels-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.ex-lvl-card {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-radius: 11px;
  padding: 9px 11px;
  text-align: center;
}

/* Analog Cards */
.ex-an-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
}
@media (max-width: 580px) {
  .ex-an-grid { grid-template-columns: 1fr; }
}

.ex-an-card {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-radius: 11px;
  padding: 10px 12px;
  font-size: 12px;
}

/* Tables (Shared with market_extensions.py & Audit Tab) */
.qt-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  margin-top: 6px;
}
.qt-table th {
  background: var(--sub);
  color: var(--mut);
  font-weight: 700;
  padding: 9px 10px;
  border-bottom: 1px solid var(--bd);
  text-align: right;
  white-space: nowrap;
}
.qt-table td {
  padding: 9px 10px;
  border-bottom: 1px solid var(--bd-soft);
  font-variant-numeric: tabular-nums;
}

/* Glossary Items */
.ex-gloss-item {
  font-size: 11.8px;
  line-height: 1.75;
  padding: 6px 0;
  border-bottom: 1px solid var(--bd-soft);
  color: var(--txt-2);
}
.ex-gloss-item:last-child { border-bottom: none; }

/* Streamlit Widget Refinements */
div.stButton > button,
div.stDownloadButton > button,
[data-testid="stPopover"] > button {
  width: 100%;
  border-radius: 10px !important;
  font-weight: 700 !important;
  font-family: 'Vazirmatn', Tahoma, sans-serif !important;
  border: 1px solid var(--bd-strong) !important;
  background-color: var(--surface) !important;
  color: var(--txt) !important;
  padding: 0.48rem 0.75rem !important;
  font-size: 12px !important;
}
div.stButton > button[kind="primary"] {
  background-color: #059669 !important;
  border-color: #059669 !important;
  color: #ffffff !important;
}
div.stButton > button:hover,
div.stDownloadButton > button:hover,
[data-testid="stPopover"] > button:hover {
  border-color: #38bdf8 !important;
  background-color: var(--surface-2) !important;
}

[data-testid="stRadio"] > div {
  flex-direction: row !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
  justify-content: flex-start !important;
  background: var(--surface);
  border: 1px solid var(--bd);
  border-radius: 12px;
  padding: 7px 12px;
}

button[data-baseweb="tab"] {
  font-family: 'Vazirmatn', Tahoma, sans-serif !important;
  font-weight: 700 !important;
  font-size: 12.5px !important;
  padding-left: 12px !important;
  padding-right: 12px !important;
}

[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--bd) !important;
  border-radius: 13px !important;
}
</style>
"""

render_html(EXECUTIVE_CSS)


# ==============================================================================
# 2. کش دو مرحله‌ای پرسرعت (جداسازی آموزش روزانه از قیمت لحظه‌ای)
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def run_daily_core_bundle(daily_cache_key: str, _master_data: Dict) -> Dict[str, Dict]:
    """آموزش یک‌باره هسته کمی روزانه برای هر سه فلز با کلید کش مستقل از قیمت لحظه‌ای."""
    _ = daily_cache_key
    return {m: compute_daily_quant_core(m, _master_data) for m in ("xau", "xag", "cu")}


def build_daily_cache_key(master_data: Dict) -> str:
    """ساخت کلید کش روزانه منحصراً بر پایه آخرین تاریخ کندل روزانه و تعداد ردیف‌های هر فلز."""
    parts: List[str] = []
    for m in ("xau", "xag", "cu"):
        df_m = master_data["ohlcv"][m]
        if df_m is not None and not df_m.empty:
            last_dt = str(df_m.index[-1].date())
            n_rows = len(df_m)
        else:
            last_dt = "none"
            n_rows = 0
        parts.append(f"{m}:{last_dt}:{n_rows}")
    return "|".join(parts)


# ==============================================================================
# 3. لایه ترجمه انسانی شاخص‌های کمی + خروجی آرشیو روزانه
# ==============================================================================
def get_reliability_meta(mdl: Dict) -> Dict[str, Any]:
    """ترجمه یکپارچه و قابل فهم وضعیت اعتبار آماری مدل (بالا / متوسط / پایین)."""
    bs = float(mdl.get("brier_score", 0.25))
    bss = float(mdl.get("brier_skill", 0.0))
    rel = mdl.get("reliability") if isinstance(mdl.get("reliability"), dict) else {}

    if "is_reliable" in rel:
        is_reliable = bool(rel["is_reliable"])
    else:
        is_reliable = (bs < 0.2500) and (bss > 0.0)

    raw_tier = str(rel.get("tier") or rel.get("status") or "").lower()
    if raw_tier in ("high", "green", "strong", "reliable"):
        tier = "green"
    elif raw_tier in ("moderate", "yellow", "amber", "warn"):
        tier = "yellow"
    elif raw_tier in ("low", "red", "poor", "unreliable"):
        tier = "red"
    else:
        if is_reliable and bs < 0.235 and bss > 0.03:
            tier = "green"
        elif is_reliable:
            tier = "yellow"
        else:
            tier = "red"

    mapping = {
        "green": ("qt-rel-green", "#10b981", "بالا", "اطمینان مدل: بالا"),
        "yellow": ("qt-rel-yellow", "#f59e0b", "متوسط", "اطمینان مدل: متوسط"),
        "red": ("qt-rel-red", "#ef4444", "پایین (احتیاط)", "اطمینان مدل: پایین"),
    }
    dot_cls, color, short_lbl, badge_lbl = mapping[tier]
    tech_label = str(rel.get("label") or badge_lbl)

    return {
        "is_reliable": is_reliable,
        "tier": tier,
        "dot_cls": dot_cls,
        "color": color,
        "short_label": short_lbl,
        "badge_label": badge_lbl,
        "tech_label": tech_label,
        "brier_score": bs,
        "brier_skill": bss,
    }


def plain_bias_info(bias_code: str) -> Tuple[str, str, str]:
    """برگرداندن عنوان ساده فارسی، رنگ متن و پس‌زمینه برای تمایل غالب ۲ هفته‌ای."""
    if bias_code == "bull":
        return "متمایل به رشد", "#34d399", "rgba(16, 185, 129, 0.14)"
    if bias_code == "bear":
        return "متمایل به افت", "#f87171", "rgba(239, 68, 68, 0.14)"
    return "نوسانی و متعادل", "#cbd5e1", "rgba(148, 163, 184, 0.14)"


def plain_macro_short(code: str) -> Tuple[str, str]:
    """برگردان کوتاه و ملموس وضعیت اقتصاد کلان برای کارت تصمیم."""
    table = {
        "tightening": ("فشار دلار و بهره بالا", "#f87171"),
        "reflation": ("حمایتی برای فلزات", "#34d399"),
        "industrial_expansion": ("رونق تقاضای صنعتی", "#38bdf8"),
        "risk_off": ("تقاضای پناهگاه امن", "#fbbf24"),
        "neutral": ("متعادل و انتقالی", "#cbd5e1"),
    }
    return table.get(code, ("متعادل", "#cbd5e1"))


def extract_fat_tail_coeff_text(cone: Dict, proj: Dict, level: int) -> str:
    """استخراج ضرایب نامتقارن دم ضخیم تجربی برای نمایش در بخش جزئیات تخصصی."""
    sub = cone.get("tail_multipliers")
    if isinstance(sub, dict):
        lo_k, hi_k = f"k{level}_lo", f"k{level}_hi"
        if lo_k in sub and hi_k in sub:
            return f"−{fmt_dec(abs(float(sub[lo_k])), 2)}σ / +{fmt_dec(abs(float(sub[hi_k])), 2)}σ"
    return "±۱٫۰۰σ" if level == 68 else "±۱٫۹۶σ"


def build_human_takeaways(res: Dict, rel_info: Dict[str, Any]) -> List[str]:
    """تولید ۳ نکته بسیار کوتاه، شفاف و غیرآکادمیک برای تصمیم‌گیری سریع کاربر."""
    meta = res["meta"]
    dec = meta["dec"]
    proj = res["projection"]
    sc = proj["scenarios"]
    lvls = proj["levels"]
    seas = res["seasonality"]
    analogs = res["analogs"]
    reg = res["macro_regime"]

    # خط ۱: تصویر کلی احتمال
    b_prob = sc["bull"]["prob"]
    r_prob = sc["base"]["prob"]
    d_prob = sc["bear"]["prob"]
    if proj["bias_code"] == "bull":
        line1 = (
            f"<b>چشم‌انداز ۲ هفته آینده:</b> کفه ترازو به سمت رشد است "
            f"(احتمال رشد {to_fa(b_prob)}٪ در برابر {to_fa(d_prob)}٪ افت و {to_fa(r_prob)}٪ نوسان محدود)."
        )
    elif proj["bias_code"] == "bear":
        line1 = (
            f"<b>چشم‌انداز ۲ هفته آینده:</b> فشار نزولی غالب‌تر است "
            f"(احتمال افت {to_fa(d_prob)}٪ در برابر {to_fa(b_prob)}٪ رشد و {to_fa(r_prob)}٪ نوسان محدود)."
        )
    else:
        line1 = (
            f"<b>چشم‌انداز ۲ هفته آینده:</b> بازار در تعادل قرار دارد و جهت قاطعی ندارد "
            f"(رشد {to_fa(b_prob)}٪، درجا {to_fa(r_prob)}٪، افت {to_fa(d_prob)}٪)."
        )

    # خط ۲: مقایسه با تاریخ ۱۵ ساله و دوره‌های مشابه از ۱۴۰۰
    top_an = analogs.get("top_analogs", [])
    an_pos = sum(1 for a in top_an if a.get("next_pct", 0) > 0)
    an_txt = f"در {to_fa(an_pos)} مورد از {to_fa(len(top_an))} دوره مشابه از سال ۱۴۰۰ قیمت رشد کرده است" if top_an else "دوره مشابه کافی ثبت نشده"
    macro_short, _ = plain_macro_short(reg.get("code", "neutral"))
    line2 = (
        f"<b>حافظه بازار و اقتصاد کلان:</b> در {to_fa(seas['n_years'])} سال گذشته، "
        f"{to_fa(seas['wins'])} بار در همین تاریخ قیمت صعودی بوده ({fmt_dec(seas['win_rate_pct'], 0)}٪)؛ "
        f"{an_txt} و فضای کلان فعلی «{macro_short}» است."
    )

    # خط ۳: قاعده عملی کنترل ریسک
    inv_str = f"${fmt_dec(lvls['invalidation'], dec)}"
    caution_prefix = "به‌دلیل پایین بودن اطمینان تاریخی مدل، از حجم‌گذاری تهاجمی خودداری کنید؛ " if not rel_info["is_reliable"] else ""
    dir_inv = "بسته شدن زیر" if proj["bias_code"] != "bear" else "بسته شدن بالای"
    line3 = (
        f"<b>کنترل ریسک عملی:</b> {caution_prefix}{dir_inv} مرز "
        f"<span class='num b' style='color:#fca5a5'>{inv_str}</span> سناریوی فعلی را باطل می‌کند. "
        f"برای افق کوتاه‌مدت ۲ هفته‌ای، ابزارهای کم‌کارمزد بورسی بر خرید فیزیکی اولویت دارند."
    )
    return [line1, line2, line3]


# ==============================================================================
# 4. پالایش ظاهری نمودارها برای خوانایی عالی روی موبایل و دسکتاپ (بدون نیاز به تغییر charts.py)
# ==============================================================================
def _polish_price_cone(fig: go.Figure, metal_short: str) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=f"مسیر ۲ هفته اخیر و محدوده احتمالی ۲ هفته آینده — {metal_short}",
            font=dict(size=13, color="#f1f5f9", family="Vazirmatn, Tahoma, sans-serif"),
            x=0.99,
            xanchor="right",
        ),
        paper_bgcolor="#0b1220",
        plot_bgcolor="#080e1a",
        height=370,
        margin=dict(l=52, r=14, t=46, b=56),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=10)),
    )
    for trace in fig.data:
        if trace.name and "۶۸٪" in trace.name:
            trace.name = "بازه محتمل (۶۸٪)"
        elif trace.name and "۹۵٪" in trace.name:
            trace.name = "بازه حداکثری (۹۵٪)"
        elif trace.name and "کندل" in trace.name:
            trace.name = "قیمت واقعی ۲ هفته اخیر"
    return fig


def _polish_analog_chart(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        title=dict(
            text="مقایسه مسیر اخیر با ۴ دوره مشابه (۱۴۰۰ تا امروز)",
            font=dict(size=12.5, color="#f1f5f9", family="Vazirmatn, Tahoma, sans-serif"),
            x=0.99,
            xanchor="right",
        ),
        paper_bgcolor="#0b1220",
        plot_bgcolor="#080e1a",
        height=330,
        margin=dict(l=46, r=14, t=42, b=72),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, font=dict(size=9.5)),
    )
    return fig


def _polish_seasonality_chart(fig: go.Figure, n_years: int) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=f"تغییر قیمت در همین ۲ هفته طی {to_fa(n_years)} سال گذشته",
            font=dict(size=12.5, color="#f1f5f9", family="Vazirmatn, Tahoma, sans-serif"),
            x=0.99,
            xanchor="right",
        ),
        paper_bgcolor="#0b1220",
        plot_bgcolor="#080e1a",
        height=305,
        margin=dict(l=44, r=14, t=42, b=52),
        xaxis=dict(
            showgrid=False,
            tickangle=-45,
            tickfont=dict(size=9.5, color="#94a3b8"),
            automargin=True,
        ),
    )
    return fig


def _tehran_iso_date() -> str:
    tz_tehran = timezone(timedelta(hours=3, minutes=30))
    return datetime.now(tz_tehran).strftime("%Y-%m-%d")


def build_daily_snapshot_exports(
    master_data: Dict, quotes: Dict, evals: Dict[str, Dict], dt_lbl: Dict[str, str]
) -> Tuple[str, bytes, str]:
    """تولید گزارش خلاصه روزانه به دو فرمت Markdown فارسی و CSV سازگار با اکسل (utf-8-sig)."""
    iso_date = _tehran_iso_date()
    sample_res = next((r for r in evals.values() if "macro_regime" in r), None)
    reg_label = str(sample_res["macro_regime"].get("label", "نامشخص")) if sample_res else "نامشخص"

    md_lines: List[str] = [
        "# گزارش روزانه MetalsPro (پیش‌بینی ۲ هفته آینده)",
        "",
        f"- **تاریخ:** {dt_lbl['jalali']} ({dt_lbl['greg']} · ساعت تهران {dt_lbl['clock']})",
        f"- **فضای اقتصاد کلان:** {reg_label}",
        "",
        "| فلز | قیمت فعلی | تغییر روزانه | چشم‌انداز ۲ هفته | رشد / درجا / افت | بازه محتمل ۶۸٪ | مرز هشدار (ابطال) | اطمینان مدل (Brier) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    csv_rows: List[Dict[str, Any]] = []
    for m in ("xau", "xag", "cu"):
        meta = METALS_META[m]
        q = quotes[m]
        r = evals[m]
        if "model" not in r or "projection" not in r:
            continue

        dec = meta["dec"]
        unit_suffix = "/lb" if m == "cu" else "/oz"
        px_str = f"${q['price']:,.{dec}f}{unit_suffix}"
        mdl = r["model"]
        proj = r["projection"]
        sc = proj["scenarios"]
        cone = proj["cone"]
        lvls = proj["levels"]
        rel_info = get_reliability_meta(mdl)
        bias_fa, _, _ = plain_bias_info(proj["bias_code"])

        r68_str = f"${cone['end_68'][0]:,.{dec}f} – ${cone['end_68'][1]:,.{dec}f}"
        inv_str = f"${lvls['invalidation']:,.{dec}f}"
        prob_str = f"{sc['bull']['prob']}% / {sc['base']['prob']}% / {sc['bear']['prob']}%"

        md_lines.append(
            f"| {meta['short']} ({meta['ticker']}) | {px_str} | {q['day_chg']:+.2f}% | "
            f"{bias_fa} | {prob_str} | {r68_str} | {inv_str} | "
            f"{rel_info['short_label']} ({rel_info['brier_score']:.4f}) |"
        )

        csv_rows.append(
            {
                "تاریخ_جلالی": dt_lbl["jalali"],
                "تاریخ_میلادی": iso_date,
                "ساعت_تهران": dt_lbl["clock"],
                "فضای_اقتصاد_کلان": reg_label,
                "فلز": meta["short"],
                "نماد": meta["ticker"],
                "قیمت_فعلی": round(float(q["price"]), dec),
                "تغییر_روزانه_درصد": round(float(q["day_chg"]), 2),
                "چشم_انداز_۲_هفته": bias_fa,
                "احتمال_رشد_درصد": int(sc["bull"]["prob"]),
                "احتمال_درجا_درصد": int(sc["base"]["prob"]),
                "احتمال_افت_درصد": int(sc["bear"]["prob"]),
                "کف_بازه_۶۸_درصد": round(float(cone["end_68"][0]), dec),
                "سقف_بازه_۶۸_درصد": round(float(cone["end_68"][1]), dec),
                "کف_بازه_۹۵_درصد": round(float(cone["end_95"][0]), dec),
                "سقف_بازه_۹۵_درصد": round(float(cone["end_95"][1]), dec),
                "مرز_هشدار_ابطال": round(float(lvls["invalidation"]), dec),
                "اطمینان_مدل": rel_info["short_label"],
                "WF_Brier_Score": round(rel_info["brier_score"], 4),
                "Brier_Skill_درصد": round(rel_info["brier_skill"] * 100.0, 2),
                "منبع_داده": master_data["sources"].get(m, q["source"]),
            }
        )

    md_text = "\n".join(md_lines)
    csv_bytes = pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8-sig")
    return md_text, csv_bytes, iso_date


# ==============================================================================
# 5. رندر هدر، نوار کلان و کارت‌های نرخ زنده (تمیز و بدون شلوغی)
# ==============================================================================
def render_glossary_popover() -> None:
    with st.popover("❔ راهنما", use_container_width=True):
        render_html(
            """
            <div style="font-size:13px;font-weight:800;color:#38bdf8;margin-bottom:6px">
              این داشبورد چگونه کار می‌کند؟
            </div>
            <div class="ex-gloss-item">
              <b style="color:#f8fafc">۱) پیش‌بینی ۲ هفته آینده:</b>
              ترکیب سابقه ۱۵ ساله همین تاریخ، ۴ دوره شبیه به امروز از سال ۱۴۰۰، روند تکنیکال و متغیرهای کلان (دلار و نرخ بهره واقعی آمریکا).
            </div>
            <div class="ex-gloss-item">
              <b style="color:#f8fafc">۲) درجه اطمینان مدل (بالا / متوسط / پایین):</b>
              بر اساس آزمون واقعی گذشته (Brier Score) سنجیده می‌شود. اگر اطمینان «پایین» باشد، خروجی فقط برای کنترل ریسک کاربرد دارد نه خرید و فروش قطعی.
            </div>
            <div class="ex-gloss-item">
              <b style="color:#f8fafc">۳) محدوده احتمالی (۶۸٪ و ۹۵٪):</b>
              دامنه نوسان مورد انتظار قیمت طی ۱۰ روز معاملاتی آینده بر پایه نوسان واقعی و شوک‌های تاریخی همان فلز.
            </div>
            <div class="ex-gloss-item">
              <b style="color:#f8fafc">۴) مرز هشدار (ابطال سناریو):</b>
              قیمتی که اگر بازار فراتر از آن بسته شود، سناریوی فعلی اعتبار خود را از دست می‌دهد.
            </div>
            <div class="ex-gloss-item">
              <b style="color:#f8fafc">۵) تب بازار ایران:</b>
              محاسبه ارزش ذاتی، درصد حباب و بررسی اینکه آیا پتانسیل سود ۲ هفته‌ای بیشتر از ۲٫۵ برابر کارمزد و اجرت بازار ایران است یا نه.
            </div>
            """
        )


def render_top_section(master_data: Dict, quotes: Dict, evals: Dict[str, Dict]) -> Dict[str, str]:
    dt_lbl = live_date_labels()
    c_hdr, c_ref, c_help = st.columns([4.7, 1.05, 0.95])

    with c_hdr:
        render_html(
            f"""
            <div class="ex-header">
              <div class="qt-flex">
                <div>
                  <div class="ex-brand">MetalsPro <span style="color:#38bdf8;font-weight:600;font-size:13px">Executive</span></div>
                  <div class="ex-subbrand">سامانه هوشمند تحلیل و پیش‌بینی ۲ هفته‌ای طلا، نقره و مس</div>
                </div>
                <span class="ex-live-chip"><span class="ex-dot ex-dot-live"></span>داده واقعی بازار</span>
              </div>
              <div class="ex-date-bar">
                <span>{dt_lbl['jalali']}</span>
                <span class="num mut">{dt_lbl['greg']}</span>
                <span>ساعت تهران: <b class="up num">{dt_lbl['clock']}</b></span>
              </div>
            </div>
            """
        )
    with c_ref:
        render_html("<div style='height:10px'></div>")
        if st.button("🔄 بروزرسانی", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    with c_help:
        render_html("<div style='height:10px'></div>")
        render_glossary_popover()

    # نوار باریک و شفاف فضای اقتصاد کلان
    sample_res = next((r for r in evals.values() if "macro_regime" in r), None)
    if sample_res:
        reg = sample_res["macro_regime"]
        mt = reg["metrics"]
        macro_short, macro_clr = plain_macro_short(reg.get("code", "neutral"))
        dxy_cls = "dn" if mt["dxy_20d_pct"] > 0.5 else ("up" if mt["dxy_20d_pct"] < -0.5 else "mut")
        tips_cls = "dn" if mt["tips_20d_bps"] > 5 else ("up" if mt["tips_20d_bps"] < -5 else "mut")
        render_html(
            f"""
            <div class="ex-macro-strip" style="border-right-color:{macro_clr}">
              <div class="qt-flex">
                <div style="font-size:12.5px">
                  <span class="mut">فضای اقتصاد کلان:</span>
                  <b style="color:{macro_clr};margin-right:5px">{macro_short}</b>
                </div>
                <span class="mut" style="font-size:11px">{reg['summary']}</span>
              </div>
              <div class="ex-macro-items">
                <span class="ex-chip">شاخص دلار: <b class="num">{fmt_dec(mt['dxy_now'], 2)}</b> (<span class="{dxy_cls} num">{fmt_pct(mt['dxy_20d_pct'], 1)}</span>)</span>
                <span class="ex-chip">بهره واقعی آمریکا: <b class="num">{fmt_dec(mt['tips_now'], 2)}٪</b> (<span class="{tips_cls} num">{to_fa(f"{mt['tips_20d_bps']:+.0f}")} bps</span>)</span>
                <span class="ex-chip">نسبت طلا به نقره: <b class="num">{fmt_dec(mt['gsr_now'], 1)}</b></span>
                <span class="ex-chip">نسبت مس به طلا (۲۰ روزه): <b class="num {'up' if mt['cu_au_20d_pct'] >= 0 else 'dn'}">{fmt_pct(mt['cu_au_20d_pct'], 1)}</b></span>
              </div>
            </div>
            """
        )

    # کارت‌های تمیز و خلوت قیمت ۳ فلز
    cards = []
    short_titles = {"xau": "اونس طلا", "xag": "اونس نقره", "cu": "مس جهانی"}
    for m in ("xau", "xag", "cu"):
        meta = METALS_META[m]
        q = quotes[m]
        r = evals[m]
        dec = meta["dec"]
        chg_pill_cls = "ex-chg-up" if q["day_chg"] >= 0 else "ex-chg-dn"
        main_px = f"${fmt_dec(q['price'], dec)}" + ("/lb" if m == "cu" else "")

        if m == "cu":
            mt_px = fmt_dec(q["price"] * LB_TO_MT, 0)
            sub_px = f"معادل <span class='num'>${mt_px}</span> در هر تن"
        elif q.get("spot_ref") is not None:
            sub_px = f"نرخ نقدی مرجع: <span class='num'>${fmt_dec(q['spot_ref'], dec)}</span>"
        else:
            sub_px = f"کلوز روز قبل: <span class='num'>${fmt_dec(q['prev_close'], dec)}</span>"

        foot_html = ""
        if "model" in r and "projection" in r:
            bias_fa, bias_clr, _ = plain_bias_info(r["projection"]["bias_code"])
            rel_info = get_reliability_meta(r["model"])
            foot_html = (
                f'<div class="ex-quote-foot">'
                f'<span style="color:{bias_clr};font-weight:700">{bias_fa}</span>'
                f'<span class="qt-inline" style="color:{rel_info["color"]};font-weight:700">'
                f'<span class="qt-rel-dot {rel_info["dot_cls"]}"></span>'
                f'<span>اطمینان: {rel_info["short_label"]}</span>'
                f'</span>'
                f'</div>'
            )

        cards.append(
            f'<div class="ex-quote-card {meta["css"]}">'
            f'<div class="qt-flex">'
            f'<span class="xb" style="font-size:13px;color:{meta["color"]}">{short_titles[m]}</span>'
            f'<span class="ex-chg-pill {chg_pill_cls} num">{fmt_pct(q["day_chg"], 2)}</span>'
            f'</div>'
            f'<div class="num xb" style="font-size:23px;margin:6px 0 3px 0;color:#f8fafc">{main_px}</div>'
            f'<div class="mut" style="font-size:11px">{sub_px}</div>'
            f'{foot_html}'
            f'</div>'
        )
    render_html(f'<div class="ex-quotes-grid">{"".join(cards)}</div>')
    return dt_lbl


# ==============================================================================
# 6. تب ۱: نمای اجرایی و ملموس تحلیل و پیش‌بینی ۲ هفته‌ای
# ==============================================================================
def render_executive_forecast_tab(res: Dict) -> None:
    if "error" in res:
        st.error(res["error"])
        return

    meta = res["meta"]
    dec = meta["dec"]
    ind = res["indicators"]
    mdl = res["model"]
    proj = res["projection"]
    sc = proj["scenarios"]
    lvls = proj["levels"]
    cone = proj["cone"]
    seas = res["seasonality"]
    analogs = res["analogs"]
    rel_info = get_reliability_meta(mdl)
    bias_fa, bias_clr, bias_bg = plain_bias_info(proj["bias_code"])
    macro_short, macro_clr = plain_macro_short(res["macro_regime"].get("code", "neutral"))

    # تعیین هدف اصلی برای کارت اول
    if proj["bias_code"] == "bull":
        target_main = f"تا ${fmt_dec(sc['bull']['target'], dec)}"
        target_sub = f"در صورت عبور از ${fmt_dec(sc['bull']['threshold'], dec)}"
        target_clr = "#34d399"
    elif proj["bias_code"] == "bear":
        target_main = f"تا ${fmt_dec(sc['bear']['target'], dec)}"
        target_sub = f"در صورت شکست زیر ${fmt_dec(sc['bear']['threshold'], dec)}"
        target_clr = "#f87171"
    else:
        target_main = f"${fmt_dec(sc['base']['low'], dec)} – ${fmt_dec(sc['base']['high'], dec)}"
        target_sub = "نوسان در محدوده تعادلی"
        target_clr = "#e2e8f0"

    inv_hint = (
        "بسته شدن زیر این عدد سناریو را باطل می‌کند"
        if proj["bias_code"] != "bear"
        else "بسته شدن بالای این عدد سناریو را باطل می‌کند"
    )

    caution_html = ""
    if not rel_info["is_reliable"]:
        caution_html = (
            f'<div class="ex-note-caution">'
            f'<b>یادداشت احتیاط برای {meta["short"]}:</b> '
            f'درجه اطمینان تاریخی مدل برای این فلز در سطح <b>پایین</b> است. '
            f'از این تحلیل صرفاً برای <b>سنجش دامنه نوسان و مرز هشدار (${fmt_dec(lvls["invalidation"], dec)})</b> '
            f'استفاده کنید و آن را سیگنال قطعی خرید یا فروش در نظر نگیرید.'
            f'</div>'
        )

    takeaways = build_human_takeaways(res, rel_info)
    takeaway_items = "".join(f"<li>{t}</li>" for t in takeaways)

    # ۱. کارت اصلی خلاصه تصمیم (قابل فهم در ۵ ثانیه)
    render_html(
        f"""
        <div class="ex-hero">
          <div class="qt-flex">
            <div class="qt-inline" style="flex-wrap:wrap">
              <span class="xb" style="font-size:16.5px;color:{meta['color']}">خلاصه تصمیم ۲ هفته آینده — {meta['short']}</span>
              <span class="ex-pill" style="background:{bias_bg};color:{bias_clr};border:1px solid {bias_clr}">{bias_fa}</span>
            </div>
            <span class="ex-pill" style="background:rgba(15,23,42,0.85);color:{rel_info['color']};border:1px solid rgba(148,163,184,0.22)">
              <span class="qt-rel-dot {rel_info['dot_cls']}"></span>
              <span>{rel_info['badge_label']}</span>
            </span>
          </div>

          <div class="ex-decision-grid">
            <div class="ex-metric-tile">
              <div class="ex-metric-lbl">مسیر محتمل ۲ هفته آینده</div>
              <div class="ex-metric-val num" style="color:{target_clr}">{target_main}</div>
              <div class="ex-metric-sub">{target_sub}</div>
            </div>
            <div class="ex-metric-tile">
              <div class="ex-metric-lbl">محدوده احتمالی قیمت (۶۸٪)</div>
              <div class="ex-metric-val num">${fmt_dec(cone['end_68'][0], dec)} – ${fmt_dec(cone['end_68'][1], dec)}</div>
              <div class="ex-metric-sub">بازه محتمل ۱۰ روز معاملاتی آینده</div>
            </div>
            <div class="ex-metric-tile ex-metric-tile-warn">
              <div class="ex-metric-lbl dn">مرز هشدار (ابطال سناریو)</div>
              <div class="ex-metric-val dn num">${fmt_dec(lvls['invalidation'], dec)}</div>
              <div class="ex-metric-sub">{inv_hint}</div>
            </div>
            <div class="ex-metric-tile">
              <div class="ex-metric-lbl">عملکرد ۲ هفته اخیر و کلان</div>
              <div class="ex-metric-val">
                <span class="num {'up' if res['past_2w_ret'] >= 0 else 'dn'}">{fmt_pct(res['past_2w_ret'], 2)}</span>
              </div>
              <div class="ex-metric-sub">فضای کلان: <b style="color:{macro_clr}">{macro_short}</b></div>
            </div>
          </div>

          <div class="ex-prob-wrap">
            <div class="qt-flex" style="font-size:12px;font-weight:700">
              <span class="up">احتمال رشد: {to_fa(sc['bull']['prob'])}٪</span>
              <span class="mut">احتمال درجا / نوسانی: {to_fa(sc['base']['prob'])}٪</span>
              <span class="dn">احتمال افت: {to_fa(sc['bear']['prob'])}٪</span>
            </div>
            <div class="ex-prob-bar">
              <div style="width:{sc['bull']['prob']}%;background:#10b981"></div>
              <div style="width:{sc['base']['prob']}%;background:#475569"></div>
              <div style="width:{sc['bear']['prob']}%;background:#ef4444"></div>
            </div>
            <div class="ex-scen-row">
              <div class="ex-scen-mini">
                <div class="qt-flex" style="font-size:11.5px"><span class="up b">سناریوی رشد</span><b class="up num">${fmt_dec(sc['bull']['target'], dec)}</b></div>
                <div class="mut" style="font-size:10.5px;margin-top:3px">شرط فعال‌سازی: عبور از <span class="num">${fmt_dec(sc['bull']['threshold'], dec)}</span></div>
              </div>
              <div class="ex-scen-mini">
                <div class="qt-flex" style="font-size:11.5px"><span class="mut b">سناریوی درجا</span><b class="num">${fmt_dec(sc['base']['low'], dec)} – ${fmt_dec(sc['base']['high'], dec)}</b></div>
                <div class="mut" style="font-size:10.5px;margin-top:3px">نوسان طبیعی پیرامون قیمت فعلی</div>
              </div>
              <div class="ex-scen-mini">
                <div class="qt-flex" style="font-size:11.5px"><span class="dn b">سناریوی افت</span><b class="dn num">${fmt_dec(sc['bear']['target'], dec)}</b></div>
                <div class="mut" style="font-size:10.5px;margin-top:3px">شرط فعال‌سازی: شکست زیر <span class="num">${fmt_dec(sc['bear']['threshold'], dec)}</span></div>
              </div>
            </div>
          </div>

          {caution_html}

          <div class="ex-takeaway">
            <div class="mut" style="font-size:11px;font-weight:700">جمع‌بندی به زبان ساده:</div>
            <ul class="ex-takeaway-list">{takeaway_items}</ul>
          </div>
        </div>
        """
    )

    # ۲. نمودار اصلی قیمت و محدوده احتمالی آینده (پالایش‌شده برای موبایل)
    st.plotly_chart(
        _polish_price_cone(chart_price_and_cone(res), meta["short"]),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # ۳. نوار ۴ سطح کلیدی متوازن (۲×۲ در موبایل، ۴×۱ در دسکتاپ)
    render_html(
        f"""
        <div class="ex-levels-4">
          <div class="ex-lvl-card">
            <div class="mut" style="font-size:10.5px">حمایت دوم (قوی)</div>
            <div class="up xb num" style="font-size:14px;margin-top:3px">${fmt_dec(lvls['support_2'], dec)}</div>
          </div>
          <div class="ex-lvl-card">
            <div class="mut" style="font-size:10.5px">حمایت اول (نزدیک)</div>
            <div class="up xb num" style="font-size:14px;margin-top:3px">${fmt_dec(lvls['support_1'], dec)}</div>
          </div>
          <div class="ex-lvl-card">
            <div class="mut" style="font-size:10.5px">مقاومت اول (نزدیک)</div>
            <div style="color:#38bdf8" class="xb num" style="font-size:14px;margin-top:3px">${fmt_dec(lvls['resistance_1'], dec)}</div>
          </div>
          <div class="ex-lvl-card">
            <div class="mut" style="font-size:10.5px">مقاومت دوم (قوی)</div>
            <div style="color:#38bdf8" class="xb num" style="font-size:14px;margin-top:3px">${fmt_dec(lvls['resistance_2'], dec)}</div>
          </div>
        </div>
        """
    )

    # ۴. بخش دو ستونه مقایسه با گذشته (دوره‌های مشابه ۱۴۰۰ + سابقه ۱۵ ساله)
    col_an, col_seas = st.columns([1.1, 1.0])

    with col_an:
        render_html(
            f"""
            <div class="qt-card" style="margin-bottom:8px;padding:12px 14px">
              <div class="qt-section-title" style="margin-bottom:4px">
                <span>۴ دوره شبیه به امروز (از سال ۱۴۰۰ تا الان)</span>
                <span class="mut" style="font-size:11px">بررسی میان {to_fa(analogs['n_candidates'])} بازه واقعی</span>
              </div>
              <div class="mut" style="font-size:11.5px">
                رفتار ۲ هفته اخیر با دوره‌های مشابه ۴ سال اخیر تطبیق داده شده تا مسیر احتمالی ۲ هفته بعد دیده شود.
              </div>
            </div>
            """
        )
        st.plotly_chart(
            _polish_analog_chart(chart_analog_overlay(res)),
            use_container_width=True,
            config={"displayModeBar": False},
        )

        an_cards = []
        for idx, a in enumerate(analogs.get("top_analogs", []), start=1):
            nc = "up" if a["next_pct"] >= 0 else "dn"
            pc = "up" if a["prev_pct"] >= 0 else "dn"
            an_cards.append(
                f'<div class="ex-an-card">'
                f'<div class="qt-flex">'
                f'<span class="xb">{to_fa(idx)}. {a["jalali_end"]}</span>'
                f'<span style="color:#38bdf8;font-size:11px;font-weight:700">شباهت {to_fa(a["sim"])}٪</span>'
                f'</div>'
                f'<div class="qt-flex" style="margin-top:6px;font-size:11.5px">'
                f'<span class="mut">۲ هفته قبل: <b class="{pc} num">{fmt_pct(a["prev_pct"], 1)}</b></span>'
                f'<span>۲ هفته بعد: <b class="{nc} num">{fmt_pct(a["next_pct"], 2)}</b></span>'
                f'</div>'
                f'</div>'
            )
        if an_cards:
            render_html(f'<div class="ex-an-grid">{"".join(an_cards)}</div>')

    with col_seas:
        wr_cls = "up" if seas["win_rate"] >= 0.55 else ("dn" if seas["win_rate"] <= 0.45 else "mut")
        med_cls = "up" if seas["median_ret"] >= 0 else "dn"
        render_html(
            f"""
            <div class="qt-card" style="margin-bottom:8px;padding:12px 14px">
              <div class="qt-section-title" style="margin-bottom:6px">
                <span>سابقه همین ۲ هفته در {to_fa(SEASONALITY_YEARS)} سال گذشته</span>
                <span class="mut" style="font-size:11px">{to_fa(seas['n_years'])} سال واقعی</span>
              </div>
              <div class="qt-kpi-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));margin-top:4px">
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">تعداد سال‌های صعودی</div>
                  <div class="{wr_cls} xb num" style="font-size:14.5px;margin-top:2px">{to_fa(seas['wins'])} از {to_fa(seas['n_years'])} ({fmt_dec(seas['win_rate_pct'], 0)}٪)</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">میانه تغییر ۲ هفته بعد</div>
                  <div class="{med_cls} xb num" style="font-size:14.5px;margin-top:2px">{fmt_pct(seas['median_ret'], 2)}</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">میانگین دامنه نوسان</div>
                  <div class="b num" style="font-size:13.5px;margin-top:2px">±{fmt_dec(seas['std_ret'], 2)}٪</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">بازه اطمینان آماری (۹۵٪)</div>
                  <div class="b num" style="font-size:12.5px;margin-top:3px">{fmt_dec(seas['wilson_lo_pct'], 0)}٪ تا {fmt_dec(seas['wilson_hi_pct'], 0)}٪</div>
                </div>
              </div>
            </div>
            """
        )
        st.plotly_chart(
            _polish_seasonality_chart(chart_seasonality_15y(res), seas["n_years"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # ۵. لایه دوم (بازشو): جزئیات کامل تکنیکال و کمی برای کاربران حرفه‌ای
    render_html("<div style='height:8px'></div>")
    with st.expander(f"🔎 مشاهده جزئیات فنی، اندیکاتورها و گزارش کمی {meta['short']}", expanded=False):
        tail_68 = extract_fat_tail_coeff_text(cone, proj, 68)
        tail_95 = extract_fat_tail_coeff_text(cone, proj, 95)
        cmf_val = res.get("feature_snapshot", {}).get("etf_flow_20d", 0.0)
        ema_state = "صعودی (EMA20 > EMA50)" if ind["ema20"] >= ind["ema50"] else "نزولی (EMA20 < EMA50)"
        embargo_fa = date_to_jalali_str(analogs["embargo_cutoff_date"]) if analogs.get("embargo_cutoff_date") else "—"

        render_html(
            f"""
            <div class="qt-kpi-grid" style="margin-top:2px">
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">بازه حداکثری ۹۵٪ ({tail_95})</div>
                <div class="num b" style="font-size:12.5px;margin-top:3px">${fmt_dec(cone['end_95'][0], dec)} – ${fmt_dec(cone['end_95'][1], dec)}</div>
              </div>
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">ضریب دم ضخیم ۶۸٪ · نوسان ۱۰ روزه</div>
                <div class="num b" style="font-size:12.5px;margin-top:3px">{tail_68} · ±{fmt_dec(proj['sigma_10d_pct'], 2)}٪</div>
              </div>
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">RSI(14) · هیستوگرام MACD</div>
                <div class="num b" style="font-size:12.5px;margin-top:3px">{fmt_dec(ind['rsi14'], 1)} | {fmt_dec(ind['macd_hist'], dec)}</div>
              </div>
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">جریان پول ETF (CMF 20d)</div>
                <div class="num b {'up' if cmf_val >= 0 else 'dn'}" style="font-size:12.5px;margin-top:3px">{fmt_pct(float(cmf_val) * 100.0, 1)}</div>
              </div>
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">روند میانگین‌ها</div>
                <div class="b" style="font-size:11.5px;margin-top:3px">{ema_state}</div>
              </div>
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">ATR(14) روزانه · نسبت ATR10/50</div>
                <div class="num b" style="font-size:12px;margin-top:3px">${fmt_dec(lvls['atr14'], dec)} · {fmt_dec(ind['atr_ratio'], 2)}x</div>
              </div>
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">احتمال خام لجستیک · کرنل الگو</div>
                <div class="num b" style="font-size:12px;margin-top:3px">{fmt_dec(mdl['p_up_live']*100, 1)}٪ · {fmt_dec(analogs['kernel_prob_up']*100, 1)}٪</div>
              </div>
              <div class="qt-kpi">
                <div class="mut" style="font-size:10.5px">آزمون دقت (Brier / Skill)</div>
                <div class="num b" style="color:{rel_info['color']};font-size:12px;margin-top:3px">{rel_info['brier_score']:.4f} ({rel_info['brier_skill']*100:+.1f}%)</div>
              </div>
            </div>
            <div class="mut" style="font-size:11px;margin-top:8px">
              منبع داده: {res['quote'].get('source', '—')} · سقف مجاز تطبیق بدون نشت: {embargo_fa} · تعداد روزهای واقعی بررسی‌شده: {to_fa(res['n_trading_days'])} روز
            </div>
            """
        )

        ev_raw = res.get("executive_verdict")
        if isinstance(ev_raw, dict) and ev_raw.get("lines"):
            tech_bullets = "".join(f"<li>{ln}</li>" for ln in ev_raw["lines"])
            render_html(
                f"""
                <div style="margin-top:10px;padding-top:9px;border-top:1px solid var(--bd-soft)">
                  <div class="mut b" style="font-size:11px">گزارش تخصصی کامل موتور کمی:</div>
                  <ul class="ex-takeaway-list">{tech_bullets}</ul>
                </div>
                """
            )


# ==============================================================================
# 7. تب ۳: دقت و ممیزی آماری مدل (Walk-Forward Audit)
# ==============================================================================
def render_audit_tab(master_data: Dict, evals: Dict[str, Dict]) -> None:
    rows_html = []
    for m in ("xau", "xag", "cu"):
        r = evals[m]
        if "model" not in r:
            continue
        mdl = r["model"]
        meta = r["meta"]
        rel_info = get_reliability_meta(mdl)
        bs = rel_info["brier_score"]
        bss = rel_info["brier_skill"] * 100.0
        bss_cls = "up" if bss > 0 else "dn"
        rows_html.append(
            f"<tr>"
            f'<td style="color:{meta["color"]};font-weight:800">{meta["short"]} ({meta["ticker"]})</td>'
            f'<td><span class="qt-inline"><span class="qt-rel-dot {rel_info["dot_cls"]}"></span>'
            f'<span class="xb num" style="color:{rel_info["color"]}">{bs:.4f}</span></span></td>'
            f'<td style="color:{rel_info["color"]};font-weight:700">{rel_info["short_label"]}</td>'
            f'<td class="{bss_cls} b num">{bss:+.2f}%</td>'
            f'<td class="num">{mdl["hit_rate"]*100:.1f}%</td>'
            f'<td class="num">{mdl["base_rate"]*100:.1f}%</td>'
            f'<td class="num">{to_fa(mdl["n_audit"])} دوره</td>'
            f'<td class="mut" style="font-size:11px">{master_data["sources"].get(m, "—")}</td>'
            f"</tr>"
        )

    render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>ممیزی صادقانه دقت مدل در گذشته (آزمون خارج از نمونه Walk-Forward)</span>
            <span class="mut" style="font-size:11px">مرز پرتاب سکه: Brier = 0.2500 (کمتر بهتر است)</span>
          </div>
          <div style="overflow-x:auto">
            <table class="qt-table">
              <thead>
                <tr>
                  <th>فلز</th>
                  <th>امتیاز Brier</th>
                  <th>سطح اطمینان</th>
                  <th>مهارت مدل</th>
                  <th>نرخ اصابت</th>
                  <th>نرخ پایه صعود</th>
                  <th>تعداد آزمون</th>
                  <th>منبع داده</th>
                </tr>
              </thead>
              <tbody>{"".join(rows_html)}</tbody>
            </table>
          </div>
          <div class="mut" style="font-size:11px;margin-top:9px;line-height:1.75">
            در این آزمون، مدل در هر دوره ۱۰ روزه صرفاً با داده‌های گذشته آموزش می‌بیند و بدون هیچ اطلاعاتی از آینده (صفر Data Leakage) مورد سنجش قرار می‌گیرد.
          </div>
        </div>
        """
    )

    audit_metal_label = st.radio(
        "انتخاب فلز برای جزئیات ممیزی",
        options=["طلا", "نقره", "مس"],
        horizontal=True,
        key="audit_metal_radio",
        label_visibility="collapsed",
    )
    m_key = {"طلا": "xau", "نقره": "xag", "مس": "cu"}[audit_metal_label]
    res = evals[m_key]
    if "model" not in res:
        st.warning("داده ممیزی برای این فلز در دسترس نیست.")
        return

    mdl = res["model"]
    meta = res["meta"]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            chart_walk_forward_brier(mdl["audit_df"], meta["short"], meta["color"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with c2:
        st.plotly_chart(
            chart_calibration_reliability(mdl["calibration_df"], meta["color"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.plotly_chart(
        chart_feature_weights(mdl["feature_weights"]),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    audit_df: pd.DataFrame = mdl["audit_df"]
    if audit_df is not None and not audit_df.empty:
        with st.expander(f"📋 مشاهده ۲۰ دوره اخیر آزمون واقعی مدل — {meta['short']}", expanded=False):
            recent = audit_df.tail(20).iloc[::-1].copy()
            dec = meta["dec"]
            disp = pd.DataFrame(
                {
                    "تاریخ جلالی": recent["jalali"],
                    "کلوز مبنا ($)": recent["close"].map(lambda v: f"${v:,.{dec}f}"),
                    "احتمال مدل": recent["p_pred"].map(lambda v: f"{v*100:.1f}%"),
                    "تغییر واقعی ۱۰ روزه": recent["fwd_ret_pct"].map(lambda v: f"{v:+.2f}%"),
                    "نتیجه": recent["hit"].map(lambda h: "✅ درست" if h == 1 else "❌ خطا"),
                }
            )
            st.dataframe(disp, use_container_width=True, hide_index=True)


# ==============================================================================
# 8. نقطه ورود اصلی اپلیکیشن
# ==============================================================================
def main() -> None:
    with st.spinner("دریافت قیمت‌های واقعی جهانی و آماده‌سازی تحلیل..."):
        master_data = load_master_dataset()

    if all(master_data["ohlcv"][m].empty for m in ("xau", "xag", "cu")):
        st.error("اتصال به منابع داده جهانی برقرار نشد. لطفاً دکمه بروزرسانی را بزنید.")
        return

    quotes = fetch_live_quotes(master_data)

    # کش دو مرحله‌ای: آموزش مدل فقط روزانه (بدون اجرای مجدد با تکان خوردن قیمت لحظه‌ای)
    daily_cache_key = build_daily_cache_key(master_data)
    with st.spinner("محاسبه مدل پیش‌بینی و تطبیق دوره‌های تاریخی..."):
        cores = run_daily_core_bundle(daily_cache_key, master_data)

    evals = {
        m: attach_live_quote_projection(cores[m], master_data, quotes)
        for m in ("xau", "xag", "cu")
    }

    dt_lbl = render_top_section(master_data, quotes, evals)

    # نام تب‌های کوتاه و تمیز برای نمایش کامل روی موبایل بدون بریدگی
    tab_main, tab_iran, tab_audit = st.tabs(
        [
            "📊 تحلیل و پیش‌بینی",
            "🇮🇷 بازار ایران و حباب",
            "🔬 دقت و ممیزی مدل",
        ]
    )

    with tab_main:
        choice = st.radio(
            "انتخاب فلز",
            options=["طلا", "نقره", "مس"],
            horizontal=True,
            key="main_metal_radio",
            label_visibility="collapsed",
        )
        m_map = {"طلا": "xau", "نقره": "xag", "مس": "cu"}
        render_executive_forecast_tab(evals[m_map[choice]])

    with tab_iran:
        render_iran_market_tab(master_data, quotes, evals)

    with tab_audit:
        render_audit_tab(master_data, evals)

    # نوار خلوت دانلود آرشیو روزانه در پایین صفحه (بدون اشغال فضای اول موبایل)
    render_html("<div style='height:12px'></div>")
    md_report, csv_report, iso_date = build_daily_snapshot_exports(master_data, quotes, evals, dt_lbl)
    with st.expander("📦 دانلود گزارش خلاصه امروز (آرشیو پیش‌بینی ۲ هفته‌ای)", expanded=False):
        c_dl1, c_dl2 = st.columns(2)
        with c_dl1:
            st.download_button(
                label="📄 دانلود گزارش متنی (Markdown)",
                data=md_report.encode("utf-8"),
                file_name=f"metalspro_snapshot_{iso_date}.md",
                mime="text/markdown; charset=utf-8",
                use_container_width=True,
            )
        with c_dl2:
            st.download_button(
                label="📊 دانلود جدول اکسل (CSV)",
                data=csv_report,
                file_name=f"metalspro_snapshot_{iso_date}.csv",
                mime="text/csv; charset=utf-8",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
