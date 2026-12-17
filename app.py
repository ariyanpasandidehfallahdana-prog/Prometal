# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v9.1.1 Final (Verified Export)
"""
app.py
MetalsPro Quant v9.1 — ترمینال کمی و سازمانی تحلیل و پیش‌بینی ۲ هفته‌ای (۱۰ روز معاملاتی)
فلزات طلا (GC=F)، نقره (SI=F) و مس (HG=F)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import pandas as pd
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
    """خطی کردن HTML برای جلوگیری از تفسیر اشتباه تگ‌های تورفته توسط CommonMark."""
    compact = "".join(line.strip() for line in html.splitlines())
    st.markdown(compact, unsafe_allow_html=True)


# ==============================================================================
# 1. تنظیمات صفحه و استایل سازمانی تیره (RTL + Vazirmatn + اعداد هم‌عرض)
# ==============================================================================
st.set_page_config(
    page_title="MetalsPro Quant v9.1 | ترمینال کمی فلزات",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

INSTITUTIONAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800;900&display=swap');

:root {
  --bg: #060a14;
  --surface: #0c1424;
  --sub: #09101d;
  --bd: #1b283f;
  --bd-soft: rgba(148, 163, 184, 0.14);
  --txt: #f8fafc;
  --mut: #94a3b8;
  --up: #10b981;
  --dn: #ef4444;
  --warn: #f59e0b;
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
}

#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {
  visibility: hidden !important;
  display: none !important;
}

.block-container {
  max-width: 1180px !important;
  padding: 0.9rem 1rem 3.5rem 1rem !important;
}

.num {
  font-variant-numeric: tabular-nums !important;
  direction: ltr;
  unicode-bidi: embed;
  display: inline-block;
}

.up { color: var(--up); }
.dn { color: #f87171; }
.warn { color: var(--warn); }
.mut { color: var(--mut); }
.b { font-weight: 800; }
.xb { font-weight: 900; }

/* Header */
.qt-header {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-radius: 14px;
  padding: 13px 16px;
  margin-bottom: 10px;
}

.qt-flex {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.qt-badge-live {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 800;
  background: rgba(16, 185, 129, 0.12);
  color: #34d399;
  border: 1px solid rgba(16, 185, 129, 0.35);
}

.qt-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #10b981;
  display: inline-block;
}

/* Reliability Status Dots */
.qt-rel-wrap {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.qt-rel-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}

.qt-rel-green {
  background: #10b981;
  box-shadow: 0 0 6px rgba(16, 185, 129, 0.65);
}

.qt-rel-yellow {
  background: #f59e0b;
  box-shadow: 0 0 6px rgba(245, 158, 11, 0.65);
}

.qt-rel-red {
  background: #ef4444;
  box-shadow: 0 0 6px rgba(239, 68, 68, 0.65);
}

.qt-meta-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 9px;
  padding: 6px 12px;
  margin-top: 9px;
  font-size: 11.5px;
  font-weight: 700;
}

/* Macro Regime Bar */
.qt-regime {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-right: 4px solid var(--warn);
  border-radius: 12px;
  padding: 11px 14px;
  margin-bottom: 12px;
}

.qt-macro-pills {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 8px;
}

.qt-pill {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 8px;
  padding: 4px 10px;
  font-size: 11px;
  font-weight: 700;
}

/* Live Quote Cards */
.qt-quotes-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 10px;
}
@media (max-width: 760px) {
  .qt-quotes-grid { grid-template-columns: 1fr; }
}

.qt-quote-card {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-top: 3px solid var(--bd);
  border-radius: 13px;
  padding: 12px 14px;
}
.mp-au { border-top-color: var(--au); }
.mp-ag { border-top-color: var(--ag); }
.mp-cu { border-top-color: var(--cu); }

/* Export Snapshot Strip */
.qt-export-lbl {
  font-size: 11.5px;
  font-weight: 700;
  color: var(--mut);
  padding-top: 7px;
}

/* Executive Verdict 3-Line Box */
.qt-exec-box {
  background: linear-gradient(135deg, rgba(12, 20, 36, 0.98), rgba(9, 16, 29, 0.96));
  border: 1px solid var(--bd);
  border-right: 4px solid #64748b;
  border-radius: 13px;
  padding: 12px 15px;
  margin-bottom: 10px;
}

.qt-exec-list {
  list-style: none;
  margin: 7px 0 0 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.qt-exec-list li {
  position: relative;
  padding-right: 15px;
  font-size: 12.2px;
  line-height: 1.7;
  color: #e2e8f0;
}

.qt-exec-list li::before {
  content: "•";
  position: absolute;
  right: 0;
  top: 0;
  font-weight: 900;
  color: var(--mut);
}

/* Reliability Gate Warning Banner */
.qt-rel-banner {
  border-radius: 12px;
  padding: 10px 14px;
  margin-bottom: 10px;
  font-size: 11.8px;
  line-height: 1.75;
}

.qt-rel-banner-warn {
  background: rgba(245, 158, 11, 0.09);
  border: 1px solid rgba(245, 158, 11, 0.42);
  border-right: 4px solid #f59e0b;
  color: #fef3c7;
}

.qt-rel-banner-danger {
  background: rgba(239, 68, 68, 0.10);
  border: 1px solid rgba(239, 68, 68, 0.45);
  border-right: 4px solid #ef4444;
  color: #fee2e2;
}

/* Main Cards & Grids */
.qt-card {
  background: var(--surface);
  border: 1px solid var(--bd);
  border-radius: 14px;
  padding: 14px 16px;
  margin-bottom: 12px;
}

.qt-section-title {
  font-size: 13px;
  font-weight: 800;
  color: #e2e8f0;
  margin-bottom: 8px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

/* 3 Scenario Cards */
.qt-scen-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 10px 0;
}
@media (max-width: 700px) {
  .qt-scen-grid { grid-template-columns: 1fr; }
}

.qt-scen-card {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 12px;
  padding: 11px 13px;
}
.qt-scen-bull { border-top: 3px solid var(--up); }
.qt-scen-base { border-top: 3px solid #64748b; }
.qt-scen-bear { border-top: 3px solid var(--dn); }

.qt-prob-bar {
  width: 100%;
  height: 11px;
  border-radius: 999px;
  overflow: hidden;
  display: flex;
  background: #1e293b;
  margin: 8px 0 4px 0;
}

/* Key Levels & CI Strip */
.qt-levels-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
}
@media (max-width: 820px) {
  .qt-levels-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.qt-lvl-box {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 10px;
  padding: 8px 10px;
  text-align: center;
}
.qt-lvl-inv {
  border-color: rgba(239, 68, 68, 0.55);
  background: rgba(239, 68, 68, 0.08);
}

/* KPI Mini Grid */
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
  border-radius: 10px;
  padding: 8px 10px;
}

.qt-tail-tag {
  display: inline-block;
  font-size: 9.8px;
  font-weight: 700;
  color: #38bdf8;
  background: rgba(56, 189, 248, 0.10);
  border: 1px solid rgba(56, 189, 248, 0.25);
  border-radius: 6px;
  padding: 1px 6px;
  margin-right: 4px;
}

/* Analog 4 Cards */
.qt-an-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
}
@media (max-width: 560px) {
  .qt-an-grid { grid-template-columns: 1fr; }
}

.qt-an-card {
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 10px;
  padding: 9px 11px;
  font-size: 11.5px;
}

/* Audit Table */
.qt-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  margin-top: 6px;
}
.qt-table th {
  background: var(--sub);
  color: var(--mut);
  font-weight: 800;
  padding: 9px 10px;
  border-bottom: 1px solid var(--bd);
  text-align: right;
}
.qt-table td {
  padding: 9px 10px;
  border-bottom: 1px solid var(--bd-soft);
  font-variant-numeric: tabular-nums;
}

/* Popover Glossary List */
.qt-gloss-item {
  font-size: 11.8px;
  line-height: 1.7;
  padding: 6px 0;
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  color: #e2e8f0;
}
.qt-gloss-item:last-child {
  border-bottom: none;
}

/* Streamlit Widgets Override */
div.stButton > button,
div.stDownloadButton > button,
[data-testid="stPopover"] > button {
  width: 100%;
  border-radius: 10px !important;
  font-weight: 800 !important;
  font-family: 'Vazirmatn', Tahoma, sans-serif !important;
  border: 1px solid #1b283f !important;
  background-color: #0c1424 !important;
  color: #f8fafc !important;
  padding: 0.5rem 0.75rem !important;
  font-size: 12px !important;
}
div.stButton > button[kind="primary"] {
  background-color: #059669 !important;
  border-color: #059669 !important;
  color: #ffffff !important;
}
div.stDownloadButton > button:hover,
[data-testid="stPopover"] > button:hover {
  border-color: #38bdf8 !important;
  background-color: #111d33 !important;
}

[data-testid="stRadio"] > div {
  flex-direction: row !important;
  flex-wrap: wrap !important;
  gap: 10px !important;
  justify-content: flex-start !important;
  background: var(--surface);
  border: 1px solid var(--bd);
  border-radius: 11px;
  padding: 7px 12px;
}

button[data-baseweb="tab"] {
  font-family: 'Vazirmatn', Tahoma, sans-serif !important;
  font-weight: 800 !important;
  font-size: 13px !important;
}
</style>
"""

render_html(INSTITUTIONAL_CSS)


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
# 3. توابع کمکی گیت اعتبارسنجی، جمع‌بندی اجرایی، دم ضخیم و خروجی روزانه
# ==============================================================================
def get_reliability_meta(mdl: Dict) -> Dict[str, Any]:
    """استخراج یکپارچه وضعیت گیت اعتبارسنجی Brier (سبز/زرد/قرمز) هماهنگ با quant_engine."""
    bs = float(mdl.get("brier_score", 0.25))
    bss = float(mdl.get("brier_skill", 0.0))
    rel = mdl.get("reliability") if isinstance(mdl.get("reliability"), dict) else {}

    if "is_reliable" in rel:
        is_reliable = bool(rel["is_reliable"])
    else:
        is_reliable = (bs < 0.2500) and (bss > 0.0)

    raw_status = str(rel.get("status") or rel.get("tier") or rel.get("level") or "").lower()
    raw_color = str(rel.get("badge_color") or rel.get("color") or "").lower()

    if raw_status in ("green", "high", "strong", "reliable", "pass") or raw_color in (
        "#10b981",
        "#22c55e",
        "#34d399",
    ):
        tier = "green"
    elif raw_status in ("yellow", "amber", "warn", "warning", "borderline", "marginal", "moderate") or raw_color in (
        "#f59e0b",
        "#eab308",
        "#fbbf24",
    ):
        tier = "yellow"
    elif raw_status in ("red", "low", "poor", "unreliable", "fail", "danger") or raw_color in (
        "#ef4444",
        "#f87171",
        "#dc2626",
    ):
        tier = "red"
    else:
        if is_reliable and bs < 0.235 and bss > 0.03:
            tier = "green"
        elif is_reliable:
            tier = "yellow"
        else:
            tier = "red"

    tier_defaults = {
        "green": ("qt-rel-green", "#10b981", "اعتبار آماری مطلوب"),
        "yellow": ("qt-rel-yellow", "#f59e0b", "اعتبار آماری متوسط"),
        "red": ("qt-rel-red", "#ef4444", "اعتبار آماری پایین"),
    }
    dot_cls, hex_color, default_label = tier_defaults[tier]
    label = str(rel.get("label") or rel.get("badge") or default_label)
    reason = str(rel.get("reason") or rel.get("message") or rel.get("warning") or "").strip()

    return {
        "is_reliable": is_reliable,
        "tier": tier,
        "dot_cls": dot_cls,
        "color": hex_color,
        "label": label,
        "reason": reason,
        "brier_score": bs,
        "brier_skill": bss,
    }


def extract_executive_verdict(res: Dict) -> Tuple[str, List[str], str]:
    """استخراج و نرمال‌سازی جمع‌بندی اجرایی ۳ خطی از خروجی موتور کمی (با خواندن دقیق tone_color)."""
    meta = res["meta"]
    dec = meta["dec"]
    mdl = res["model"]
    proj = res["projection"]
    sc = proj["scenarios"]
    lvls = proj["levels"]
    rel_info = get_reliability_meta(mdl)

    bias_color = (
        "#10b981"
        if proj["bias_code"] == "bull"
        else ("#ef4444" if proj["bias_code"] == "bear" else "#94a3b8")
    )
    default_title = f"جمع‌بندی اجرایی ۲ هفته‌ای — {meta['short']} ({proj['bias']})"

    raw_ev = res.get("executive_verdict")
    if raw_ev is None:
        raw_ev = proj.get("executive_verdict")

    title = default_title
    bullets: List[str] = []
    accent_color = bias_color

    if isinstance(raw_ev, dict):
        title = str(raw_ev.get("headline") or raw_ev.get("title") or default_title)
        if raw_ev.get("tone_color") or raw_ev.get("color"):
            accent_color = str(raw_ev.get("tone_color") or raw_ev.get("color"))
        raw_bullets = (
            raw_ev.get("lines")
            or raw_ev.get("bullets")
            or raw_ev.get("points")
            or raw_ev.get("items")
        )
        if isinstance(raw_bullets, (list, tuple)):
            bullets = [str(b).strip() for b in raw_bullets if str(b).strip()]
        else:
            for k in ("summary", "direction", "signal", "drivers", "context", "risk", "invalidation", "action"):
                v = raw_ev.get(k)
                if isinstance(v, str) and v.strip():
                    bullets.append(v.strip())
    elif isinstance(raw_ev, (list, tuple)):
        bullets = [str(b).strip() for b in raw_ev if str(b).strip()]
    elif isinstance(raw_ev, str) and raw_ev.strip():
        lines = [ln.lstrip("•-*– ").strip() for ln in raw_ev.splitlines() if ln.strip()]
        bullets = lines

    if not bullets:
        bullets = [
            (
                f"تمایل غالب ۱۰ روزه «{proj['bias']}» با احتمال صعود لجستیک "
                f"{fmt_dec(mdl['p_up_live'] * 100.0, 1)}٪ "
                f"(Bull {to_fa(sc['bull']['prob'])}٪ / Base {to_fa(sc['base']['prob'])}٪ / Bear {to_fa(sc['bear']['prob'])}٪)."
            ),
            (
                f"محدوده هدف صعودی ${fmt_dec(sc['bull']['target'], dec)} و هدف نزولی "
                f"${fmt_dec(sc['bear']['target'], dec)} با نوسان مورد انتظار ±{fmt_dec(proj['sigma_10d_pct'], 2)}٪."
            ),
            (
                f"سطح ابطال تحلیل ${fmt_dec(lvls['invalidation'], dec)} و امتیاز اعتبارسنجی "
                f"WF Brier برابر {rel_info['brier_score']:.4f} ({rel_info['label']})."
            ),
        ]

    return title, bullets[:3], accent_color


def extract_fat_tail_coeff_text(cone: Dict, proj: Dict, level: int) -> str:
    """استخراج دقیق ضرایب نامتقارن دم ضخیم تجربی (k68_lo/k68_hi و k95_lo/k95_hi) برای نمایش روی کارت KPI."""
    # اولویت اول: ساختار دقیق خروجی quant_engine v9.1 درون cone["tail_multipliers"]
    for container_key in ("tail_multipliers", "multipliers", "fat_tail"):
        sub = cone.get(container_key)
        if isinstance(sub, dict):
            lo_key, hi_key = f"k{level}_lo", f"k{level}_hi"
            if lo_key in sub and hi_key in sub and sub[lo_key] is not None and sub[hi_key] is not None:
                lo_v = abs(float(sub[lo_key]))
                hi_v = abs(float(sub[hi_key]))
                return f"−{fmt_dec(lo_v, 2)}σ / +{fmt_dec(hi_v, 2)}σ"

            for key_opt in (level, str(level), f"k{level}", f"z{level}", f"p{level}"):
                if key_opt in sub and sub[key_opt] is not None:
                    val = sub[key_opt]
                    if isinstance(val, (list, tuple)) and len(val) == 2:
                        return f"−{fmt_dec(abs(float(val[0])), 2)}σ / +{fmt_dec(abs(float(val[1])), 2)}σ"
                    return f"±{fmt_dec(abs(float(val)), 2)}σ"

    # اولویت دوم: کلیدهای مسطح احتمالی
    asym_pairs = [
        (f"k{level}_lo", f"k{level}_hi"),
        (f"k{level}_dn", f"k{level}_up"),
        (f"z{level}_lo", f"z{level}_hi"),
        (f"z{level}_dn", f"z{level}_up"),
    ]
    for k_dn, k_up in asym_pairs:
        if k_dn in cone and k_up in cone and cone[k_dn] is not None and cone[k_up] is not None:
            dn_v = abs(float(cone[k_dn]))
            up_v = abs(float(cone[k_up]))
            return f"−{fmt_dec(dn_v, 2)}σ / +{fmt_dec(up_v, 2)}σ"

    # Fallback: برآورد ضریب مؤثر از پهنای واقعی بازه
    end_key = f"end_{level}"
    sigma_pct = float(proj.get("sigma_10d_pct") or 0.0)
    if end_key in cone and sigma_pct > 0:
        lo, hi = float(cone[end_key][0]), float(cone[end_key][1])
        ref_px = float((lo + hi) / 2.0)
        if ref_px > 0 and hi > lo:
            half_width_pct = ((hi - lo) / (2.0 * ref_px)) * 100.0
            eff_sigma = half_width_pct / sigma_pct
            return f"±{fmt_dec(eff_sigma, 2)}σ"

    return ""


def _tehran_iso_date() -> str:
    """تاریخ میلادی امروز به وقت تهران برای نام‌گذاری فایل‌های آرشیو."""
    tz_tehran = timezone(timedelta(hours=3, minutes=30))
    return datetime.now(tz_tehran).strftime("%Y-%m-%d")


def build_daily_snapshot_exports(
    master_data: Dict, quotes: Dict, evals: Dict[str, Dict], dt_lbl: Dict[str, str]
) -> Tuple[str, bytes, str]:
    """تولید گزارش خلاصه روزانه به دو فرمت Markdown فارسی و CSV سازگار با اکسل (utf-8-sig)."""
    iso_date = _tehran_iso_date()
    sample_res = next((r for r in evals.values() if "macro_regime" in r), None)
    reg_label = "نامشخص"
    reg_summary = ""
    reg_metrics: Dict[str, Any] = {}
    if sample_res:
        reg = sample_res["macro_regime"]
        reg_label = str(reg.get("label", "نامشخص"))
        reg_summary = str(reg.get("summary", ""))
        reg_metrics = reg.get("metrics", {})

    md_lines: List[str] = [
        "# گزارش خلاصه روزانه MetalsPro Quant v9.1",
        "",
        f"- **تاریخ جلالی:** {dt_lbl['jalali']}",
        f"- **تاریخ میلادی:** {dt_lbl['greg']} (ساعت تهران: {dt_lbl['clock']})",
        f"- **افق پیش‌بینی:** ۲ هفته آینده ({HORIZON_DAYS} روز معاملاتی)",
        f"- **رژیم کلان بازار:** {reg_label}",
    ]
    if reg_metrics:
        md_lines.append(
            f"- **نماگرهای کلان:** DXY = {reg_metrics.get('dxy_now', 0):.2f} "
            f"({reg_metrics.get('dxy_20d_pct', 0):+.2f}% ۲۰ روزه) | "
            f"TIPS 10Y = {reg_metrics.get('tips_now', 0):.2f}% "
            f"({reg_metrics.get('tips_20d_bps', 0):+.0f} bps) | "
            f"GSR = {reg_metrics.get('gsr_now', 0):.1f} | "
            f"نسبت مس/طلا (۲۰ روزه) = {reg_metrics.get('cu_au_20d_pct', 0):+.2f}%"
        )
    if reg_summary:
        md_lines.append(f"- **تفسیر رژیم کلان:** {reg_summary}")

    md_lines.extend(
        [
            "",
            "## جدول خلاصه پیش‌بینی ۲ هفته‌ای فلزات",
            "",
            "| فلز | قیمت فعلی | تغییر روزانه | تمایل غالب | Bull / Base / Bear | بازه ۶۸٪ (دم ضخیم) | بازه ۹۵٪ (دم ضخیم) | سطح ابطال | WF Brier | وضعیت اعتبار |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    csv_rows: List[Dict[str, Any]] = []
    detail_sections: List[str] = []

    for m in ("xau", "xag", "cu"):
        meta = METALS_META[m]
        q = quotes[m]
        r = evals[m]
        dec = meta["dec"]
        unit_suffix = "/lb" if m == "cu" else "/oz"
        px_str = f"${q['price']:,.{dec}f}{unit_suffix}"

        if "model" not in r or "projection" not in r:
            continue

        mdl = r["model"]
        proj = r["projection"]
        sc = proj["scenarios"]
        cone = proj["cone"]
        lvls = proj["levels"]
        rel_info = get_reliability_meta(mdl)
        k68_txt = extract_fat_tail_coeff_text(cone, proj, 68)
        k95_txt = extract_fat_tail_coeff_text(cone, proj, 95)

        r68_str = f"${cone['end_68'][0]:,.{dec}f} – ${cone['end_68'][1]:,.{dec}f}"
        r95_str = f"${cone['end_95'][0]:,.{dec}f} – ${cone['end_95'][1]:,.{dec}f}"
        inv_str = f"${lvls['invalidation']:,.{dec}f}"
        prob_str = f"{sc['bull']['prob']}% / {sc['base']['prob']}% / {sc['bear']['prob']}%"
        rel_status_txt = f"{'معتبر' if rel_info['is_reliable'] else 'هشدار اعتبار'} ({rel_info['label']})"

        md_lines.append(
            f"| {meta['name']} | {px_str} | {q['day_chg']:+.2f}% | {proj['bias']} | "
            f"{prob_str} | {r68_str} | {r95_str} | {inv_str} | "
            f"{rel_info['brier_score']:.4f} | {rel_status_txt} |"
        )

        _, bullets, _ = extract_executive_verdict(r)
        sec_lines = [
            f"### {meta['name']} (`{meta['ticker']}`)",
            f"- **قیمت فعلی:** {px_str} (تغییر روزانه: {q['day_chg']:+.2f}% | منبع: {q['source']})",
            f"- **احتمال صعود لجستیک:** {mdl['p_up_live']*100:.1f}% | **نوسان ۱۰ روزه (۱σ):** ±{proj['sigma_10d_pct']:.2f}%",
            f"- **سناریوها:** Bull {sc['bull']['prob']}% (هدف ${sc['bull']['target']:,.{dec}f}) | "
            f"Base {sc['base']['prob']}% (${sc['base']['low']:,.{dec}f}–${sc['base']['high']:,.{dec}f}) | "
            f"Bear {sc['bear']['prob']}% (هدف ${sc['bear']['target']:,.{dec}f})",
            f"- **مخروط دم ضخیم تجربی:** بازه ۶۸٪ [{r68_str}] ({k68_txt or 'تجربی'}) | بازه ۹۵٪ [{r95_str}] ({k95_txt or 'تجربی'})",
            f"- **سطح ابطال (Invalidation):** {inv_str} — {lvls['inv_desc']}",
            f"- **ممیزی Walk-Forward:** WF Brier = {rel_info['brier_score']:.4f} | "
            f"Brier Skill = {rel_info['brier_skill']*100:+.2f}% | گیت اعتبارسنجی: {rel_status_txt}",
        ]
        if not rel_info["is_reliable"]:
            sec_lines.append(
                "- **⚠️ هشدار گیت اعتبارسنجی:** امتیاز Brier بالای مرز ۰.۲۵۰۰ یا بدون مهارت مثبت است؛ "
                "صرفاً برای مدیریت ریسک و سطوح ابطال استفاده شود."
            )
        sec_lines.append("- **جمع‌بندی اجرایی:**")
        for b in bullets:
            sec_lines.append(f"  - {b}")
        sec_lines.append("")
        detail_sections.extend(sec_lines)

        csv_rows.append(
            {
                "تاریخ_جلالی": dt_lbl["jalali"],
                "تاریخ_میلادی": iso_date,
                "ساعت_تهران": dt_lbl["clock"],
                "رژیم_کلان": reg_label,
                "فلز": meta["name"],
                "نماد": meta["ticker"],
                "قیمت_فعلی": round(float(q["price"]), dec),
                "واحد": unit_suffix.lstrip("/"),
                "تغییر_روزانه_درصد": round(float(q["day_chg"]), 2),
                "تمایل_غالب": proj["bias"],
                "احتمال_صعود_لجستیک_درصد": round(float(mdl["p_up_live"] * 100.0), 1),
                "احتمال_Bull_درصد": int(sc["bull"]["prob"]),
                "احتمال_Base_درصد": int(sc["base"]["prob"]),
                "احتمال_Bear_درصد": int(sc["bear"]["prob"]),
                "هدف_Bull": round(float(sc["bull"]["target"]), dec),
                "هدف_Bear": round(float(sc["bear"]["target"]), dec),
                "کف_بازه_68_دم_ضخیم": round(float(cone["end_68"][0]), dec),
                "سقف_بازه_68_دم_ضخیم": round(float(cone["end_68"][1]), dec),
                "کف_بازه_95_دم_ضخیم": round(float(cone["end_95"][0]), dec),
                "سقف_بازه_95_دم_ضخیم": round(float(cone["end_95"][1]), dec),
                "سطح_ابطال": round(float(lvls["invalidation"]), dec),
                "WF_Brier_Score": round(rel_info["brier_score"], 4),
                "Brier_Skill_درصد": round(rel_info["brier_skill"] * 100.0, 2),
                "معتبر_آماری": "بله" if rel_info["is_reliable"] else "خیر",
                "منبع_داده": master_data["sources"].get(m, q["source"]),
            }
        )

    md_lines.extend(["", "## جزئیات و جمع‌بندی اجرایی هر فلز", ""])
    md_lines.extend(detail_sections)
    md_lines.append("---")
    md_lines.append(
        "*تولید شده توسط MetalsPro Quant v9.1 (Expanding-Window Walk-Forward L2 · Fat-Tail Empirical Cone). "
        "این خروجی صرفاً ابزار تحلیل کمی و مدیریت ریسک است.*"
    )

    md_text = "\n".join(md_lines)
    csv_bytes = pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8-sig")
    return md_text, csv_bytes, iso_date


# ==============================================================================
# 4. کامپوننت‌های رندر بخش‌های رابط کاربری
# ==============================================================================
def render_glossary_popover() -> None:
    """نمایش راهنمای مینیمال ۷ اصطلاح کلیدی کمی بدون شلوغ کردن صفحه."""
    with st.popover("❔ راهنمای شاخص‌ها", use_container_width=True):
        render_html(
            """
            <div style="font-size:13px;font-weight:900;color:#38bdf8;margin-bottom:6px">
              راهنمای سریع شاخص‌های MetalsPro Quant v9.1
            </div>
            <div class="qt-gloss-item">
              <b style="color:#f8fafc">۱) WF Brier Score (مرز ۰.۲۵۰۰):</b>
              میانگین مربع خطای احتمالات خارج از نمونه؛ هرچه کمتر از <span class="num">0.2500</span> باشد مدل از حدس ۵۰/۵۰ دقیق‌تر است.
            </div>
            <div class="qt-gloss-item">
              <b style="color:#f8fafc">۲) Brier Skill:</b>
              درصد بهبود دقت مدل نسبت به پیش‌بینی نرخ پایه تاریخی؛ مقادیر مثبت نشانه وجود مهارت آماری واقعی است.
            </div>
            <div class="qt-gloss-item">
              <b style="color:#f8fafc">۳) Wilson 95% CI:</b>
              بازه اطمینان ۹۵٪ برای نرخ برد فصلی که خطای نمونه‌گیری در داده‌های محدود ۱۵ ساله را دقیق لحاظ می‌کند.
            </div>
            <div class="qt-gloss-item">
              <b style="color:#f8fafc">۴) CMF 20d (جریان ETF):</b>
              شاخص جریان پول چایکین ۲۰ روزه روی ETFهای شاخص (GLD / SLV / CPER) برای رصد ورود یا خروج سرمایه نهادی.
            </div>
            <div class="qt-gloss-item">
              <b style="color:#f8fafc">۵) مخروط دم ضخیم (Fat-Tail):</b>
              بازه‌های ۶۸٪ و ۹۵٪ مستخرج از چندک‌های تجربی بازده واقعی همان فلز (به‌جای فرض نرمال) برای پوشش شوک‌های قیمتی.
            </div>
            <div class="qt-gloss-item">
              <b style="color:#f8fafc">۶) سطح ابطال (Invalidation):</b>
              مرز قیمتی مبتنی بر ساختار و ATR که تثبیت قیمت فراتر از آن سناریوی غالب مدل را بی‌اعتبار می‌کند.
            </div>
            <div class="qt-gloss-item">
              <b style="color:#f8fafc">۷) فیلتر ۲.۵ برابری ایران:</b>
              شرط برتری دست‌کم ۲.۵ برابری پتانسیل حرکت جهانی نسبت به هزینه کل مبادله و اسپرد بازار داخل برای توجیه معامله.
            </div>
            """
        )


def render_header_and_macro(master_data: Dict, quotes: Dict, evals: Dict[str, Dict]) -> None:
    dt_lbl = live_date_labels()
    c_hdr, c_btn, c_pop = st.columns([4.35, 1.15, 1.25])
    with c_hdr:
        render_html(
            f"""
            <div class="qt-header">
              <div class="qt-flex">
                <div>
                  <span style="font-size:18px;font-weight:900;letter-spacing:-0.2px">MetalsPro Quant v9.1</span>
                  <span class="mut" style="font-size:11.5px;margin-right:8px">ترمینال کمی پیش‌بینی ۲ هفته‌ای (۱۰ روز معاملاتی) · L2 Walk-Forward</span>
                </div>
                <span class="qt-badge-live"><span class="qt-dot"></span>داده واقعی OHLCV + FRED</span>
              </div>
              <div class="qt-meta-strip">
                <span>{dt_lbl['jalali']}</span>
                <span class="num" style="color:#38bdf8">{dt_lbl['greg']}</span>
                <span>ساعت تهران: <span class="up num">{dt_lbl['clock']}</span></span>
              </div>
            </div>
            """
        )
    with c_btn:
        render_html("<div style='height:8px'></div>")
        if st.button("🔄 بروزرسانی زنده", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    with c_pop:
        render_html("<div style='height:8px'></div>")
        render_glossary_popover()

    # نوار رژیم کلان
    sample_res = next((r for r in evals.values() if "macro_regime" in r), None)
    if sample_res:
        reg = sample_res["macro_regime"]
        mt = reg["metrics"]
        dxy_cls = "dn" if mt["dxy_20d_pct"] > 0.5 else ("up" if mt["dxy_20d_pct"] < -0.5 else "mut")
        tips_cls = "dn" if mt["tips_20d_bps"] > 5 else ("up" if mt["tips_20d_bps"] < -5 else "mut")
        cuau_cls = "up" if mt["cu_au_20d_pct"] > 0 else "dn"
        render_html(
            f"""
            <div class="qt-regime" style="border-right-color:{reg['color']}">
              <div class="qt-flex">
                <div>
                  <span class="mut" style="font-size:11px;font-weight:700">رژیم کلان فعلی بازار:</span>
                  <span class="xb" style="font-size:14px;color:{reg['color']};margin-right:6px">{reg['label']}</span>
                </div>
                <span class="mut" style="font-size:11px">منبع کلان: {master_data['sources'].get('dxy','DXY')} · {master_data['sources'].get('tips','FRED')}</span>
              </div>
              <div class="mut" style="font-size:11.5px;margin-top:4px">{reg['summary']}</div>
              <div class="qt-macro-pills">
                <span class="qt-pill">DXY: <span class="num">{fmt_dec(mt['dxy_now'], 2)}</span> (<span class="{dxy_cls} num">{fmt_pct(mt['dxy_20d_pct'], 2)}</span> ۲۰ روزه)</span>
                <span class="qt-pill">TIPS 10Y: <span class="num">{fmt_dec(mt['tips_now'], 2)}٪</span> (<span class="{tips_cls} num">{to_fa(f"{mt['tips_20d_bps']:+.0f}")} bps</span> ۲۰ روزه)</span>
                <span class="qt-pill">GSR (طلا/نقره): <span class="num">{fmt_dec(mt['gsr_now'], 1)}</span> (<span class="mut num">Z={fmt_dec(mt['gsr_z'], 2)}</span>)</span>
                <span class="qt-pill">نسبت مس/طلا (۲۰ روزه): <span class="{cuau_cls} num">{fmt_pct(mt['cu_au_20d_pct'], 2)}</span></span>
              </div>
            </div>
            """
        )

    # کارت‌های نرخ هم‌جنس سه فلز + نقطه رنگی گیت اعتبارسنجی Brier
    cards = []
    for m in ("xau", "xag", "cu"):
        meta = METALS_META[m]
        q = quotes[m]
        r = evals[m]
        dec = meta["dec"]
        chg_cls = "up" if q["day_chg"] >= 0 else "dn"
        main_px = f"${fmt_dec(q['price'], dec)}" + ("/lb" if m == "cu" else "")

        if m == "cu":
            mt_px = fmt_dec(q["price"] * LB_TO_MT, 0)
            oz_px = fmt_dec(q["price"] / LB_TO_TOZ, 3)
            sub_line = f"کلوز آتی قبل: ${fmt_dec(q['prev_close'], dec)} · ${mt_px}/تن · ${oz_px}/اونس"
        else:
            sub_line = f"کلوز آتی قبل (هم‌جنس): ${fmt_dec(q['prev_close'], dec)}"

        spot_line = ""
        if q.get("spot_ref") is not None:
            spot_line = (
                f'<div class="mut" style="font-size:10.5px;margin-top:3px">'
                f'مرجع مستقل نقدی ({q["spot_source"]}): <span class="num">${fmt_dec(q["spot_ref"], dec)}</span>'
                f'</div>'
            )

        brier_badge = ""
        if "model" in r:
            sc = r["projection"]["scenarios"]
            rel_info = get_reliability_meta(r["model"])
            brier_badge = (
                f'<div class="qt-flex" style="margin-top:8px;padding-top:7px;border-top:1px solid var(--bd-soft);font-size:11px">'
                f'<span>Bull <b class="up">{to_fa(sc["bull"]["prob"])}٪</b> · Base <b class="mut">{to_fa(sc["base"]["prob"])}٪</b> · Bear <b class="dn">{to_fa(sc["bear"]["prob"])}٪</b></span>'
                f'<span class="qt-rel-wrap" title="گیت اعتبارسنجی: {rel_info["label"]}">'
                f'<span class="qt-rel-dot {rel_info["dot_cls"]}"></span>'
                f'<span class="mut">Brier: <b class="num" style="color:{rel_info["color"]}">{rel_info["brier_score"]:.4f}</b></span>'
                f'</span>'
                f'</div>'
            )

        cards.append(
            f'<div class="qt-quote-card {meta["css"]}">'
            f'<div class="qt-flex">'
            f'<span class="b" style="font-size:12px;color:{meta["color"]}">{meta["name"]}</span>'
            f'<span class="{chg_cls} xb num" style="font-size:12px">{fmt_pct(q["day_chg"], 2)}</span>'
            f'</div>'
            f'<div class="num xb" style="font-size:22px;margin:4px 0 2px 0">{main_px}</div>'
            f'<div class="mut" style="font-size:10.5px">{sub_line}</div>'
            f'{spot_line}'
            f'<div class="mut" style="font-size:10px;margin-top:2px">منبع: {q["source"]}</div>'
            f'{brier_badge}'
            f'</div>'
        )
    render_html(f'<div class="qt-quotes-grid">{"".join(cards)}</div>')

    # نوار مینیمال دانلود گزارش خلاصه روزانه (Daily Snapshot Export)
    md_report, csv_report, iso_date = build_daily_snapshot_exports(master_data, quotes, evals, dt_lbl)
    c_exp_lbl, c_exp_md, c_exp_csv = st.columns([3.4, 1.35, 1.35])
    with c_exp_lbl:
        render_html(
            '<div class="qt-export-lbl">📦 آرشیو روزانه پیش‌بینی‌های ۲ هفته‌ای (ذخیره اسنپ‌شات برای بررسی دقت آتی):</div>'
        )
    with c_exp_md:
        st.download_button(
            label="📄 گزارش روزانه (Markdown)",
            data=md_report.encode("utf-8"),
            file_name=f"metalspro_snapshot_{iso_date}.md",
            mime="text/markdown; charset=utf-8",
            use_container_width=True,
        )
    with c_exp_csv:
        st.download_button(
            label="📊 جدول اکسل (CSV)",
            data=csv_report,
            file_name=f"metalspro_snapshot_{iso_date}.csv",
            mime="text/csv; charset=utf-8",
            use_container_width=True,
        )
    render_html("<div style='height:4px'></div>")


def render_metal_terminal_tab(res: Dict) -> None:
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

    bias_color = (
        "#10b981"
        if proj["bias_code"] == "bull"
        else ("#ef4444" if proj["bias_code"] == "bear" else "#94a3b8")
    )
    p_up_pct = mdl["p_up_live"] * 100.0
    p2w_cls = "up" if res["past_2w_ret"] >= 0 else "dn"
    macd_cls = "up" if ind["macd_hist"] >= 0 else "dn"
    ema_state = "صعودی (EMA20 > EMA50)" if ind["ema20"] >= ind["ema50"] else "نزولی (EMA20 < EMA50)"
    ema_cls = "up" if ind["ema20"] >= ind["ema50"] else "dn"

    # ۱. باکس جمع‌بندی اجرایی ۳ خطی (Executive Verdict) قبل از کارت سناریوها
    ev_title, ev_bullets, ev_accent = extract_executive_verdict(res)
    ev_items_html = "".join(f"<li>{line}</li>" for line in ev_bullets)
    render_html(
        f"""
        <div class="qt-exec-box" style="border-right-color:{ev_accent}">
          <div class="qt-flex">
            <span class="xb" style="font-size:13.5px;color:#f8fafc">{ev_title}</span>
            <span class="qt-rel-wrap" style="font-size:11px;font-weight:800;color:{rel_info['color']}">
              <span class="qt-rel-dot {rel_info['dot_cls']}"></span>
              گیت اعتبارسنجی: {rel_info['label']} (Brier: <span class="num">{rel_info['brier_score']:.4f}</span>)
            </span>
          </div>
          <ul class="qt-exec-list">{ev_items_html}</ul>
        </div>
        """
    )

    # ۲. نوار هشدار گیت اعتبارسنجی آماری در صورت پایین بودن اعتبار مدل
    if not rel_info["is_reliable"]:
        banner_cls = "qt-rel-banner-danger" if rel_info["tier"] == "red" else "qt-rel-banner-warn"
        extra_reason = f" ({rel_info['reason']})" if rel_info["reason"] else ""
        render_html(
            f"""
            <div class="qt-rel-banner {banner_cls}">
              <b>⚠️ هشدار گیت اعتبارسنجی آماری ({meta['short']}):</b>
              امتیاز <span class="num b">WF Brier = {rel_info['brier_score']:.4f}</span>
              (با <span class="num b">Brier Skill = {rel_info['brier_skill']*100:+.2f}%</span>)
              بالای مرز تصادفی <span class="num">0.2500</span> یا فاقد مهارت مثبت تأییدشده است{extra_reason}.
              خروجی این فلز <b>سیگنال قطعی جهت‌گیری محسوب نمی‌شود</b> و باید صرفاً برای
              <b>مدیریت ریسک، ارزیابی دامنه نوسان و سطوح ابطال</b> استفاده شود.
            </div>
            """
        )

    # استخراج شفاف ضرایب نامتقارن دم ضخیم تجربی برای کارت‌های KPI بازه ۶۸٪ و ۹۵٪
    tail_68_txt = extract_fat_tail_coeff_text(cone, proj, 68)
    tail_95_txt = extract_fat_tail_coeff_text(cone, proj, 95)
    tail_68_badge = f"دم ضخیم تجربی · {tail_68_txt}" if tail_68_txt else "دم ضخیم تجربی"
    tail_95_badge = f"دم ضخیم تجربی · {tail_95_txt}" if tail_95_txt else "دم ضخیم تجربی"

    # استخراج دقیق CMF 20d (جریان پول ETF) از feature_snapshot
    cmf_val = res.get("feature_snapshot", {}).get("etf_flow_20d")
    if cmf_val is None:
        cmf_val = ind.get("cmf20") if ind.get("cmf20") is not None else ind.get("etf_cmf20")
    cmf_snippet = ""
    if cmf_val is not None:
        cmf_f = float(cmf_val)
        cmf_cls = "up" if cmf_f > 0.02 else ("dn" if cmf_f < -0.02 else "mut")
        cmf_snippet = f' &nbsp;|&nbsp; CMF 20d (ETF): <span class="{cmf_cls} num b">{fmt_pct(cmf_f * 100.0, 1)}</span>'

    # ۳. کارت خلاصه برآیند مدل + ۳ سناریو (Bull / Base / Bear)
    render_html(
        f"""
        <div class="qt-card">
          <div class="qt-flex">
            <div>
              <span class="xb" style="font-size:16px;color:{meta['color']}">برآیند کمی ۲ هفته آینده — {meta['name']}</span>
              <span style="margin-right:10px;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:800;
                           background:rgba(148,163,184,0.12);color:{bias_color};border:1px solid {bias_color}">
                تمایل غالب: {proj['bias']}
              </span>
            </div>
            <div class="mut" style="font-size:11.5px;font-weight:700">
              احتمال صعود لجستیک: <span class="num xb" style="color:#f8fafc">{fmt_dec(p_up_pct, 1)}٪</span>
              &nbsp;|&nbsp; نوسان ۱۰ روزه (۱σ): <span class="num" style="color:#f8fafc">±{fmt_dec(proj['sigma_10d_pct'], 2)}٪</span>
              &nbsp;|&nbsp; ۲ هفته اخیر: <span class="{p2w_cls} num b">{fmt_pct(res['past_2w_ret'], 2)}</span>{cmf_snippet}
            </div>
          </div>

          <div class="qt-prob-bar">
            <div style="width:{sc['bull']['prob']}%;background:#10b981"></div>
            <div style="width:{sc['base']['prob']}%;background:#64748b"></div>
            <div style="width:{sc['bear']['prob']}%;background:#ef4444"></div>
          </div>

          <div class="qt-scen-grid">
            <div class="qt-scen-card qt-scen-bull">
              <div class="qt-flex">
                <span class="up xb" style="font-size:13px">سناریوی صعودی (Bull)</span>
                <span class="up xb num" style="font-size:18px">{to_fa(sc['bull']['prob'])}٪</span>
              </div>
              <div class="mut" style="font-size:11px;margin-top:5px">عبور از <span class="num">${fmt_dec(sc['bull']['threshold'], dec)}</span></div>
              <div style="font-size:12px;margin-top:3px">هدف مورد انتظار: <b class="up num">${fmt_dec(sc['bull']['target'], dec)}</b></div>
            </div>

            <div class="qt-scen-card qt-scen-base">
              <div class="qt-flex">
                <span class="xb" style="font-size:13px;color:#cbd5e1">سناریوی خنثی / رنج (Base)</span>
                <span class="xb num" style="font-size:18px;color:#e2e8f0">{to_fa(sc['base']['prob'])}٪</span>
              </div>
              <div class="mut" style="font-size:11px;margin-top:5px">نوسان درون باند ±۰٫۳۵σ</div>
              <div style="font-size:12px;margin-top:3px">محدوده: <b class="num">${fmt_dec(sc['base']['low'], dec)} – ${fmt_dec(sc['base']['high'], dec)}</b></div>
            </div>

            <div class="qt-scen-card qt-scen-bear">
              <div class="qt-flex">
                <span class="dn xb" style="font-size:13px">سناریوی نزولی (Bear)</span>
                <span class="dn xb num" style="font-size:18px">{to_fa(sc['bear']['prob'])}٪</span>
              </div>
              <div class="mut" style="font-size:11px;margin-top:5px">شکست زیر <span class="num">${fmt_dec(sc['bear']['threshold'], dec)}</span></div>
              <div style="font-size:12px;margin-top:3px">هدف نزولی: <b class="dn num">${fmt_dec(sc['bear']['target'], dec)}</b></div>
            </div>
          </div>

          <div class="qt-kpi-grid">
            <div class="qt-kpi">
              <div class="mut" style="font-size:10.5px">
                بازه قیمتی اطمینان ۶۸٪ (۱۰ روزه)
                <span class="qt-tail-tag">({tail_68_badge})</span>
              </div>
              <div class="num b" style="font-size:12.5px;margin-top:4px">${fmt_dec(cone['end_68'][0], dec)} — ${fmt_dec(cone['end_68'][1], dec)}</div>
            </div>
            <div class="qt-kpi">
              <div class="mut" style="font-size:10.5px">
                بازه قیمتی اطمینان ۹۵٪ (۱۰ روزه)
                <span class="qt-tail-tag">({tail_95_badge})</span>
              </div>
              <div class="num b" style="font-size:12.5px;margin-top:4px">${fmt_dec(cone['end_95'][0], dec)} — ${fmt_dec(cone['end_95'][1], dec)}</div>
            </div>
            <div class="qt-kpi">
              <div class="mut" style="font-size:10.5px">Wilder RSI(14) · MACD Hist</div>
              <div class="b" style="font-size:12.5px;margin-top:4px">
                <span class="num">{fmt_dec(ind['rsi14'], 1)}</span>
                &nbsp;|&nbsp;
                <span class="{macd_cls} num">{fmt_dec(ind['macd_hist'], dec)}</span>
              </div>
            </div>
            <div class="qt-kpi">
              <div class="mut" style="font-size:10.5px">ساختار روند · ATR10/ATR50</div>
              <div class="b" style="font-size:11.5px;margin-top:4px">
                <span class="{ema_cls}">{ema_state}</span> · <span class="num">{fmt_dec(ind['atr_ratio'], 2)}x</span>
              </div>
            </div>
          </div>

          <div class="qt-levels-grid">
            <div class="qt-lvl-box">
              <div class="mut" style="font-size:10.5px">حمایت ۲ (۵۰ روزه)</div>
              <div class="up b num" style="font-size:13px;margin-top:2px">${fmt_dec(lvls['support_2'], dec)}</div>
            </div>
            <div class="qt-lvl-box">
              <div class="mut" style="font-size:10.5px">حمایت ۱ (ساختاری)</div>
              <div class="up b num" style="font-size:13px;margin-top:2px">${fmt_dec(lvls['support_1'], dec)}</div>
            </div>
            <div class="qt-lvl-box qt-lvl-inv">
              <div class="dn b" style="font-size:10.5px">سطح ابطال تحلیل (Invalidation)</div>
              <div class="dn xb num" style="font-size:14px;margin-top:2px">${fmt_dec(lvls['invalidation'], dec)}</div>
            </div>
            <div class="qt-lvl-box">
              <div class="mut" style="font-size:10.5px">مقاومت ۱ (ساختاری)</div>
              <div style="color:#38bdf8" class="b num" style="font-size:13px;margin-top:2px">${fmt_dec(lvls['resistance_1'], dec)}</div>
            </div>
            <div class="qt-lvl-box">
              <div class="mut" style="font-size:10.5px">مقاومت ۲ (۵۰ روزه)</div>
              <div style="color:#38bdf8" class="b num" style="font-size:13px;margin-top:2px">${fmt_dec(lvls['resistance_2'], dec)}</div>
            </div>
          </div>
          <div class="mut" style="font-size:11px;margin-top:7px">⚠️ {lvls['inv_desc']} (ATR14 روزانه: <span class="num">${fmt_dec(lvls['atr14'], dec)}</span>)</div>
        </div>
        """
    )

    # ۴. نمودار اصلی ۲ هفته اخیر + مخروط اطمینان ۶۸٪ و ۹۵٪ (دم ضخیم تجربی)
    st.plotly_chart(chart_price_and_cone(res), use_container_width=True, config={"displayModeBar": False})

    # ۵. ردیف دو ستونه: ماژول تطبیق الگوی ۱۴۰۰ تا T-15 و ماژول فصلی ۱۵ ساله
    col_an, col_seas = st.columns([1.15, 1.0])

    with col_an:
        embargo_dt_fa = (
            date_to_jalali_str(analogs["embargo_cutoff_date"])
            if analogs.get("embargo_cutoff_date")
            else "—"
        )
        render_html(
            f"""
            <div class="qt-card" style="margin-bottom:8px;padding:11px 14px">
              <div class="qt-section-title" style="margin-bottom:3px">
                <span>ماژول ۲ · تطبیق الگوی چندبعدی (۱۴۰۰ تا T-{to_fa(ANALOG_EMBARGO_DAYS)})</span>
                <span class="mut" style="font-size:10.5px">سقف مجاز بدون نشت: {embargo_dt_fa}</span>
              </div>
              <div class="mut" style="font-size:11px">
                جستجو میان <b style="color:#e2e8f0">{to_fa(analogs['n_candidates'])}</b> پنجره واقعی بر پایه شکل مسیر نرمال‌شده، نسبت ATR10/ATR50 و RSI14 · احتمال کرنل الگو: <b class="num" style="color:#e2e8f0">{fmt_dec(analogs['kernel_prob_up']*100, 1)}٪</b>
              </div>
            </div>
            """
        )
        st.plotly_chart(chart_analog_overlay(res), use_container_width=True, config={"displayModeBar": False})

        an_cards = []
        for idx, a in enumerate(analogs.get("top_analogs", []), start=1):
            nc = "up" if a["next_pct"] >= 0 else "dn"
            pc = "up" if a["prev_pct"] >= 0 else "dn"
            an_cards.append(
                f'<div class="qt-an-card">'
                f'<div class="qt-flex">'
                f'<span class="b">#{to_fa(idx)} · {a["jalali_end"]}</span>'
                f'<span style="color:#38bdf8" class="b">شباهت {to_fa(a["sim"])}٪</span>'
                f'</div>'
                f'<div class="qt-flex" style="margin-top:5px">'
                f'<span class="mut">۲ هفته قبل: <b class="{pc} num">{fmt_pct(a["prev_pct"], 1)}</b></span>'
                f'<span>۲ هفته بعد: <b class="{nc} num">{fmt_pct(a["next_pct"], 2)}</b></span>'
                f'</div>'
                f'<div class="mut" style="font-size:10.5px;margin-top:4px">'
                f'RSI: <span class="num">{fmt_dec(a["rsi14"], 1)}</span> · ATR10/50: <span class="num">{fmt_dec(a["atr_ratio"], 2)}x</span>'
                f'</div>'
                f'</div>'
            )
        if an_cards:
            render_html(f'<div class="qt-an-grid">{"".join(an_cards)}</div>')

    with col_seas:
        wr_cls = "up" if seas["win_rate"] >= 0.55 else ("dn" if seas["win_rate"] <= 0.45 else "mut")
        med_cls = "up" if seas["median_ret"] >= 0 else "dn"
        render_html(
            f"""
            <div class="qt-card" style="margin-bottom:8px;padding:11px 14px">
              <div class="qt-section-title" style="margin-bottom:6px">
                <span>ماژول ۱ · موتور فصلی {to_fa(SEASONALITY_YEARS)} ساله</span>
                <span class="mut" style="font-size:10.5px">نمونه واقعی: {to_fa(seas['n_years'])} سال</span>
              </div>
              <div class="qt-kpi-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));margin-top:4px">
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">نرخ برد فصلی (Win Rate)</div>
                  <div class="{wr_cls} xb num" style="font-size:15px;margin-top:2px">{fmt_dec(seas['win_rate_pct'], 1)}٪ ({to_fa(seas['wins'])}/{to_fa(seas['n_years'])})</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">بازه اطمینان ۹۵٪ ویلسون</div>
                  <div class="b num" style="font-size:13px;margin-top:3px">[{fmt_dec(seas['wilson_lo_pct'], 1)}٪ , {fmt_dec(seas['wilson_hi_pct'], 1)}٪]</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">میانه بازده ۲ هفته بعد</div>
                  <div class="{med_cls} xb num" style="font-size:14px;margin-top:2px">{fmt_pct(seas['median_ret'], 2)}</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">انحراف معیار تاریخی (σ)</div>
                  <div class="b num" style="font-size:14px;margin-top:2px">{fmt_dec(seas['std_ret'], 2)}٪</div>
                </div>
              </div>
            </div>
            """
        )
        st.plotly_chart(chart_seasonality_15y(res), use_container_width=True, config={"displayModeBar": False})


def render_audit_tab(master_data: Dict, evals: Dict[str, Dict]) -> None:
    """تب اختصاصی شفافیت و ممیزی آماری (Live Walk-Forward Audit)."""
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
            f'<td><span class="qt-rel-wrap">'
            f'<span class="qt-rel-dot {rel_info["dot_cls"]}"></span>'
            f'<span class="xb num" style="color:{rel_info["color"]}">{bs:.4f}</span>'
            f'</span></td>'
            f'<td style="color:{rel_info["color"]};font-size:11px;font-weight:700">{rel_info["label"]}</td>'
            f'<td class="{bss_cls} b num">{bss:+.2f}%</td>'
            f'<td class="num">{mdl["log_loss"]:.4f}</td>'
            f'<td class="num">{mdl["hit_rate"]*100:.1f}%</td>'
            f'<td class="num">{mdl["base_rate"]*100:.1f}%</td>'
            f'<td class="num">{to_fa(mdl["n_audit"])} دوره</td>'
            f'<td class="num">{to_fa(r["n_trading_days"])} روز</td>'
            f'<td class="mut" style="font-size:11px">{master_data["sources"].get(m, "—")}</td>'
            f"</tr>"
        )

    render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>ممیزی زنده Walk-Forward مدل نهایی (Expanding-Window · گام غیرهم‌پوشان ۱۰ روزه)</span>
            <span class="mut" style="font-size:11px">مرز تصادفی ۵۰/۵۰: Brier = 0.2500</span>
          </div>
          <div style="overflow-x:auto">
            <table class="qt-table">
              <thead>
                <tr>
                  <th>فلز</th>
                  <th>WF Brier Score</th>
                  <th>گیت اعتبار</th>
                  <th>Brier Skill</th>
                  <th>Log-Loss</th>
                  <th>نرخ اصابت</th>
                  <th>نرخ پایه صعود</th>
                  <th>نمونه آزمون</th>
                  <th>روزهای واقعی</th>
                  <th>منبع داده</th>
                </tr>
              </thead>
              <tbody>{"".join(rows_html)}</tbody>
            </table>
          </div>
          <div class="mut" style="font-size:11px;margin-top:9px;line-height:1.75">
            <b>پروتکل ضد Data Leakage:</b>
            در هر گام ارزیابی <code>t</code>، استانداردسازی (<code>StandardScaler</code>) و آموزش رگرسیون لجستیک منظم‌شده L2 منحصراً روی نمونه‌هایی انجام می‌شود که برچسب ۱۰ روز بعدشان تا <code>t - {to_fa(HORIZON_DAYS)}</code> قطعی شده است؛ موتور فصلی صرفاً سال‌های پیش از <code>t</code> و موتور الگو صرفاً پنجره‌های تا <code>t - {to_fa(ANALOG_EMBARGO_DAYS)}</code> را می‌بیند. امتیاز Brier دقیقاً روی خروجی همین مدل نهایی گزارش شده است.
          </div>
        </div>
        """
    )

    audit_metal_label = st.radio(
        "انتخاب فلز برای جزئیات ممیزی آماری",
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

    # جدول ۲۰ پیش‌بینی خارج از نمونه اخیر
    audit_df: pd.DataFrame = mdl["audit_df"]
    if audit_df is not None and not audit_df.empty:
        with st.expander(f"📋 مشاهده ۲۰ دوره آخر پیش‌بینی خارج از نمونه (Walk-Forward) — {meta['short']}", expanded=False):
            recent = audit_df.tail(20).iloc[::-1].copy()
            dec = meta["dec"]
            disp = pd.DataFrame(
                {
                    "تاریخ جلالی": recent["jalali"],
                    "تاریخ میلادی": recent["date"].dt.strftime("%Y-%m-%d"),
                    "کلوز مبنا ($)": recent["close"].map(lambda v: f"${v:,.{dec}f}"),
                    "احتمال مدل (صعود)": recent["p_pred"].map(lambda v: f"{v*100:.1f}%"),
                    "بازده واقعی ۱۰ روزه": recent["fwd_ret_pct"].map(lambda v: f"{v:+.2f}%"),
                    "نتیجه": recent["hit"].map(lambda h: "✅ اصابت" if h == 1 else "❌ خطا"),
                    "خطای Brier": recent["brier_i"].map(lambda v: f"{v:.4f}"),
                }
            )
            st.dataframe(disp, use_container_width=True, hide_index=True)


# ==============================================================================
# 5. نقطه ورود اصلی اپلیکیشن
# ==============================================================================
def main() -> None:
    with st.spinner("دریافت داده‌های واقعی OHLCV (۲۰۰۶ تا امروز)، شاخص دلار و FRED TIPS 10Y..."):
        master_data = load_master_dataset()

    if all(master_data["ohlcv"][m].empty for m in ("xau", "xag", "cu")):
        st.error("اتصال به منابع داده جهانی (Yahoo Finance و Stooq) برقرار نشد. لطفاً دکمه بروزرسانی را بزنید.")
        return

    quotes = fetch_live_quotes(master_data)

    # مرحله ۱ کش: کلید فقط از آخرین تاریخ کندل روزانه و تعداد ردیف‌ها (مستقل از نوسان قیمت لحظه‌ای)
    daily_cache_key = build_daily_cache_key(master_data)
    with st.spinner("آموزش Expanding-Window Walk-Forward مدل لجستیک L2 (کش‌شده روزانه)..."):
        cores = run_daily_core_bundle(daily_cache_key, master_data)

    # مرحله ۲ آنی: الصاق قیمت لحظه‌ای و محاسبه مخروط دم ضخیم بدون آموزش مجدد مدل
    evals = {
        m: attach_live_quote_projection(cores[m], master_data, quotes)
        for m in ("xau", "xag", "cu")
    }

    render_header_and_macro(master_data, quotes, evals)

    tab_main, tab_audit, tab_iran = st.tabs(
        [
            "📊 ترمینال تحلیل و پیش‌بینی ۲ هفته‌ای",
            "🔬 شفافیت و ممیزی آماری (Live Walk-Forward Audit)",
            "🇮🇷 بازار ایران، حباب و فیلتر هزینه مبادله",
        ]
    )

    with tab_main:
        choice = st.radio(
            "انتخاب فلز برای تحلیل عمیق",
            options=["طلا (GC=F)", "نقره (SI=F)", "مس (HG=F)"],
            horizontal=True,
            key="main_metal_radio",
            label_visibility="collapsed",
        )
        m_map = {"طلا (GC=F)": "xau", "نقره (SI=F)": "xag", "مس (HG=F)": "cu"}
        render_metal_terminal_tab(evals[m_map[choice]])

    with tab_audit:
        render_audit_tab(master_data, evals)

    with tab_iran:
        render_iran_market_tab(master_data, quotes, evals)


if __name__ == "__main__":
    main()
