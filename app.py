# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v10.0 — Dual-Mode Executive & Decision Engine Edition
"""
app.py
MetalsPro Quant v10.0 — سامانه دوحالته (ساده / تخصصی) تحلیل، تصمیم‌یار ۴-گیت و پیش‌بینی ۲ هفته‌ای (۱۰ روز معاملاتی)
فلزات جهانی: طلا (GC=F)، نقره (SI=F) و مس (HG=F)
- نمای ساده (پیش‌فرض): تصمیم ۵ ثانیه‌ای با حکم ۴-گیت، نمودار مینیمال و ۳ عدد کلیدی بدون اصطلاحات سنگین
- نمای تخصصی (Quant Pro): مخروط دم ضخیم، ۴ دوره مشابه ۱۴۰۰+، فصلی ۱۵ ساله، جدول اندیکاتورها و گزارش کمی
- ممیزی Walk-Forward با بک‌تست اقتصادی و ژورنال زنده «چه گفتیم / چه شد»
"""

from __future__ import annotations

import inspect
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

import decision_engine as de
from charts import (
    chart_analog_overlay,
    chart_calibration_reliability,
    chart_feature_weights,
    chart_price_and_cone,
    chart_regime_confidence_bars,
    chart_seasonality_15y,
    chart_simple_price_bar,
    chart_time_machine_verification,
    chart_walk_forward_brier,
    chart_walk_forward_equity,
)
from data_pipeline import (
    LB_TO_MT,
    METALS_META,
    fetch_live_quotes,
    load_master_dataset,
)
from decision_engine import rank_today_opportunities
from jalali_utils import date_to_jalali_str, fmt_dec, fmt_pct, live_date_labels, to_fa
from market_extensions import render_iran_market_tab
from meta_supervisor import evaluate_meta_supervisor
from quant_engine import (
    HORIZON_DAYS,
    SEASONALITY_YEARS,
    attach_live_quote_projection,
    compute_daily_quant_core,
    simulate_historical_date_forecast,
)
from storage_journal import get_evaluated_journal, get_upcoming_macro_events, log_daily_forecast

MODE_SIMPLE = "⚡ نمای ساده (تصمیم سریع)"
MODE_PRO = "🔬 نمای تخصصی (Quant Pro)"
METAL_KEYS: Tuple[str, str, str] = ("xau", "xag", "cu")
METAL_SHORT_TITLES: Dict[str, str] = {"xau": "اونس طلا", "xag": "اونس نقره", "cu": "مس جهانی"}
METAL_IRAN_DEFAULT_TOOLS: Dict[str, Dict[str, str]] = {
    "xau": {
        "entry": "صندوق‌های طلای بورسی کم‌کارمزد (عیار، طلا، کهربا)",
        "wait": "صندوق درآمد ثابت تا شکست مقاومت یا اصلاح به حمایت",
        "risky": "حفظ نقدینگی / پرهیز از ورود کوتاه‌مدت در سکه و طلای آب‌شده",
    },
    "xag": {
        "entry": "گواهی سپرده شمش نقره بورس کالا (کارمزد پایین‌تر از فیزیکی)",
        "wait": "صبر برای تایید روند و تثبیت حباب نقره داخلی",
        "risky": "پرهیز از خرید شمش فیزیکی نقره (اسپرد بالا در افق ۲ هفته‌ای)",
    },
    "cu": {
        "entry": "سهام و صندوق‌های کالایی مس‌محور بورس تهران (نظیر فملی)",
        "wait": "صبر برای هم‌جهت شدن روند مس جهانی و دلار توافقی",
        "risky": "کاهش ریسک و پرهیز از خرید اهرمی در گروه فلزات اساسی",
    },
}

# تقویم پشتیبان رویدادهای مهم اقتصاد کلان آمریکا (در صورت عدم ارائه مستقیم از decision_engine)
_FALLBACK_FOMC_DATES: List[str] = [
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-16",
    "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08",
]
_FALLBACK_CPI_DATES: List[str] = [
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
    "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
    "2025-09-11", "2025-10-15", "2025-11-13", "2025-12-10",
    "2026-01-13", "2026-02-11", "2026-03-11", "2026-04-10",
    "2026-05-12", "2026-06-10", "2026-07-14", "2026-08-12",
    "2026-09-11", "2026-10-14", "2026-11-12", "2026-12-10",
    "2027-01-13", "2027-02-10", "2027-03-10", "2027-04-13",
    "2027-05-12", "2027-06-10", "2027-07-14", "2027-08-11",
    "2027-09-14", "2027-10-13", "2027-11-10", "2027-12-10",
]


def render_html(html: str) -> None:
    """خطی کردن امن HTML با حفظ فاصله میان واژگان برای جلوگیری از چسبیدن کلمات در CommonMark."""
    compact = " ".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


# ==============================================================================
# 1. تنظیمات صفحه و طراحی مینیمال سازمانی (Obsidian Executive Theme · RTL)
# ==============================================================================
st.set_page_config(
    page_title="MetalsPro v11 | سامانه هوشمند تصمیم‌یار و ناظر ارشد فلزات",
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
  --bd-strong: rgba(148, 163, 184, 0.24);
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
  max-width: 1140px !important;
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
  background: linear-gradient(180deg, rgba(15, 24, 41, 0.94), rgba(11, 18, 32, 0.97));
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

/* Mode Toggle Label Bar */
.ex-mode-hint {
  font-size: 11.5px;
  color: var(--mut);
  margin: 0 2px 6px 2px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px;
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
  margin-bottom: 12px;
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

/* Best Opportunity Banner (v10) */
.ex-opp-banner {
  background: linear-gradient(135deg, rgba(15, 24, 41, 0.96), rgba(8, 14, 26, 0.98));
  border: 1px solid var(--bd-strong);
  border-right: 4px solid var(--accent);
  border-radius: 14px;
  padding: 13px 16px;
  margin-bottom: 10px;
}

.ex-opp-green { border-right-color: #10b981; background: linear-gradient(135deg, rgba(16, 185, 129, 0.08), rgba(11, 18, 32, 0.97)); }
.ex-opp-yellow { border-right-color: #f59e0b; background: linear-gradient(135deg, rgba(245, 158, 11, 0.08), rgba(11, 18, 32, 0.97)); }
.ex-opp-red { border-right-color: #ef4444; background: linear-gradient(135deg, rgba(239, 68, 68, 0.08), rgba(11, 18, 32, 0.97)); }

.ex-verdict-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 800;
  white-space: nowrap;
}
.ex-verdict-green { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
.ex-verdict-yellow { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45); }
.ex-verdict-red { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.45); }

.ex-rank-strip {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--bd-soft);
}

.ex-rank-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: var(--sub);
  border: 1px solid var(--bd);
  border-radius: 9px;
  padding: 4px 10px;
  font-size: 11px;
  color: var(--txt-2);
}

/* 14-Day Macro Calendar Warning Strip (v10) */
.ex-cal-alert {
  background: linear-gradient(90deg, rgba(245, 158, 11, 0.11), rgba(239, 68, 68, 0.06));
  border: 1px solid rgba(245, 158, 11, 0.36);
  border-right: 4px solid #f59e0b;
  border-radius: 13px;
  padding: 10px 15px;
  margin-bottom: 12px;
}

.ex-cal-chips {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 7px;
}

.ex-cal-chip {
  background: rgba(5, 9, 17, 0.72);
  border: 1px solid rgba(245, 158, 11, 0.32);
  border-radius: 8px;
  padding: 4px 10px;
  font-size: 11.2px;
  color: #fde68a;
  font-weight: 600;
}

/* Simple Mode 4-Gate Decision Card (v10) */
.ex-simple-hero {
  background: linear-gradient(155deg, rgba(15, 24, 41, 0.96), rgba(9, 14, 26, 0.99));
  border: 1px solid var(--bd-strong);
  border-radius: 16px;
  padding: 18px 20px;
  margin-bottom: 12px;
}

.ex-simple-oneliner {
  font-size: 13.5px;
  line-height: 1.85;
  color: #e2e8f0;
  margin-top: 10px;
  padding: 10px 13px;
  background: rgba(5, 9, 17, 0.55);
  border: 1px solid var(--bd);
  border-radius: 11px;
}

.ex-gates-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 9px;
  margin-top: 12px;
}
@media (max-width: 780px) {
  .ex-gates-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.ex-gate-card {
  background: rgba(5, 9, 17, 0.65);
  border: 1px solid var(--bd);
  border-radius: 11px;
  padding: 10px 12px;
}
.ex-gate-pass { border-color: rgba(16, 185, 129, 0.35); background: rgba(16, 185, 129, 0.05); }
.ex-gate-fail { border-color: rgba(239, 68, 68, 0.32); background: rgba(239, 68, 68, 0.05); }

.ex-iran-tool-box {
  margin-top: 12px;
  padding: 10px 14px;
  border-radius: 11px;
  background: rgba(56, 189, 248, 0.07);
  border: 1px solid rgba(56, 189, 248, 0.28);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

/* Simple Mode 3 Key Numbers Box (v10) */
.ex-key3-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 10px 0 14px 0;
}
@media (max-width: 720px) {
  .ex-key3-grid { grid-template-columns: 1fr; }
}

.ex-key3-card {
  background: var(--surface);
  border: 1px solid var(--bd-strong);
  border-radius: 13px;
  padding: 13px 15px;
  text-align: center;
}
.ex-key3-card-warn {
  border-color: rgba(239, 68, 68, 0.42);
  background: rgba(239, 68, 68, 0.06);
}

/* Hero Executive Decision Card (Pro Mode) */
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

/* 3-Line Takeaway */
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

/* Tables (Shared with market_extensions.py & Audit / Journal Tab) */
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

.ex-j-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  white-space: nowrap;
}
.ex-j-win { background: rgba(16, 185, 129, 0.14); color: #34d399; }
.ex-j-loss { background: rgba(239, 68, 68, 0.14); color: #f87171; }
.ex-j-pending { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; }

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
# 2. کش دو مرحله‌ای بهینه (۱۲ ساعته برای هسته روزانه + ریفرش مستقل قیمت لحظه‌ای)
# ==============================================================================
@st.cache_data(ttl=43200, show_spinner=False)
def run_daily_core_bundle(daily_cache_key: str, _master_data: Dict) -> Dict[str, Dict]:
    """آموزش یک‌باره هسته کمی روزانه با کش ۱۲ ساعته (43200 ثانیه) و کلید روزانه مستقل از نرخ لحظه‌ای."""
    _ = daily_cache_key
    return {m: compute_daily_quant_core(m, _master_data) for m in METAL_KEYS}


def build_daily_cache_key(master_data: Dict) -> str:
    """ساخت کلید کش روزانه منحصراً بر پایه آخرین تاریخ کندل روزانه و تعداد ردیف‌های هر فلز."""
    parts: List[str] = []
    for m in METAL_KEYS:
        df_m = master_data["ohlcv"][m]
        if df_m is not None and not df_m.empty:
            last_dt = str(df_m.index[-1].date())
            n_rows = len(df_m)
        else:
            last_dt = "none"
            n_rows = 0
        parts.append(f"{m}:{last_dt}:{n_rows}")
    return "|".join(parts)


def clear_live_quotes_only() -> None:
    """پاک‌سازی صرفاً کش قیمت لحظه‌ای بدون دست‌زدن به کش ۲۰ ساله داده‌ها و آموزش مدل بقیه کاربران."""
    fetch_live_quotes.clear()


def clear_full_model_caches() -> None:
    """بازآموزش کامل مدل (فقط در نمای تخصصی): پاک‌سازی کش دیتاست، هسته روزانه و نرخ لحظه‌ای."""
    for fn in (load_master_dataset, run_daily_core_bundle, fetch_live_quotes):
        clear_fn = getattr(fn, "clear", None)
        if callable(clear_fn):
            clear_fn()
    st.session_state.pop("_journal_logged_key", None)


# ==============================================================================
# 3. لایه ترجمه انسانی، آداپتور موتور تصمیم‌یار، تقویم کلان و ژورنال زنده
# ==============================================================================
def _tehran_now() -> datetime:
    return datetime.now(timezone(timedelta(hours=3, minutes=30)))


def _tehran_iso_date() -> str:
    return _tehran_now().strftime("%Y-%m-%d")


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _invoke_with_matching_args(
    fn: Callable, positional_fallback: Tuple[Any, ...], named_pool: Dict[str, Any]
) -> Any:
    """فراخوانی ایمن توابع کمکی بر اساس امضای واقعی آن‌ها برای سازگاری کامل میان ماژول‌ها."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*positional_fallback)

    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)

    bound_kwargs: Dict[str, Any] = {}
    positional_only_args: List[Any] = []
    missing_required = False

    for idx, p in enumerate(params):
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if p.kind == inspect.Parameter.POSITIONAL_ONLY:
            if p.name in named_pool:
                positional_only_args.append(named_pool[p.name])
            elif idx < len(positional_fallback):
                positional_only_args.append(positional_fallback[idx])
            elif p.default is inspect.Parameter.empty:
                missing_required = True
        else:
            if p.name in named_pool:
                bound_kwargs[p.name] = named_pool[p.name]
            elif idx < len(positional_fallback) and p.default is inspect.Parameter.empty:
                bound_kwargs[p.name] = positional_fallback[idx]
            elif p.default is inspect.Parameter.empty:
                missing_required = True

    if not positional_only_args and not bound_kwargs and (has_var_pos or has_var_kw):
        return fn(*positional_fallback)
    if missing_required and not has_var_pos and not has_var_kw:
        return fn(*positional_fallback)
    return fn(*positional_only_args, **bound_kwargs)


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
    """برگردان کوتاه و ملموس وضعیت اقتصاد کلان."""
    table = {
        "tightening": ("فشار دلار و بهره بالا", "#f87171"),
        "reflation": ("حمایتی برای فلزات", "#34d399"),
        "industrial_expansion": ("رونق تقاضای صنعتی", "#38bdf8"),
        "risk_off": ("تقاضای پناهگاه امن", "#fbbf24"),
        "neutral": ("متعادل و انتقالی", "#cbd5e1"),
    }
    return table.get(code, ("متعادل", "#cbd5e1"))


def _verdict_style_from_tier(tier_raw: Any) -> Dict[str, str]:
    """تبدیل وضعیت تصمیم به برچسب استاندارد رنگی 🟢 ورود پله‌ای / 🟡 صبر / 🔴 پرریسک."""
    txt = str(tier_raw or "").strip().lower()
    if any(k in txt for k in ("green", "buy", "entry", "staged", "go", "ورود", "🟢")):
        return {
            "tier": "green",
            "badge": "🟢 ورود پله‌ای",
            "badge_cls": "ex-verdict-green",
            "banner_cls": "ex-opp-green",
            "color": "#34d399",
            "tool_key": "entry",
        }
    if any(k in txt for k in ("caution_bear", "bear", "red", "risk", "avoid", "danger", "sell", "stop", "پرریسک", "نزولی", "پرهیز", "🔴")):
        return {
            "tier": "red",
            "badge": "🔴 پرریسک",
            "badge_cls": "ex-verdict-red",
            "banner_cls": "ex-opp-red",
            "color": "#f87171",
            "tool_key": "risky",
        }
    return {
        "tier": "yellow",
        "badge": "🟡 صبر",
        "badge_cls": "ex-verdict-yellow",
        "banner_cls": "ex-opp-yellow",
        "color": "#fbbf24",
        "tool_key": "wait",
    }


def _extract_q10_q90_and_rr(res: Dict, raw_dec: Optional[Dict] = None) -> Tuple[float, float, float, float]:
    """استخراج محدوده احتمالی q10..q90، نسبت سود به ریسک و مرز ابطال برای نمای ساده."""
    raw_dec = raw_dec or {}
    proj = res.get("projection", {})
    cone = proj.get("cone", {})
    lvls = proj.get("levels", {})
    sc = proj.get("scenarios", {})
    px = float(res.get("quote", {}).get("price", 0.0))

    invalidation = _safe_float(raw_dec.get("invalidation"), None)
    if invalidation is None:
        invalidation = float(lvls.get("invalidation", px))

    eval_sub = raw_dec.get("evaluation") if isinstance(raw_dec.get("evaluation"), dict) else {}
    q_dict = proj.get("quantiles") if isinstance(proj.get("quantiles"), dict) else {}
    px = float(res.get("ref_price") or px)

    q10 = _safe_float(raw_dec.get("q10") or eval_sub.get("q10") or proj.get("q10_price") or q_dict.get("q10_price"), None)
    q90 = _safe_float(raw_dec.get("q90") or eval_sub.get("q90") or proj.get("q90_price") or q_dict.get("q90_price"), None)

    if (q10 is None or q10 <= 0) and q_dict.get("q10_ret_pct") is not None and px > 0:
        q10 = px * max(0.20, 1.0 + float(q_dict["q10_ret_pct"]) / 100.0)
    if (q90 is None or q90 <= 0) and q_dict.get("q90_ret_pct") is not None and px > 0:
        q90 = px * max(0.20, 1.0 + float(q_dict["q90_ret_pct"]) / 100.0)

    if q10 is None or q90 is None:
        end_80 = cone.get("end_80") or cone.get("q10_q90")
        if isinstance(end_80, (list, tuple)) and len(end_80) == 2:
            q10, q90 = float(end_80[0]), float(end_80[1])
        else:
            q10_arr = cone.get("q10")
            q90_arr = cone.get("q90")
            if isinstance(q10_arr, (list, tuple, np.ndarray)) and len(q10_arr) > 0:
                q10 = float(q10_arr[-1])
            if isinstance(q90_arr, (list, tuple, np.ndarray)) and len(q90_arr) > 0:
                q90 = float(q90_arr[-1])

    if q10 is None or q90 is None:
        end_68 = cone.get("end_68", (px * 0.97, px * 1.03))
        end_95 = cone.get("end_95", (px * 0.94, px * 1.06))
        q10 = float(end_68[0]) - 0.30 * (float(end_68[0]) - float(end_95[0]))
        q90 = float(end_68[1]) + 0.30 * (float(end_95[1]) - float(end_68[1]))

    rr = _safe_float(
        raw_dec.get("reward_risk_ratio")
        if raw_dec.get("reward_risk_ratio") is not None
        else (
            eval_sub.get("reward_risk_ratio")
            if eval_sub.get("reward_risk_ratio") is not None
            else (
                proj.get("reward_risk_ratio")
                if proj.get("reward_risk_ratio") is not None
                else (
                    raw_dec.get("rr_ratio")
                    or raw_dec.get("risk_reward")
                    or raw_dec.get("reward_risk")
                    or raw_dec.get("reward_to_risk")
                )
            )
        ),
        None,
    )
    if rr is None:
        bias_code = proj.get("bias_code", "neutral")
        if bias_code == "bear":
            target_px = float(sc.get("bear", {}).get("target", q10))
            reward = max(px - target_px, 0.0)
            risk = max(invalidation - px, 1e-9)
        else:
            target_px = float(sc.get("bull", {}).get("target", q90))
            reward = max(target_px - px, 0.0)
            risk = max(px - invalidation, 1e-9)
        rr = round(reward / risk, 2) if risk > 1e-9 else 0.0

    return float(q10), float(q90), float(rr), float(invalidation)


def _normalize_gates(raw_gates: Any, res: Dict, rr_ratio: float) -> List[Dict[str, Any]]:
    """استانداردسازی ۴ گیت تصمیم‌یار به زبان کاملاً ساده و غیرتخصصی."""
    normalized: List[Dict[str, Any]] = []

    if isinstance(raw_gates, list) and raw_gates:
        for idx, g in enumerate(raw_gates[:4], start=1):
            if isinstance(g, dict):
                passed = bool(g.get("passed", g.get("ok", g.get("status", False))))
                title = str(g.get("title") or g.get("label") or g.get("name") or f"گیت {to_fa(idx)}")
                desc = str(g.get("detail_fa") or g.get("simple_text") or g.get("detail") or g.get("reason") or g.get("note") or "")
                normalized.append({"title": title, "passed": passed, "detail": desc})
        if normalized:
            return normalized

    if isinstance(raw_gates, dict) and raw_gates:
        for k, v in list(raw_gates.items())[:4]:
            if isinstance(v, dict):
                normalized.append(
                    {
                        "title": str(v.get("title") or v.get("label") or k),
                        "passed": bool(v.get("passed", v.get("ok", False))),
                        "detail": str(v.get("simple_text") or v.get("detail") or v.get("reason") or ""),
                    }
                )
            else:
                normalized.append({"title": str(k), "passed": bool(v), "detail": ""})
        if normalized:
            return normalized

    mdl = res.get("model", {})
    proj = res.get("projection", {})
    sc = proj.get("scenarios", {})
    seas = res.get("seasonality", {})
    rel_info = get_reliability_meta(mdl)
    reg_code = res.get("macro_regime", {}).get("code", "neutral")

    g1_pass = bool(rel_info["is_reliable"])
    g2_pass = proj.get("bias_code") == "bull" and int(sc.get("bull", {}).get("prob", 0)) >= 50
    g3_pass = float(seas.get("win_rate", 0.5)) >= 0.50 and reg_code not in ("tightening",)
    g4_pass = rr_ratio >= 1.5

    return [
        {
            "title": "سابقه دقت پیش‌بینی",
            "passed": g1_pass,
            "detail": "عملکرد گذشته قابل اتکا است" if g1_pass else "نیاز به احتیاط بیشتر در این فلز",
        },
        {
            "title": "جهت غالب ۲ هفته",
            "passed": g2_pass,
            "detail": "برتری روشن احتمال رشد" if g2_pass else "روند صعودی قطعی شکل نگرفته",
        },
        {
            "title": "حمایت فصلی و کلان",
            "passed": g3_pass,
            "detail": "سابقه تقویمی و فضای جهانی هم‌سو است" if g3_pass else "فشار کلان یا سابقه فصلی ضعیف",
        },
        {
            "title": "ارزش سود به ریسک",
            "passed": g4_pass,
            "detail": f"نسبت مناسب ({fmt_dec(rr_ratio, 1)} برابر ریسک)" if g4_pass else "سود مورد انتظار نسبت به ریسک کافی نیست",
        },
    ]


def _normalize_single_decision(metal_key: str, raw_item: Optional[Dict], res: Dict) -> Dict[str, Any]:
    """یکپارچه‌سازی دقیق خروجی decision_engine.py برای یک فلز جهت استفاده در بنر فرصت و نمای ساده."""
    raw = raw_item if isinstance(raw_item, dict) else {}
    eval_sub = raw.get("evaluation") if isinstance(raw.get("evaluation"), dict) else {}
    meta = METALS_META[metal_key]
    q10, q90, rr_ratio, invalidation = _extract_q10_q90_and_rr(res, raw)

    raw_gates = raw.get("gates") or eval_sub.get("gates") or raw.get("gate_results")
    gates = _normalize_gates(raw_gates, res, rr_ratio)
    gates_passed = sum(1 for g in gates if g["passed"])

    action_code = str(
        raw.get("action_code")
        or eval_sub.get("action_code")
        or raw.get("verdict_code")
        or raw.get("tier")
        or raw.get("action")
        or ""
    ).strip().lower()

    if not action_code:
        rel_ok = get_reliability_meta(res.get("model", {}))["is_reliable"]
        if gates_passed >= 4 and rel_ok:
            action_code = "buy"
        elif gates_passed <= 1 or not rel_ok:
            action_code = "caution_bear"
        else:
            action_code = "wait"

    v_style = _verdict_style_from_tier(action_code)
    badge_text = str(raw.get("action_label_fa") or eval_sub.get("action_label_fa") or v_style["badge"])

    one_liner = str(
        raw.get("one_line_reason_fa")
        or eval_sub.get("one_line_reason_fa")
        or raw.get("one_liner")
        or raw.get("human_summary")
        or raw.get("summary")
        or raw.get("reason")
        or raw.get("headline")
        or ""
    ).strip()
    if not one_liner:
        if v_style["tier"] == "green":
            one_liner = (
                f"شرایط {meta['short']} برای ورود پله‌ای در افق ۲ هفته‌ای متعادل و هم‌سو است؛ "
                f"رعایت مرز خروج ${fmt_dec(invalidation, meta['dec'])} الزامی است."
            )
        elif v_style["tier"] == "yellow":
            one_liner = (
                f"تصویر ۲ هفته‌ای {meta['short']} هنوز قطعی نیست؛ "
                f"بهتر است تا تثبیت جهت بازار صبر کنید و عجله نداشته باشید."
            )
        else:
            one_liner = (
                f"ریسک معامله کوتاه‌مدت روی {meta['short']} در حال حاضر بالا است؛ "
                f"حفظ سرمایه در اولویت قرار دارد."
            )

    best_iran_tool = str(
        raw.get("recommended_instrument_fa")
        or eval_sub.get("recommended_instrument_fa")
        or raw.get("best_iran_instrument")
        or raw.get("best_iran_tool")
        or raw.get("iran_instrument")
        or raw.get("iran_tool")
        or raw.get("recommended_tool")
        or METAL_IRAN_DEFAULT_TOOLS[metal_key][v_style["tool_key"]]
    )

    score = _safe_float(
        raw.get("score_0_100")
        if raw.get("score_0_100") is not None
        else (
            eval_sub.get("score_0_100")
            if eval_sub.get("score_0_100") is not None
            else (raw.get("score") or raw.get("opportunity_score"))
        ),
        None,
    )
    if score is None:
        score = float(gates_passed * 25.0 + min(rr_ratio, 3.0) * 5.0)

    return {
        "metal": metal_key,
        "short": meta["short"],
        "color": meta["color"],
        "action_code": action_code,
        "tier": v_style["tier"],
        "badge": badge_text,
        "badge_cls": v_style["badge_cls"],
        "banner_cls": v_style["banner_cls"],
        "verdict_color": v_style["color"],
        "one_liner": one_liner,
        "gates": gates,
        "gates_passed": gates_passed,
        "gates_total": len(gates),
        "best_iran_tool": best_iran_tool,
        "q10": q10,
        "q90": q90,
        "rr_ratio": rr_ratio,
        "invalidation": invalidation,
        "score": score,
        "raw": raw,
    }


def evaluate_today_decisions(
    evals: Dict[str, Dict], master_data: Dict, quotes: Dict
) -> Dict[str, Any]:
    """اجرای rank_today_opportunities از decision_engine.py و استانداردسازی خروجی برای کل برنامه."""
    raw_output: Any = None
    try:
        raw_output = _invoke_with_matching_args(
            rank_today_opportunities,
            (evals,),
            {"evals": evals, "quotes": quotes, "master_data": master_data},
        )
    except Exception:
        raw_output = None

    raw_by_metal: Dict[str, Dict] = {}
    ranked_order: List[str] = []
    extracted_events: List[Dict[str, Any]] = []

    if isinstance(raw_output, dict):
        for ev_key in ("upcoming_events", "macro_events", "calendar_warnings", "events"):
            if isinstance(raw_output.get(ev_key), list):
                extracted_events = raw_output[ev_key]
                break

        candidates = (
            raw_output.get("ranked")
            or raw_output.get("opportunities")
            or raw_output.get("items")
            or raw_output.get("ranking")
            or []
        )
        if isinstance(candidates, list):
            for item in candidates:
                if isinstance(item, dict):
                    mk = str(
                        item.get("metal") or item.get("metal_key") or item.get("key") or item.get("code") or ""
                    ).lower()
                    if mk in METAL_KEYS:
                        raw_by_metal[mk] = item
                        if mk not in ranked_order:
                            ranked_order.append(mk)

        by_m = raw_output.get("by_metal") or raw_output.get("decisions")
        if isinstance(by_m, dict):
            for mk, item in by_m.items():
                mk_l = str(mk).lower()
                if mk_l in METAL_KEYS and isinstance(item, dict):
                    raw_by_metal[mk_l] = item

        best_item = raw_output.get("best") or raw_output.get("top")
        if isinstance(best_item, dict):
            mk = str(
                best_item.get("metal") or best_item.get("metal_key") or best_item.get("key") or best_item.get("code") or ""
            ).lower()
            if mk in METAL_KEYS:
                raw_by_metal.setdefault(mk, best_item)
                if mk not in ranked_order:
                    ranked_order.insert(0, mk)

    elif isinstance(raw_output, list):
        for item in raw_output:
            if isinstance(item, dict):
                mk = str(
                    item.get("metal") or item.get("metal_key") or item.get("key") or item.get("code") or ""
                ).lower()
                if mk in METAL_KEYS:
                    raw_by_metal[mk] = item
                    if mk not in ranked_order:
                        ranked_order.append(mk)

    per_metal_fn = None
    for fn_name in (
        "evaluate_metal_decision",
        "evaluate_4_gates",
        "evaluate_decision",
        "build_metal_decision",
        "compute_decision",
    ):
        cand = getattr(de, fn_name, None)
        if callable(cand):
            per_metal_fn = cand
            break

    by_metal_norm: Dict[str, Dict[str, Any]] = {}
    for mk in METAL_KEYS:
        res = evals.get(mk, {})
        if "error" in res or "projection" not in res:
            continue
        raw_m = raw_by_metal.get(mk)
        if raw_m is None and per_metal_fn is not None:
            try:
                raw_m = _invoke_with_matching_args(
                    per_metal_fn,
                    (res,),
                    {"res": res, "metal": mk, "metal_key": mk, "eval_res": res, "quote": quotes.get(mk)},
                )
            except Exception:
                raw_m = None
        by_metal_norm[mk] = _normalize_single_decision(mk, raw_m, res)

    if not ranked_order:
        tier_priority = {"green": 3, "yellow": 2, "red": 1}
        ranked_order = sorted(
            list(by_metal_norm.keys()),
            key=lambda k: (tier_priority.get(by_metal_norm[k]["tier"], 0), by_metal_norm[k]["score"]),
            reverse=True,
        )
    else:
        for mk in by_metal_norm:
            if mk not in ranked_order:
                ranked_order.append(mk)

    if isinstance(raw_output, dict) and isinstance(raw_output.get("evaluations"), dict):
        for mk, ev_item in raw_output["evaluations"].items():
            mk_l = str(mk).lower()
            if mk_l in METAL_KEYS and mk_l in evals and "projection" in evals[mk_l]:
                merged = dict(raw_by_metal.get(mk_l, {}))
                merged.setdefault("evaluation", ev_item)
                by_metal_norm[mk_l] = _normalize_single_decision(mk_l, merged, evals[mk_l])

    ranked_list = [by_metal_norm[mk] for mk in ranked_order if mk in by_metal_norm]
    has_clear_opp = bool(raw_output.get("has_clear_opportunity")) if isinstance(raw_output, dict) else any(
        it["action_code"] == "buy" for it in ranked_list
    )
    headline_fa = (
        str(raw_output.get("headline_fa"))
        if isinstance(raw_output, dict) and raw_output.get("headline_fa")
        else (
            "امروز هیچ فلزی شرایط ورود کم‌ریسک ندارد — صبر و حفظ نقدینگی بهترین تصمیم است"
            if not has_clear_opp
            else ""
        )
    )
    best_mk = str(raw_output.get("best_metal") or "").lower() if isinstance(raw_output, dict) else ""
    best = by_metal_norm.get(best_mk) if (has_clear_opp and best_mk in by_metal_norm) else (
        ranked_list[0] if (has_clear_opp and ranked_list) else None
    )

    return {
        "has_clear_opportunity": has_clear_opp,
        "headline_fa": headline_fa,
        "best": best,
        "ranked": ranked_list,
        "by_metal": by_metal_norm,
        "extracted_events": extracted_events,
    }


def _first_friday_of_month(year: int, month: int) -> date:
    d = date(year, month, 1)
    offset = (4 - d.weekday()) % 7
    return d + timedelta(days=offset)


def get_upcoming_macro_events_14d(
    decisions_bundle: Dict[str, Any], evals: Dict[str, Dict], master_data: Dict
) -> List[Dict[str, Any]]:
    """دریافت رویدادهای کلان مهم (FOMC/CPI/NFP) طی ۱۴ روز آینده از storage_journal (منبع واحد با مخروط نمودار)."""
    today_dt = _tehran_now().date()
    horizon_end = today_dt + timedelta(days=14)
    raw_events: List[Any] = []

    # اولویت ۱: منبع رسمی واحد در storage_journal.py
    try:
        ev_pack = get_upcoming_macro_events(today_dt, window_days=14)
        if isinstance(ev_pack, dict) and isinstance(ev_pack.get("events"), list):
            raw_events = ev_pack["events"]
    except Exception:
        pass

    # اولویت ۲: خواندن از projection["macro_events"] در evals
    if not raw_events:
        for r in evals.values():
            proj_ev = r.get("projection", {}).get("macro_events", {})
            if isinstance(proj_ev, dict) and isinstance(proj_ev.get("events"), list) and proj_ev["events"]:
                raw_events = proj_ev["events"]
                break

    if not raw_events and decisions_bundle.get("extracted_events"):
        raw_events = decisions_bundle["extracted_events"]

    if not raw_events and isinstance(master_data.get("macro_events"), list):
        raw_events = master_data["macro_events"]

    parsed: List[Dict[str, Any]] = []
    if raw_events:
        for item in raw_events:
            if not isinstance(item, dict):
                continue
            raw_d = item.get("date") or item.get("event_date") or item.get("dt")
            ev_date: Optional[date] = None
            if isinstance(raw_d, datetime):
                ev_date = raw_d.date()
            elif isinstance(raw_d, date):
                ev_date = raw_d
            elif isinstance(raw_d, str):
                try:
                    ev_date = datetime.fromisoformat(raw_d[:10]).date()
                except ValueError:
                    ev_date = None
            if ev_date is not None and not (today_dt <= ev_date <= horizon_end):
                continue
            days_left = (
                (ev_date - today_dt).days
                if ev_date is not None
                else int(item.get("days_ahead", item.get("days_left", 0)))
            )
            if days_left < 0 or days_left > 14:
                continue
            code = str(item.get("code") or item.get("type") or item.get("event") or item.get("name") or "رویداد کلان")
            title_fa = str(item.get("name_fa") or item.get("title_fa") or item.get("label") or item.get("title") or code)
            jalali_str = str(item.get("jalali") or (date_to_jalali_str(ev_date) if ev_date else "—"))
            parsed.append(
                {
                    "code": code,
                    "title_fa": title_fa,
                    "date": ev_date,
                    "jalali": jalali_str,
                    "days_left": days_left,
                }
            )
    else:
        candidates: List[Tuple[str, str, date]] = []
        for s in _FALLBACK_FOMC_DATES:
            candidates.append(("FOMC", "نشست نرخ بهره فدرال رزرو (FOMC)", date.fromisoformat(s)))
        for s in _FALLBACK_CPI_DATES:
            candidates.append(("CPI", "گزارش تورم آمریکا (CPI)", date.fromisoformat(s)))

        cur_y, cur_m = today_dt.year, today_dt.month
        for delta_m in (0, 1):
            m_idx = cur_m + delta_m
            y_idx = cur_y + (m_idx - 1) // 12
            m_idx = ((m_idx - 1) % 12) + 1
            nfp_d = _first_friday_of_month(y_idx, m_idx)
            candidates.append(("NFP", "گزارش اشتغال آمریکا (NFP)", nfp_d))

        for code, title_fa, ev_d in candidates:
            if today_dt <= ev_d <= horizon_end:
                parsed.append(
                    {
                        "code": code,
                        "title_fa": title_fa,
                        "date": ev_d,
                        "jalali": date_to_jalali_str(ev_d),
                        "days_left": (ev_d - today_dt).days,
                    }
                )

    parsed.sort(key=lambda x: x["days_left"])
    return parsed


def auto_log_daily_journal(
    evals: Dict[str, Dict], decisions_bundle: Dict[str, Any], daily_cache_key: str
) -> None:
    """ثبت خودکار پیش‌بینی روزانه هر ۳ فلز در storage_journal.forecasts با امضای دقیق (بدون تکرار)."""
    session_token = f"{_tehran_iso_date()}|{daily_cache_key}"
    if st.session_state.get("_journal_logged_key") == session_token:
        return

    by_metal = decisions_bundle.get("by_metal", {})
    for mk in METAL_KEYS:
        res = evals.get(mk)
        if not res or "error" in res or "projection" not in res or "model" not in res:
            continue
        dec_obj = by_metal.get(mk, {})
        mdl = res["model"]
        proj = res["projection"]
        q_dict = proj.get("quantiles") or mdl.get("quantiles") or {}
        ref_dt = res.get("ref_date")
        if isinstance(ref_dt, date):
            as_of_dt = ref_dt
        else:
            as_of_dt = _tehran_now().date()
        ref_px = float(res.get("ref_price") or res.get("quote", {}).get("price", 0.0))
        if ref_px <= 0:
            continue

        try:
            log_daily_forecast(
                metal=mk,
                as_of_date=as_of_dt,
                jalali_date=date_to_jalali_str(as_of_dt),
                ref_price=ref_px,
                p_up=float(mdl.get("p_up_live", 0.5)),
                q10_pct=float(q_dict.get("q10_ret_pct", mdl.get("q10_ret_pct", -3.0))),
                q50_pct=float(q_dict.get("q50_ret_pct", mdl.get("q50_ret_pct", 0.0))),
                q90_pct=float(q_dict.get("q90_ret_pct", mdl.get("q90_ret_pct", 3.0))),
                action_code=str(dec_obj.get("action_code", "wait")),
                invalidation_price=float(proj.get("levels", {}).get("invalidation", ref_px)),
            )
        except Exception:
            pass

    st.session_state["_journal_logged_key"] = session_token


def extract_economic_backtest(mdl: Dict) -> Dict[str, Optional[float]]:
    """استخراج یا محاسبه شاخص‌های بک‌تست اقتصادی (شارپ، افت سرمایه، Profit Factor و بازده خالص)."""
    bt = mdl.get("backtest") or mdl.get("economic_backtest") or mdl.get("econ_backtest") or {}
    if not isinstance(bt, dict):
        bt = {}

    def _pick(keys: Tuple[str, ...]) -> Optional[float]:
        for src in (bt, mdl):
            for k in keys:
                if k in src and src[k] is not None:
                    val = _safe_float(src[k], None)
                    if val is not None:
                        return val
        return None

    sharpe = _pick(("sharpe_ratio", "sharpe", "wf_sharpe"))
    mdd = _pick(("max_drawdown_pct", "mdd_pct", "max_drawdown", "mdd"))
    pf = _pick(("profit_factor", "pf"))
    net_ret = _pick(("net_cum_return_pct", "net_return_pct", "total_return_pct", "cum_return_pct", "net_return", "total_return"))

    if mdd is not None and ("max_drawdown_pct" not in bt and "max_drawdown_pct" not in mdl and "mdd_pct" not in bt):
        if -1.0 <= mdd <= 1.0 and mdd != 0.0:
            mdd *= 100.0
    if net_ret is not None and ("net_cum_return_pct" not in bt and "net_cum_return_pct" not in mdl and "net_return_pct" not in bt and "net_return_pct" not in mdl and "total_return_pct" not in bt):
        if -2.0 <= net_ret <= 2.0 and abs(net_ret) < 1.5:
            if "net_return" in bt or "total_return" in bt:
                net_ret *= 100.0

    if any(v is None for v in (sharpe, mdd, pf, net_ret)):
        audit_df = mdl.get("audit_df")
        if isinstance(audit_df, pd.DataFrame) and not audit_df.empty and {"p_pred", "fwd_ret_pct"}.issubset(audit_df.columns):
            df_bt = audit_df[["p_pred", "fwd_ret_pct"]].dropna().copy()
            if not df_bt.empty:
                sig = np.where(df_bt["p_pred"] >= 0.55, 1.0, np.where(df_bt["p_pred"] <= 0.45, -1.0, 0.0))
                if np.all(sig == 0):
                    sig = np.where(df_bt["p_pred"] >= 0.50, 1.0, -1.0)
                cost = np.where(sig != 0, 0.0015, 0.0)
                strat_r = sig * (df_bt["fwd_ret_pct"].to_numpy(dtype=float) / 100.0) - cost
                equity = np.cumprod(1.0 + strat_r)
                peaks = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
                dd = (equity / np.maximum(peaks, 1e-9) - 1.0) * 100.0

                if net_ret is None:
                    net_ret = float((equity[-1] - 1.0) * 100.0)
                if mdd is None:
                    mdd = float(np.min(dd))
                if sharpe is None:
                    std_r = float(np.std(strat_r, ddof=1)) if len(strat_r) > 1 else 0.0
                    sharpe = float((np.mean(strat_r) / std_r) * math.sqrt(252.0 / HORIZON_DAYS)) if std_r > 1e-9 else 0.0
                if pf is None:
                    gains = float(np.sum(strat_r[strat_r > 0]))
                    losses = float(abs(np.sum(strat_r[strat_r < 0])))
                    pf = float(gains / losses) if losses > 1e-9 else (9.99 if gains > 0 else 0.0)

    return {
        "sharpe": sharpe,
        "max_drawdown_pct": mdd,
        "profit_factor": pf,
        "net_return_pct": net_ret,
    }


def extract_fat_tail_coeff_text(cone: Dict, proj: Dict, level: int) -> str:
    """استخراج ضرایب نامتقارن دم ضخیم تجربی برای نمایش در نمای تخصصی."""
    sub = cone.get("tail_multipliers")
    if isinstance(sub, dict):
        lo_k, hi_k = f"k{level}_lo", f"k{level}_hi"
        if lo_k in sub and hi_k in sub:
            return f"−{fmt_dec(abs(float(sub[lo_k])), 2)}σ / +{fmt_dec(abs(float(sub[hi_k])), 2)}σ"
    return "±۱٫۰۰σ" if level == 68 else "±۱٫۹۶σ"


def build_human_takeaways(res: Dict, rel_info: Dict[str, Any]) -> List[str]:
    """تولید ۳ نکته کلیدی و شفاف برای جمع‌بندی نمای تخصصی."""
    meta = res["meta"]
    dec = meta["dec"]
    proj = res["projection"]
    sc = proj["scenarios"]
    lvls = proj["levels"]
    seas = res["seasonality"]
    analogs = res["analogs"]
    reg = res["macro_regime"]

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

    top_an = analogs.get("top_analogs", [])
    an_pos = sum(1 for a in top_an if a.get("next_pct", 0) > 0)
    an_txt = (
        f"در {to_fa(an_pos)} مورد از {to_fa(len(top_an))} دوره مشابه از سال ۱۴۰۰ قیمت رشد کرده است"
        if top_an
        else "دوره مشابه کافی ثبت نشده"
    )
    macro_short, _ = plain_macro_short(reg.get("code", "neutral"))
    line2 = (
        f"<b>حافظه بازار و اقتصاد کلان:</b> در {to_fa(seas['n_years'])} سال گذشته، "
        f"{to_fa(seas['wins'])} بار در همین تاریخ قیمت صعودی بوده ({fmt_dec(seas['win_rate_pct'], 0)}٪)؛ "
        f"{an_txt} و فضای کلان فعلی «{macro_short}» است."
    )

    inv_str = f"${fmt_dec(lvls['invalidation'], dec)}"
    caution_prefix = (
        "به‌دلیل پایین بودن اطمینان تاریخی مدل، از حجم‌گذاری تهاجمی خودداری کنید؛ "
        if not rel_info["is_reliable"]
        else ""
    )
    dir_inv = "بسته شدن زیر" if proj["bias_code"] != "bear" else "بسته شدن بالای"
    line3 = (
        f"<b>کنترل ریسک عملی:</b> {caution_prefix}{dir_inv} مرز "
        f"<span class='num b' style='color:#fca5a5'>{inv_str}</span> سناریوی فعلی را باطل می‌کند. "
        f"برای افق کوتاه‌مدت ۲ هفته‌ای، ابزارهای کم‌کارمزد بورسی بر خرید فیزیکی اولویت دارند."
    )
    return [line1, line2, line3]


def build_daily_snapshot_exports(
    master_data: Dict,
    quotes: Dict,
    evals: Dict[str, Dict],
    decisions_bundle: Dict[str, Any],
    dt_lbl: Dict[str, str],
) -> Tuple[str, bytes, str]:
    """تولید گزارش خلاصه روزانه به دو فرمت Markdown فارسی و CSV سازگار با اکسل (utf-8-sig)."""
    iso_date = _tehran_iso_date()
    sample_res = next((r for r in evals.values() if "macro_regime" in r), None)
    reg_label = str(sample_res["macro_regime"].get("label", "نامشخص")) if sample_res else "نامشخص"
    by_metal = decisions_bundle.get("by_metal", {})

    md_lines: List[str] = [
        "# گزارش روزانه MetalsPro v10 (پیش‌بینی ۲ هفته آینده و تصمیم‌یار ۴-گیت)",
        "",
        f"- **تاریخ:** {dt_lbl['jalali']} ({dt_lbl['greg']} · ساعت تهران {dt_lbl['clock']})",
        f"- **فضای اقتصاد کلان:** {reg_label}",
        "",
        "| فلز | قیمت فعلی | تغییر روزانه | حکم ۴-گیت | چشم‌انداز ۲ هفته | بازه احتمالی | مرز ابطال | بهترین ابزار ایران |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    csv_rows: List[Dict[str, Any]] = []
    for m in METAL_KEYS:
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
        d_info = by_metal.get(m, {})
        verdict_badge = d_info.get("badge", "🟡 صبر")
        best_tool = d_info.get("best_iran_tool", "—")
        q10 = d_info.get("q10", cone["end_68"][0])
        q90 = d_info.get("q90", cone["end_68"][1])
        rr = d_info.get("rr_ratio", 0.0)

        rng_str = f"${q10:,.{dec}f} – ${q90:,.{dec}f}"
        inv_str = f"${lvls['invalidation']:,.{dec}f}"

        md_lines.append(
            f"| {meta['short']} ({meta['ticker']}) | {px_str} | {q['day_chg']:+.2f}% | "
            f"{verdict_badge} | {bias_fa} | {rng_str} | {inv_str} | {best_tool} |"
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
                "حکم_تصمیم_یار": verdict_badge,
                "چشم_انداز_۲_هفته": bias_fa,
                "احتمال_رشد_درصد": int(sc["bull"]["prob"]),
                "احتمال_درجا_درصد": int(sc["base"]["prob"]),
                "احتمال_افت_درصد": int(sc["bear"]["prob"]),
                "کف_محدوده_q10": round(float(q10), dec),
                "سقف_محدوده_q90": round(float(q90), dec),
                "نسبت_سود_به_ریسک": round(float(rr), 2),
                "مرز_ابطال": round(float(lvls["invalidation"]), dec),
                "بهترین_ابزار_ایران": best_tool,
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
# 4. رندر هدر، کلید دوحالته، کارت‌های نرخ زنده، بنر فرصت و هشدار تقویمی
# ==============================================================================
def render_glossary_popover(is_pro: bool) -> None:
    with st.popover("❔ راهنما", use_container_width=True):
        if not is_pro:
            render_html(
                """
                <div style="font-size:13px;font-weight:800;color:#38bdf8;margin-bottom:6px">
                  راهنمای سریع نمای ساده
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۱) حکم ۴-گیت (🟢 / 🟡 / 🔴):</b>
                  هر فلز از ۴ فیلتر اصلی (سابقه دقت، جهت غالب، هم‌سویی فصلی و نسبت سود به ریسک) عبور می‌کند تا در ۵ ثانیه تکلیف ورود، صبر یا پرهیز مشخص شود.
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۲) محدوده احتمالی ۲ هفته آینده:</b>
                  بازه‌ای که با احتمال بالا قیمت طی ۱۰ روز معاملاتی آینده درون آن نوسان می‌کند.
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۳) مرز ابطال (خروج):</b>
                  قیمتی که اگر بازار از آن عبور کند، سناریوی فعلی بی‌اعتبار می‌شود و باید ریسک را کنترل کرد.
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۴) نمای تخصصی:</b>
                  اگر به نمودارهای کامل، اندیکاتورها و جزئیات آماری نیاز دارید، از کلید بالای صفحه به «نمای تخصصی» بروید.
                </div>
                """
            )
        else:
            render_html(
                """
                <div style="font-size:13px;font-weight:800;color:#38bdf8;margin-bottom:6px">
                  راهنمای نمای تخصصی (Quant Pro)
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۱) موتور ترکیبی ۲ هفته‌ای:</b>
                  تلفیق رگرسیون لجستیک تنظیم‌شده، کرنل شباهت ۴ دوره از سال ۱۴۰۰، فصلی ۱۵ ساله و متغیرهای کلان (DXY و TIPS).
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۲) ممیزی Walk-Forward و بک‌تست اقتصادی:</b>
                  ارزیابی بدون نشت داده با Brier Score، نسبت شارپ، حداکثر افت سرمایه، Profit Factor و منحنی رشد سرمایه.
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۳) ژورنال زنده:</b>
                  ثبت خودکار پیش‌بینی‌های روزانه و مقایسه آن‌ها با قیمت واقعی بازار پس از ۱۰ روز معاملاتی.
                </div>
                <div class="ex-gloss-item">
                  <b style="color:#f8fafc">۴) مدیریت کش هوشمند:</b>
                  دکمه «بروزرسانی قیمت» فقط نرخ لحظه‌ای را تازه می‌کند؛ دکمه «بازآموزش کامل مدل» کل کش هسته را بازسازی می‌کند.
                </div>
                """
            )


def render_top_section(
    master_data: Dict,
    quotes: Dict,
    evals: Dict[str, Dict],
    decisions_bundle: Dict[str, Any],
    upcoming_events: List[Dict[str, Any]],
) -> Tuple[Dict[str, str], bool]:
    """رندر نوار بالا، کلید انتخاب دوحالته، کارت ۳ فلز، بنر بهترین فرصت و نوار هشدار تقویمی."""
    dt_lbl = live_date_labels()

    # ۱) نوار انتخاب حالت نمایش (بالای صفحه، پیش‌فرض: نمای ساده)
    render_html(
        """
        <div class="ex-mode-hint">
          <span>حالت نمایش ترمینال را انتخاب کنید:</span>
          <span>MetalsPro Quant v11 · Institutional</span>
        </div>
        """
    )
    selected_mode = st.radio(
        "حالت نمایش",
        options=[MODE_SIMPLE, MODE_PRO],
        index=0,
        horizontal=True,
        key="ui_mode_toggle",
        label_visibility="collapsed",
    )
    is_pro = selected_mode == MODE_PRO

    # ۲) هدر برند + دکمه بروزرسانی قیمت (و دکمه بازآموزش کامل مدل فقط در نمای تخصصی) + راهنما
    if is_pro:
        c_hdr, c_ref, c_retrain, c_help = st.columns([4.15, 1.15, 1.35, 0.85])
    else:
        c_hdr, c_ref, c_help = st.columns([4.7, 1.2, 0.9])
        c_retrain = None

    mode_badge = "Quant Pro" if is_pro else "تصمیم سریع"
    with c_hdr:
        render_html(
            f"""
            <div class="ex-header">
              <div class="qt-flex">
                <div>
                  <div class="ex-brand">MetalsPro <span style="color:#38bdf8;font-weight:600;font-size:13px">v11 · {mode_badge}</span></div>
                  <div class="ex-subbrand">سامانه هوشمند تصمیم‌یار و پیش‌بینی ۲ هفته‌ای طلا، نقره و مس</div>
                </div>
                <span class="ex-live-chip"><span class="ex-dot ex-dot-live"></span>داده زنده بازار</span>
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
        if st.button("🔄 بروزرسانی قیمت", type="primary", use_container_width=True):
            clear_live_quotes_only()
            st.rerun()

    if is_pro and c_retrain is not None:
        with c_retrain:
            render_html("<div style='height:10px'></div>")
            if st.button("🧠 بازآموزش کامل مدل", use_container_width=True):
                clear_full_model_caches()
                st.rerun()

    with c_help:
        render_html("<div style='height:10px'></div>")
        render_glossary_popover(is_pro)

    # ۳) نوار جزئیات اقتصاد کلان (در نمای تخصصی کامل نمایش داده می‌شود)
    if is_pro:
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

    # ۴) کارت‌های قیمت ۳ فلز
    by_metal_dec = decisions_bundle.get("by_metal", {})
    cards: List[str] = []
    for m in METAL_KEYS:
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
        d_info = by_metal_dec.get(m)
        if "model" in r and "projection" in r:
            bias_fa, bias_clr, _ = plain_bias_info(r["projection"]["bias_code"])
            if is_pro:
                rel_info = get_reliability_meta(r["model"])
                right_foot = (
                    f'<span class="qt-inline" style="color:{rel_info["color"]};font-weight:700">'
                    f'<span class="qt-rel-dot {rel_info["dot_cls"]}"></span>'
                    f'<span>اطمینان: {rel_info["short_label"]}</span>'
                    f'</span>'
                )
            else:
                badge_txt = d_info["badge"] if d_info else "🟡 صبر"
                badge_clr = d_info["verdict_color"] if d_info else "#fbbf24"
                right_foot = f'<span style="color:{badge_clr};font-weight:800">{badge_txt}</span>'

            foot_html = (
                f'<div class="ex-quote-foot">'
                f'<span style="color:{bias_clr};font-weight:700">{bias_fa}</span>'
                f'{right_foot}'
                f'</div>'
            )

        cards.append(
            f'<div class="ex-quote-card {meta["css"]}">'
            f'<div class="qt-flex">'
            f'<span class="xb" style="font-size:13px;color:{meta["color"]}">{METAL_SHORT_TITLES[m]}</span>'
            f'<span class="ex-chg-pill {chg_pill_cls} num">{fmt_pct(q["day_chg"], 2)}</span>'
            f'</div>'
            f'<div class="num xb" style="font-size:23px;margin:6px 0 3px 0;color:#f8fafc">{main_px}</div>'
            f'<div class="mut" style="font-size:11px">{sub_px}</div>'
            f'{foot_html}'
            f'</div>'
        )
    render_html(f'<div class="ex-quotes-grid">{"".join(cards)}</div>')

    # ۵) بنر «بهترین فرصت امروز» در هر دو حالت (منطبق با خروجی rank_today_opportunities)
    has_clear_opp = bool(decisions_bundle.get("has_clear_opportunity"))
    headline_fa = str(decisions_bundle.get("headline_fa") or "")
    best = decisions_bundle.get("best")
    ranked = decisions_bundle.get("ranked", [])
    if ranked:
        rank_pills = []
        for idx, item in enumerate(ranked, start=1):
            rank_pills.append(
                f'<span class="ex-rank-pill">'
                f'<b style="color:{item["color"]}">{to_fa(idx)}. {item["short"]}</b>'
                f'<span style="color:{item["verdict_color"]};font-weight:700">{item["badge"]}</span>'
                f'<span class="mut">({to_fa(item["gates_passed"])} از {to_fa(item["gates_total"])} گیت · امتیاز {fmt_dec(item["score"], 0)})</span>'
                f'</span>'
            )
        if has_clear_opp and best is not None:
            render_html(
                f"""
                <div class="ex-opp-banner {best['banner_cls']}">
                  <div class="qt-flex">
                    <div class="qt-inline" style="flex-wrap:wrap">
                      <span style="font-size:12px;color:#94a3b8;font-weight:700">🏆 بهترین فرصت امروز:</span>
                      <span class="xb" style="font-size:15.5px;color:{best['color']}">{best['short']}</span>
                      <span class="ex-verdict-badge {best['badge_cls']}">{best['badge']}</span>
                    </div>
                    <span class="mut" style="font-size:11.5px">
                      ابزار پیشنهادی ایران: <b style="color:#e2e8f0">{best['best_iran_tool']}</b>
                    </span>
                  </div>
                  <div style="font-size:12.5px;color:#cbd5e1;margin-top:7px;line-height:1.75">
                    {best['one_liner']}
                  </div>
                  <div class="ex-rank-strip">{"".join(rank_pills)}</div>
                </div>
                """
            )
        else:
            no_opp_msg = headline_fa or "امروز هیچ فلزی شرایط ورود کم‌ریسک ندارد — صبر و حفظ نقدینگی بهترین تصمیم است"
            render_html(
                f"""
                <div class="ex-opp-banner ex-opp-yellow">
                  <div class="qt-flex">
                    <div class="qt-inline" style="flex-wrap:wrap">
                      <span style="font-size:12.5px;color:#fbbf24;font-weight:800">🛡️ وضعیت فرصت‌های امروز:</span>
                      <span class="ex-verdict-badge ex-verdict-yellow">🟡 صبر / حفظ نقدینگی</span>
                    </div>
                    <span class="mut" style="font-size:11.2px">فیلتر ۴-گیت برای هیچ فلزی سیگنال خرید صادر نکرد</span>
                  </div>
                  <div style="font-size:12.5px;color:#e2e8f0;margin-top:7px;line-height:1.75">
                    {no_opp_msg}
                  </div>
                  <div class="ex-rank-strip">{"".join(rank_pills)}</div>
                </div>
                """
            )

    # ۶) نوار هشدار تقویمی خوانا در صورت وجود خبر کلان مهم (FOMC / CPI / NFP) طی ۱۴ روز آینده
    if upcoming_events:
        ev_chips: List[str] = []
        for ev in upcoming_events:
            d_left = int(ev["days_left"])
            if d_left == 0:
                when_txt = "امروز"
            elif d_left == 1:
                when_txt = "فردا"
            else:
                when_txt = f"تا {to_fa(d_left)} روز دیگر"
            ev_chips.append(
                f'<span class="ex-cal-chip">'
                f'<b>{ev["code"]}</b> · {ev["title_fa"]} — {ev["jalali"]} ({when_txt})'
                f'</span>'
            )
        render_html(
            f"""
            <div class="ex-cal-alert">
              <div class="qt-flex">
                <span class="warn xb" style="font-size:12.5px">📅 هشدار تقویم اقتصاد کلان (۱۴ روز آینده)</span>
                <span style="font-size:11px;color:#fde68a">احتمال نوسان ناگهانی هنگام انتشار خبر — حجم معاملات را مدیریت کنید</span>
              </div>
              <div class="ex-cal-chips">{"".join(ev_chips)}</div>
            </div>
            """
        )

    return dt_lbl, is_pro


# ==============================================================================
# 5. تب ۱ — نمای ساده (تصمیم سریع در ۵ ثانیه، بدون اصطلاحات سنگین)
# ==============================================================================
def render_simple_forecast_tab(res: Dict, decision: Dict[str, Any]) -> None:
    if "error" in res:
        st.error(res["error"])
        return

    meta = res["meta"]
    dec = meta["dec"]
    px = float(res["quote"]["price"])

    # ۱) کارت حکم نهایی ۴-گیت (عملکرد ساده در ۵ ثانیه)
    gate_cards: List[str] = []
    for g in decision["gates"]:
        passed = bool(g["passed"])
        cls = "ex-gate-pass" if passed else "ex-gate-fail"
        icon = "✅" if passed else "❌"
        t_clr = "#34d399" if passed else "#fca5a5"
        detail_html = f'<div class="mut" style="font-size:10.5px;margin-top:4px;line-height:1.55">{g["detail"]}</div>' if g.get("detail") else ""
        gate_cards.append(
            f'<div class="ex-gate-card {cls}">'
            f'<div class="qt-flex">'
            f'<span class="b" style="font-size:11.8px;color:{t_clr}">{icon} {g["title"]}</span>'
            f'</div>'
            f'{detail_html}'
            f'</div>'
        )

    sup = res.get("supervisor") or {}
    fund_ov = res.get("fundamental_overlay") or {}
    mmi = fund_ov.get("mmi") or {}
    bias_fa, bias_clr, _ = plain_bias_info(res["projection"]["bias_code"])

    sup_trust = float(sup.get("trust_score_pct", 55.0))
    sup_emp = float(sup.get("empirical_confidence_pct", 50.0))
    sup_mult = float(sup.get("capital_multiplier", 0.5))
    sup_clr = str(sup.get("badge_color", "#f59e0b"))
    sup_dir_fa = str(sup.get("action_directive_fa", "مدیریت ریسک محتاطانه"))
    vol_guard_fa = str(sup.get("volume_guard_fa", "🟢 سالم"))
    mmi_score = float(mmi.get("mmi_score", 25.0))
    damp_f = float(fund_ov.get("dampening_factor", 1.0))
    damp_note = f" · فیلتر جذب شوک فعال ({fmt_dec(damp_f, 2)}x)" if damp_f < 0.98 else ""

    render_html(
        f"""
        <div class="ex-simple-hero">
          <div class="qt-flex">
            <div class="qt-inline" style="flex-wrap:wrap">
              <span class="xb" style="font-size:17px;color:{meta['color']}">حکم ۱۰ روز آینده — {meta['short']}</span>
              <span class="ex-verdict-badge {decision['badge_cls']}">{decision['badge']}</span>
            </div>
            <span class="ex-pill" style="background:rgba(15,23,42,0.85);color:{sup_clr};border:1px solid {sup_clr}">
              🛡️ اعتماد ناظر ارشد: <b class="num">{fmt_dec(sup_trust, 0)}٪</b> (ضریب حجم <b class="num">{fmt_dec(sup_mult, 2)}x</b>)
            </span>
          </div>

          <div class="ex-decision-grid" style="margin-top:11px">
            <div class="ex-metric-tile">
              <div class="ex-metric-lbl">۱) سمت بازار (تلفیق فنی + بنیادی)</div>
              <div class="ex-metric-val" style="color:{bias_clr}">{bias_fa}</div>
              <div class="ex-metric-sub">فاندامنتال: <b style="color:{fund_ov.get('fundamental_color', '#cbd5e1')}">{fund_ov.get('fundamental_bias_fa', 'متعادل')}</b>{damp_note}</div>
            </div>
            <div class="ex-metric-tile">
              <div class="ex-metric-lbl">۲) اعتماد تجربی Walk-Forward</div>
              <div class="ex-metric-val num" style="color:{sup_clr}">{fmt_dec(sup_trust, 0)}٪</div>
              <div class="ex-metric-sub">دقت واقعی رژیم فعلی: <b class="num">{fmt_dec(sup_emp, 1)}٪</b></div>
            </div>
            <div class="ex-metric-tile">
              <div class="ex-metric-lbl">۳) محافظ حجم و دستکاری (MMI)</div>
              <div class="ex-metric-val" style="font-size:13.5px">{vol_guard_fa}</div>
              <div class="ex-metric-sub">شاخص دستکاری/نویز: <b class="num">{fmt_dec(mmi_score, 0)}</b> از ۱۰۰</div>
            </div>
            <div class="ex-metric-tile">
              <div class="ex-metric-lbl">۴) دستور اجرایی سرمایه</div>
              <div class="ex-metric-val num" style="color:{sup_clr}">ضریب {fmt_dec(sup_mult, 2)}x</div>
              <div class="ex-metric-sub">{sup_dir_fa}</div>
            </div>
          </div>

          <div class="ex-simple-oneliner">{decision['one_liner']}</div>

          <div class="ex-gates-grid">{"".join(gate_cards)}</div>

          <div class="ex-iran-tool-box">
            <span style="font-size:12px;color:#7dd3fc;font-weight:700">🇮🇷 بهترین ابزار در بازار ایران:</span>
            <span class="xb" style="font-size:12.8px;color:#f8fafc">{decision['best_iran_tool']}</span>
          </div>
        </div>
        """
    )

    # ۲) نمودار مینیمال chart_simple_price_bar (فقط مرز خروج، قیمت فعلی و محدوده هدف)
    try:
        fig_simple = _invoke_with_matching_args(
            chart_simple_price_bar,
            (res,),
            {
                "res": res,
                "decision": decision,
                "current_price": px,
                "invalidation": decision["invalidation"],
                "q10": decision["q10"],
                "q90": decision["q90"],
                "metal_short": meta["short"],
                "color": meta["color"],
                "dec": dec,
            },
        )
        if fig_simple is not None:
            st.plotly_chart(fig_simple, use_container_width=True, config={"displayModeBar": False})
    except Exception as exc:
        st.warning(f"نمایش نمودار ساده برای {meta['short']} با خطا مواجه شد: {exc}")

    # ۳) باکس ۳ عدد کلیدی (محدوده احتمالی، نسبت سود به ریسک، مرز ابطال)
    rr = float(decision["rr_ratio"])
    rr_cls = "up" if rr >= 1.8 else ("warn" if rr >= 1.2 else "dn")
    rr_hint = "نسبت جذاب برای ورود" if rr >= 1.8 else ("متوسط (نیاز به ورود محتاطانه)" if rr >= 1.2 else "سود نسبت به ریسک کافی نیست")

    render_html(
        f"""
        <div class="ex-key3-grid">
          <div class="ex-key3-card">
            <div class="mut" style="font-size:11.5px;font-weight:600">محدوده احتمالی ۲ هفته آینده</div>
            <div class="xb num" style="font-size:18px;color:#f8fafc;margin-top:6px">
              ${fmt_dec(decision['q10'], dec)} – ${fmt_dec(decision['q90'], dec)}
            </div>
            <div class="mut" style="font-size:10.8px;margin-top:4px">دامنه محتمل نوسان ۱۰ روز معاملاتی آینده</div>
          </div>

          <div class="ex-key3-card">
            <div class="mut" style="font-size:11.5px;font-weight:600">نسبت سود به ریسک</div>
            <div class="xb num {rr_cls}" style="font-size:19px;margin-top:6px">
              {fmt_dec(rr, 2)} : 1
            </div>
            <div class="mut" style="font-size:10.8px;margin-top:4px">{rr_hint}</div>
          </div>

          <div class="ex-key3-card ex-key3-card-warn">
            <div class="dn" style="font-size:11.5px;font-weight:700">مرز ابطال (حد خروج)</div>
            <div class="dn xb num" style="font-size:19px;margin-top:6px">
              ${fmt_dec(decision['invalidation'], dec)}
            </div>
            <div class="mut" style="font-size:10.8px;margin-top:4px">عبور و تثبیت از این مرز سناریو را باطل می‌کند</div>
          </div>
        </div>
        """
    )


# ==============================================================================
# 6. تب ۱ — نمای تخصصی (Quant Pro: نمودارهای کامل charts.py + جدول اندیکاتورها + گزارش ۳ خطی)
# ==============================================================================
def render_pro_forecast_tab(res: Dict) -> None:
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
            f'<b>یادداشت احتیاط آماری برای {meta["short"]}:</b> '
            f'درجه اطمینان تاریخی مدل برای این فلز در سطح <b>پایین</b> است '
            f'(Brier = <span class="num">{rel_info["brier_score"]:.4f}</span>). '
            f'از این تحلیل صرفاً برای <b>سنجش دامنه نوسان و مرز ابطال (${fmt_dec(lvls["invalidation"], dec)})</b> استفاده کنید.'
            f'</div>'
        )

    ev_raw = res.get("executive_verdict")
    if isinstance(ev_raw, dict) and ev_raw.get("lines"):
        quant_3_lines = list(ev_raw["lines"])[:3]
    else:
        quant_3_lines = build_human_takeaways(res, rel_info)
    takeaway_items = "".join(f"<li>{t}</li>" for t in quant_3_lines)

    # ۱) کارت خلاصه کمی و توزیع احتمال
    render_html(
        f"""
        <div class="ex-hero">
          <div class="qt-flex">
            <div class="qt-inline" style="flex-wrap:wrap">
              <span class="xb" style="font-size:16.5px;color:{meta['color']}">تحلیل کمی ۲ هفته آینده — {meta['short']}</span>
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
              <div class="ex-metric-lbl">بازه محتمل دم ضخیم (۶۸٪)</div>
              <div class="ex-metric-val num">${fmt_dec(cone['end_68'][0], dec)} – ${fmt_dec(cone['end_68'][1], dec)}</div>
              <div class="ex-metric-sub">بازه ۹۵٪: <span class="num">${fmt_dec(cone['end_95'][0], dec)} – ${fmt_dec(cone['end_95'][1], dec)}</span></div>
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
            <div class="mut" style="font-size:11px;font-weight:700">گزارش ۳ خطی کمی:</div>
            <ul class="ex-takeaway-list">{takeaway_items}</ul>
          </div>
        </div>
        """
    )

    # ۱.۵) کارت ناظر ارشد (۶ محور ممیزی) + کارت فاندامنتال، فیلتر اخبار سیاسی و شاخص MMI
    sup = res.get("supervisor") or {}
    fund_ov = res.get("fundamental_overlay") or {}
    mmi = fund_ov.get("mmi") or {}
    news_pack = fund_ov.get("news") or {}

    if sup:
        ax_tiles = []
        for ax in sup.get("axes", []):
            st_code = ax.get("status", "warn")
            icon = "✅" if st_code == "pass" else ("⚠️" if st_code == "warn" else "🔴")
            cls_ax = "ex-gate-pass" if st_code == "pass" else ("ex-gate-fail" if st_code == "fail" else "")
            ax_tiles.append(
                f'<div class="ex-gate-card {cls_ax}">'
                f'<div class="qt-flex" style="font-size:11.5px">'
                f'<span class="b">{icon} {ax["title"]}</span>'
                f'<span class="num mut">{fmt_dec(ax["score"], 1)}/{to_fa(ax["max"])}</span>'
                f'</div>'
                f'<div class="mut" style="font-size:10.5px;margin-top:4px;line-height:1.55">{ax["detail_fa"]}</div>'
                f'</div>'
            )
        ded_list = sup.get("deductions_fa") or []
        ded_html = (
            '<div class="mut" style="font-size:11px;margin-top:8px;line-height:1.7"><b>دلایل تعدیل امتیاز:</b> '
            + " · ".join(ded_list[:4])
            + "</div>"
            if ded_list
            else ""
        )
        render_html(
            f"""
            <div class="qt-card" style="border-right:3px solid {sup.get('badge_color', '#38bdf8')}">
              <div class="qt-section-title">
                <span>🛡️ ممیزی ناظر ارشد و محافظ حجم (Meta-Supervisor · Volume Guard)</span>
                <span class="ex-pill" style="background:rgba(15,23,42,0.85);color:{sup.get('badge_color', '#f59e0b')};border:1px solid {sup.get('badge_color', '#f59e0b')}">
                  اعتماد: <b class="num">{fmt_dec(sup.get('trust_score_pct', 0), 1)}٪</b> · ضریب حجم: <b class="num">{fmt_dec(sup.get('capital_multiplier', 0), 2)}x</b>
                </span>
              </div>
              <div style="font-size:12px;color:#e2e8f0;margin-bottom:8px">{sup.get('action_directive_fa', '')}</div>
              <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px">{"".join(ax_tiles)}</div>
              {ded_html}
            </div>
            """
        )

    if fund_ov:
        drv_chips = "".join(
            f'<span class="ex-chip">{d["name"]}: <b class="num {"up" if d["score"] > 0.1 else ("dn" if d["score"] < -0.1 else "mut")}">{d["score"]:+.2f}</b></span>'
            for d in fund_ov.get("drivers", [])
        )
        noise_notes = fund_ov.get("noise_reasons") or []
        noise_html = (
            f'<div class="ex-note-caution" style="margin-top:8px"><b>فیلتر جذب شوک موقت (Dampening={fmt_dec(fund_ov.get("dampening_factor", 1.0), 2)}x):</b> '
            + " · ".join(noise_notes)
            + "</div>"
            if noise_notes
            else ""
        )
        render_html(
            f"""
            <div class="qt-card">
              <div class="qt-section-title">
                <span>🌍 لایه فاندامنتال کمی، فیلتر اخبار سیاسی و شاخص دستکاری بازار (MMI)</span>
                <span style="color:{mmi.get('badge_color', '#10b981')};font-size:11.5px;font-weight:800">
                  MMI: <span class="num">{fmt_dec(mmi.get('mmi_score', 0), 1)}/100</span> · {mmi.get('regime_label_fa', '')}
                </span>
              </div>
              <div class="qt-kpi-grid">
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">امتیاز فاندامنتال سخت</div>
                  <div class="xb num" style="color:{fund_ov.get('fundamental_color', '#f8fafc')};font-size:14.5px;margin-top:2px">{fund_ov.get('fundamental_score', 0):+.2f} ({fund_ov.get('fundamental_bias_fa', '')})</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">تلفیق احتمال (خام → نهایی)</div>
                  <div class="xb num" style="font-size:14px;margin-top:2px">{fmt_dec(fund_ov.get('p_up_ml_raw', 0.5)*100, 1)}٪ ← {fmt_dec(fund_ov.get('p_up_fused', 0.5)*100, 1)}٪</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">ضریب جذب شوک (Dampening)</div>
                  <div class="xb num" style="font-size:14.5px;margin-top:2px">{fmt_dec(fund_ov.get('dampening_factor', 1.0), 2)}x</div>
                </div>
                <div class="qt-kpi">
                  <div class="mut" style="font-size:10.5px">پایش اخبار مرجع (سخت / نویز سیاسی)</div>
                  <div class="b num" style="font-size:13px;margin-top:2px">{to_fa(news_pack.get('hard_macro_count', 0))} سخت · {to_fa(news_pack.get('political_noise_count', 0))} نویز</div>
                </div>
              </div>
              <div class="ex-macro-items" style="margin-top:8px">{drv_chips}</div>
              {noise_html}
            </div>
            """
        )

        headlines = news_pack.get("headlines") or []
        if headlines:
            with st.expander(f"📰 مشاهده آخرین تیترهای تفکیک‌شده منابع مرجع ({to_fa(len(headlines))} خبر)", expanded=False):
                h_rows = []
                for hl in headlines:
                    cat_clr = "#10b981" if hl["category"] == "hard_macro" else ("#f87171" if hl["category"] == "political_noise" else "#38bdf8")
                    h_rows.append(
                        f"<tr>"
                        f'<td style="color:{cat_clr};font-weight:700;white-space:nowrap">{hl["category_fa"]}</td>'
                        f'<td class="num">{fmt_dec(hl["weight"], 2)}</td>'
                        f'<td class="mut" style="white-space:nowrap">{hl["source"]}</td>'
                        f'<td style="direction:ltr;text-align:left">{hl["title"]}</td>'
                        f"</tr>"
                    )
                render_html(
                    f"""
                    <div style="overflow-x:auto">
                      <table class="qt-table">
                        <thead><tr><th>طبقه‌بندی</th><th>وزن منبع</th><th>مرجع</th><th>تیتر خبر</th></tr></thead>
                        <tbody>{"".join(h_rows)}</tbody>
                      </table>
                    </div>
                    """
                )

    # ۲) نمودار مستقیم مخروط دم ضخیم از charts.py
    st.plotly_chart(
        chart_price_and_cone(res),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # ۳) نوار ۴ سطح کلیدی متوازن (با صفت style یکپارچه و فونت هم‌اندازه برای حمایت‌ها و مقاومت‌ها)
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
            <div class="xb num" style="color:#38bdf8;font-size:14px;margin-top:3px">${fmt_dec(lvls['resistance_1'], dec)}</div>
          </div>
          <div class="ex-lvl-card">
            <div class="mut" style="font-size:10.5px">مقاومت دوم (قوی)</div>
            <div class="xb num" style="color:#38bdf8;font-size:14px;margin-top:3px">${fmt_dec(lvls['resistance_2'], dec)}</div>
          </div>
        </div>
        """
    )

    # ۴) بخش دو ستونه: ۴ دوره مشابه ۱۴۰۰+ و سابقه فصلی ۱۵ ساله (مستقیم از charts.py)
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
                تطبیق مسیر ۲ هفته اخیر با دوره‌های هم‌الگو از سال ۱۴۰۰ به بعد (با اعمال پنجره Embargo بدون نشت).
              </div>
            </div>
            """
        )
        st.plotly_chart(
            chart_analog_overlay(res),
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
            chart_seasonality_15y(res),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # ۵) جدول کامل جزئیات اندیکاتورها و پارامترهای کمی
    tail_68 = extract_fat_tail_coeff_text(cone, proj, 68)
    tail_95 = extract_fat_tail_coeff_text(cone, proj, 95)
    cmf_val = float(res.get("feature_snapshot", {}).get("etf_flow_20d", 0.0))
    ema_state = "صعودی (EMA20 > EMA50)" if ind["ema20"] >= ind["ema50"] else "نزولی (EMA20 < EMA50)"
    embargo_fa = date_to_jalali_str(analogs["embargo_cutoff_date"]) if analogs.get("embargo_cutoff_date") else "—"
    log_loss_val = _safe_float(mdl.get("log_loss"), None)
    ll_txt = f"{log_loss_val:.4f}" if log_loss_val is not None else "—"

    render_html(
        f"""
        <div class="qt-card" style="margin-top:10px">
          <div class="qt-section-title">
            <span>جدول جزئیات اندیکاتورها و خروجی موتور کمی — {meta['short']}</span>
            <span class="mut" style="font-size:11px">تعداد روزهای بررسی‌شده: {to_fa(res['n_trading_days'])} روز معاملاتی</span>
          </div>
          <div style="overflow-x:auto">
            <table class="qt-table">
              <thead>
                <tr>
                  <th>شاخص / متغیر</th>
                  <th>مقدار فعلی</th>
                  <th>شاخص / متغیر</th>
                  <th>مقدار فعلی</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td class="mut">RSI(14) · هیستوگرام MACD</td>
                  <td class="num b">{fmt_dec(ind['rsi14'], 1)} | {fmt_dec(ind['macd_hist'], dec)}</td>
                  <td class="mut">جریان پول ETF (CMF 20d)</td>
                  <td class="num b {'up' if cmf_val >= 0 else 'dn'}">{fmt_pct(cmf_val * 100.0, 1)}</td>
                </tr>
                <tr>
                  <td class="mut">روند میانگین‌های متحرک</td>
                  <td class="b">{ema_state}</td>
                  <td class="mut">ATR(14) روزانه · نسبت ATR10/50</td>
                  <td class="num b">${fmt_dec(lvls['atr14'], dec)} · {fmt_dec(ind['atr_ratio'], 2)}x</td>
                </tr>
                <tr>
                  <td class="mut">ضرایب دم ضخیم ۶۸٪ / ۹۵٪</td>
                  <td class="num b">{tail_68} | {tail_95}</td>
                  <td class="mut">نوسان ۱۰ روزه (σ10d)</td>
                  <td class="num b">±{fmt_dec(proj['sigma_10d_pct'], 2)}٪</td>
                </tr>
                <tr>
                  <td class="mut">ساختار بازار · کارایی کافمن (ER10)</td>
                  <td class="b">{res.get('technical_regime', {}).get('label', '—')} · <span class="num">{fmt_dec(ind.get('er_10', 0.0), 2)}</span></td>
                  <td class="mut">روند هفتگی علّی · فشردگی بولینگر</td>
                  <td class="num b">{fmt_dec(ind.get('wk_trend', 0.0), 2)} | {fmt_dec(ind.get('bb_squeeze', 0.0), 2)}</td>
                </tr>
                <tr>
                  <td class="mut">مدل ترکیبی (لجستیک / GBDT · α)</td>
                  <td class="num b">{fmt_dec(mdl.get('p_up_logistic', mdl['p_up_live'])*100, 1)}٪ / {fmt_dec(mdl.get('p_up_gbdt', mdl['p_up_live'])*100, 1)}٪ · α={fmt_dec(mdl.get('ensemble_alpha', 0.5), 2)}</td>
                  <td class="mut">چندک‌های ۱۰ روزه (q10 / q50 / q90)</td>
                  <td class="num b">{fmt_pct(mdl.get('q10_ret_pct', 0.0), 1)} / {fmt_pct(mdl.get('q50_ret_pct', 0.0), 1)} / {fmt_pct(mdl.get('q90_ret_pct', 0.0), 1)}</td>
                </tr>
                <tr>
                  <td class="mut">احتمال نهایی · کرنل الگو</td>
                  <td class="num b">{fmt_dec(mdl['p_up_live']*100, 1)}٪ · {fmt_dec(analogs['kernel_prob_up']*100, 1)}٪</td>
                  <td class="mut">Brier / Skill / Log-Loss</td>
                  <td class="num b" style="color:{rel_info['color']}">{rel_info['brier_score']:.4f} ({rel_info['brier_skill']*100:+.1f}%) · {ll_txt}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="mut" style="font-size:11px;margin-top:8px">
            منبع داده: {res['quote'].get('source', '—')} · سقف مجاز تطبیق بدون نشت (Embargo): {embargo_fa}
          </div>
        </div>
        """
    )


# ==============================================================================
# 7. تب ۳: دقت، ممیزی اقتصادی Walk-Forward و ژورنال زنده «چه گفتیم / چه شد»
# ==============================================================================
def _render_live_journal_section(master_data: Dict, quotes: Dict) -> None:
    """بخش اختصاصی ژورنال زنده با نمایش تمیز فارسی خروجی (journal_df, summary) از storage_journal.py."""
    summary_j: Dict[str, Any] = {}
    try:
        raw_journal = get_evaluated_journal(
            ohlcv_map=master_data.get("ohlcv", {}),
            horizon_days=HORIZON_DAYS,
        )
    except Exception as exc:
        render_html(
            f"""
            <div class="qt-card">
              <div class="qt-section-title"><span>📒 ژورنال زنده: چه گفتیم / چه شد</span></div>
              <div class="mut" style="font-size:12px">امکان خواندن ژورنال زنده در این لحظه فراهم نشد: {exc}</div>
            </div>
            """
        )
        return

    df_j: pd.DataFrame
    if isinstance(raw_journal, tuple) and len(raw_journal) >= 1:
        df_j = raw_journal[0].copy() if isinstance(raw_journal[0], pd.DataFrame) else pd.DataFrame()
        if len(raw_journal) >= 2 and isinstance(raw_journal[1], dict):
            summary_j = raw_journal[1]
    elif isinstance(raw_journal, pd.DataFrame):
        df_j = raw_journal.copy()
    elif isinstance(raw_journal, list):
        df_j = pd.DataFrame(raw_journal)
    elif isinstance(raw_journal, dict):
        recs = raw_journal.get("records") or raw_journal.get("rows") or raw_journal.get("journal") or []
        df_j = pd.DataFrame(recs)
    else:
        df_j = pd.DataFrame()

    if df_j.empty:
        render_html(
            """
            <div class="qt-card">
              <div class="qt-section-title">
                <span>📒 ژورنال زنده: چه گفتیم / چه شد</span>
                <span class="mut" style="font-size:11px">ثبت خودکار روزانه فعال است</span>
              </div>
              <div class="mut" style="font-size:12px;line-height:1.8">
                پیش‌بینی امروز هر ۳ فلز به‌صورت خودکار در ژورنال ثبت شد. پس از سپری شدن بازه ۱۰ روز معاملاتی، قیمت واقعی بازار با پیش‌بینی ثبت‌شده تطبیق داده شده و در این جدول نمایش داده می‌شود.
              </div>
            </div>
            """
        )
        return

    def _col_val(row: pd.Series, keys: Tuple[str, ...], default: Any = None) -> Any:
        for k in keys:
            if k in row.index and pd.notna(row[k]) and str(row[k]).strip() != "":
                return row[k]
        return default

    total_rows = len(df_j)
    evaluated_cnt = 0
    hits_cnt = 0
    rows_html: List[str] = []

    for _, row in df_j.head(40).iterrows():
        raw_dt = _col_val(row, ("jalali_date", "تاریخ_جلالی", "date", "forecast_date", "iso_date", "created_at"), "—")
        if isinstance(raw_dt, (date, datetime)):
            dt_fa = date_to_jalali_str(raw_dt)
        elif isinstance(raw_dt, str) and len(raw_dt) >= 10 and raw_dt[4] == "-" and raw_dt[7] == "-":
            try:
                dt_fa = date_to_jalali_str(date.fromisoformat(raw_dt[:10]))
            except ValueError:
                dt_fa = to_fa(raw_dt[:10])
        else:
            dt_fa = to_fa(str(raw_dt))

        m_raw = str(_col_val(row, ("metal", "metal_key", "asset", "فلز"), "—")).lower()
        meta = METALS_META.get(m_raw)
        metal_fa = meta["short"] if meta else str(_col_val(row, ("metal_name", "short", "فلز"), m_raw))
        metal_clr = meta["color"] if meta else "#f8fafc"
        dec = meta["dec"] if meta else 2

        entry_px = _safe_float(_col_val(row, ("ref_price", "entry_price", "price_at_forecast", "price", "quote_price", "close")), None)
        entry_txt = f"${fmt_dec(entry_px, dec)}" if entry_px is not None else "—"

        said_raw = _col_val(row, ("action_code", "verdict", "action", "badge", "bias_fa", "bias", "signal", "prediction", "حکم"), None)
        p_up = _safe_float(_col_val(row, ("p_up", "prob_up", "bull_prob")), None)
        p_up_suffix = f" ({fmt_dec(p_up * 100.0 if p_up <= 1.0 else p_up, 0)}٪)" if p_up is not None else ""
        if said_raw is not None:
            said_low = str(said_raw).strip().lower()
            action_fa_map = {
                "buy": "🟢 ورود پله‌ای",
                "caution_bear": "🔴 پرریسک / نزولی",
                "wait": "🟡 صبر",
                "bull": "صعودی",
                "bear": "نزولی",
                "neutral": "خنثی",
            }
            said_txt = action_fa_map.get(said_low, str(said_raw)) + p_up_suffix
        elif p_up is not None:
            pct = p_up * 100.0 if p_up <= 1.0 else p_up
            said_txt = f"احتمال رشد {fmt_dec(pct, 0)}٪"
        else:
            said_txt = "—"

        actual_px = _safe_float(_col_val(row, ("realized_price", "actual_price", "exit_price", "price_after_10d")), None)
        days_el = _safe_float(_col_val(row, ("trading_days_elapsed",)), None)
        if actual_px is not None:
            actual_txt = f"${fmt_dec(actual_px, dec)}"
        elif days_el is not None:
            actual_txt = f"در انتظار ({to_fa(int(days_el))} از {to_fa(HORIZON_DAYS)} روز)"
        else:
            actual_txt = "در انتظار سررسید"

        ret_pct = _safe_float(_col_val(row, ("realized_return_pct", "actual_return_pct", "return_pct", "realized_ret")), None)
        if ret_pct is None and entry_px and actual_px and entry_px > 0:
            ret_pct = ((actual_px / entry_px) - 1.0) * 100.0

        if ret_pct is not None:
            ret_cls = "up" if ret_pct >= 0 else "dn"
            ret_txt = f'<span class="{ret_cls} b num">{fmt_pct(ret_pct, 2)}</span>'
        else:
            ret_txt = '<span class="mut">—</span>'

        dir_ok = _col_val(row, ("direction_correct", "outcome", "hit", "is_correct", "نتیجه"), None)
        row_status = str(_col_val(row, ("status",), "")).strip().lower()
        in_cone = _col_val(row, ("in_q10_q90",), None)
        cone_tag = " · داخل بازه" if in_cone is True else (" · خارج بازه" if in_cone is False else "")

        if row_status == "pending" or (dir_ok is None and row_status != "evaluated"):
            status_badge = '<span class="ex-j-badge ex-j-pending">⏳ باز / در انتظار</span>'
        elif dir_ok is True or dir_ok == 1 or str(dir_ok).strip().lower() in ("true", "win", "hit", "correct", "pass", "درست", "✅"):
            evaluated_cnt += 1
            hits_cnt += 1
            status_badge = f'<span class="ex-j-badge ex-j-win">✅ درست{cone_tag}</span>'
        elif dir_ok is False or dir_ok == 0 or str(dir_ok).strip().lower() in ("false", "loss", "miss", "wrong", "fail", "خطا", "❌"):
            evaluated_cnt += 1
            status_badge = f'<span class="ex-j-badge ex-j-loss">❌ خطا{cone_tag}</span>'
        else:
            status_badge = '<span class="ex-j-badge ex-j-pending">⏳ باز / در انتظار</span>'

        rows_html.append(
            f"<tr>"
            f'<td class="num">{dt_fa}</td>'
            f'<td style="color:{metal_clr};font-weight:800">{metal_fa}</td>'
            f'<td class="num">{entry_txt}</td>'
            f'<td class="b">{said_txt}</td>'
            f'<td class="num">{actual_txt}</td>'
            f"<td>{ret_txt}</td>"
            f"<td>{status_badge}</td>"
            f"</tr>"
        )

    acc_txt = f"{fmt_dec((hits_cnt / evaluated_cnt) * 100.0, 1)}٪" if evaluated_cnt > 0 else "—"

    render_html(
        f"""
        <div class="qt-card" style="margin-top:12px">
          <div class="qt-section-title">
            <span>📒 ژورنال زنده: چه گفتیم / چه شد</span>
            <span class="mut" style="font-size:11px">
              ثبت‌شده: <b class="num">{to_fa(total_rows)}</b> · ارزیابی‌شده: <b class="num">{to_fa(evaluated_cnt)}</b> · نرخ اصابت واقعی: <b class="up num">{acc_txt}</b>
            </span>
          </div>
          <div style="overflow-x:auto">
            <table class="qt-table">
              <thead>
                <tr>
                  <th>تاریخ ثبت</th>
                  <th>فلز</th>
                  <th>قیمت زمان ثبت</th>
                  <th>چه گفتیم</th>
                  <th>قیمت واقعی (پس از ۱۰ روز)</th>
                  <th>تغییر واقعی</th>
                  <th>چه شد</th>
                </tr>
              </thead>
              <tbody>{"".join(rows_html)}</tbody>
            </table>
          </div>
        </div>
        """
    )


def render_audit_tab(master_data: Dict, quotes: Dict, evals: Dict[str, Dict]) -> None:
    rows_html = []
    for m in METAL_KEYS:
        r = evals[m]
        if "model" not in r:
            continue
        mdl = r["model"]
        meta = r["meta"]
        rel_info = get_reliability_meta(mdl)
        econ = extract_economic_backtest(mdl)

        bs = rel_info["brier_score"]
        bss = rel_info["brier_skill"] * 100.0
        bss_cls = "up" if bss > 0 else "dn"

        sh = econ["sharpe"]
        mdd = econ["max_drawdown_pct"]
        pf = econ["profit_factor"]
        nr = econ["net_return_pct"]

        sh_txt = fmt_dec(sh, 2) if sh is not None else "—"
        sh_cls = "up" if (sh is not None and sh >= 0.8) else ("dn" if (sh is not None and sh < 0) else "mut")

        mdd_txt = f"{fmt_dec(mdd, 1)}٪" if mdd is not None else "—"
        pf_txt = fmt_dec(pf, 2) if pf is not None else "—"
        pf_cls = "up" if (pf is not None and pf >= 1.2) else ("dn" if (pf is not None and pf < 1.0) else "mut")

        nr_txt = fmt_pct(nr, 1) if nr is not None else "—"
        nr_cls = "up" if (nr is not None and nr > 0) else ("dn" if (nr is not None and nr < 0) else "mut")

        sup_m = r.get("supervisor") or {}
        sup_sc = float(sup_m.get("trust_score_pct", 50.0))
        sup_c = str(sup_m.get("badge_color", "#f59e0b"))
        sup_mul = float(sup_m.get("capital_multiplier", 0.5))
        rows_html.append(
            f"<tr>"
            f'<td style="color:{meta["color"]};font-weight:800">{meta["short"]} ({meta["ticker"]})</td>'
            f'<td><b class="num" style="color:{sup_c}">{fmt_dec(sup_sc, 0)}٪</b> <span class="mut num">({fmt_dec(sup_mul, 2)}x)</span></td>'
            f'<td><span class="qt-inline"><span class="qt-rel-dot {rel_info["dot_cls"]}"></span>'
            f'<span class="xb num" style="color:{rel_info["color"]}">{bs:.4f}</span></span></td>'
            f'<td class="{bss_cls} b num">{bss:+.2f}%</td>'
            f'<td class="{sh_cls} b num">{sh_txt}</td>'
            f'<td class="dn b num">{mdd_txt}</td>'
            f'<td class="{pf_cls} b num">{pf_txt}</td>'
            f'<td class="{nr_cls} b num">{nr_txt}</td>'
            f'<td class="num">{mdl["hit_rate"]*100:.1f}%</td>'
            f'<td class="num">{to_fa(mdl["n_audit"])} دوره</td>'
            f"</tr>"
        )

    render_html(
        f"""
        <div class="qt-card">
          <div class="qt-section-title">
            <span>ممیزی آماری و بک‌تست اقتصادی خارج از نمونه (Walk-Forward Audit)</span>
            <span class="mut" style="font-size:11px">مرز پرتاب سکه: Brier = 0.2500 (کمتر بهتر است)</span>
          </div>
          <div style="overflow-x:auto">
            <table class="qt-table">
              <thead>
                <tr>
                  <th>فلز</th>
                  <th>اعتماد ناظر</th>
                  <th>Brier Score</th>
                  <th>مهارت مدل</th>
                  <th>نسبت شارپ</th>
                  <th>حداکثر افت سرمایه</th>
                  <th>Profit Factor</th>
                  <th>بازده خالص</th>
                  <th>نرخ اصابت</th>
                  <th>تعداد آزمون</th>
                </tr>
              </thead>
              <tbody>{"".join(rows_html)}</tbody>
            </table>
          </div>
          <div class="mut" style="font-size:11px;margin-top:9px;line-height:1.75">
            تمامی شاخص‌های آماری و اقتصادی صرفاً بر پایه پیش‌بینی‌های خارج از نمونه (صفر Data Leakage) محاسبه شده‌اند.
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
        _render_live_journal_section(master_data, quotes)
        return

    mdl = res["model"]
    meta = res["meta"]

    # نمودار منحنی رشد سرمایه Walk-Forward
    try:
        fig_eq = _invoke_with_matching_args(
            chart_walk_forward_equity,
            (mdl["audit_df"], meta["short"], meta["color"]),
            {
                "res": res,
                "mdl": mdl,
                "model": mdl,
                "audit_df": mdl.get("audit_df"),
                "equity_df": mdl.get("equity_df") or mdl.get("audit_df"),
                "backtest": mdl.get("backtest") or mdl.get("audit_df"),
                "metal_short": meta["short"],
                "metal_name": meta["short"],
                "name": meta["short"],
                "title": meta["short"],
                "color": meta["color"],
            },
        )
        if fig_eq is not None:
            st.plotly_chart(fig_eq, use_container_width=True, config={"displayModeBar": False})
    except Exception as exc:
        st.warning(f"نمایش نمودار منحنی رشد سرمایه با خطا مواجه شد: {exc}")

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

    c_reg, c_fw = st.columns([1.0, 1.15])
    with c_reg:
        st.plotly_chart(
            chart_regime_confidence_bars(res.get("wf_confidence_lookup") or {}, meta["short"], meta["color"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with c_fw:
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

    # بخش اختصاصی ژورنال زنده: چه گفتیم / چه شد
    _render_live_journal_section(master_data, quotes)


# ==============================================================================
# 7.5. تب ۴: 🕰️ آزمون تاریخی (سفر در زمان — پیش‌بینی ۱۰ روزه روی هر تاریخ دلخواه)
# ==============================================================================
def render_time_machine_tab(master_data: Dict) -> None:
    """
    آزمون شفاف و بدون نگاه به آینده روی هر تاریخ دلخواه در گذشته (مثلاً فروردین ۱۴۰۴):
    مدل تمام داده‌های بعد از تاریخ انتخابی را پنهان می‌کند، پیش‌بینی ۱۰ روز معاملاتی آینده را
    می‌سازد و سپس آن را کنار واقعیت واقعی بازار در همان ۱۰ روز قرار می‌دهد.
    """
    render_html(
        """
        <div class="qt-card">
          <div class="qt-section-title">
            <span>🕰️ آزمون سفر در زمان: راستی‌آزمایی پیش‌بینی ۱۰ روزه روی هر تاریخ دلخواه</span>
            <span class="ex-live-chip">صفر نگاه به آینده (Zero Look-Ahead)</span>
          </div>
          <div class="mut" style="font-size:11.8px;line-height:1.8">
            هر تاریخی از گذشته را انتخاب کنید (مثلاً <b>فروردین ۱۴۰۴</b>). سیستم تمام داده‌های بعد از آن تاریخ را
            به‌طور کامل مسدود می‌کند، مدل را صرفاً با اطلاعات موجود در همان روز آموزش می‌دهد، پیش‌بینی ۱۰ روز آینده را
            صادر می‌کند و سپس نتیجه را با <b>عملکرد واقعی بازار</b> در آن ۱۰ روز مقایسه می‌نماید.
          </div>
        </div>
        """
    )

    c_m, c_pre, c_dt = st.columns([1.1, 1.4, 1.2])
    with c_m:
        tm_metal_lbl = st.selectbox(
            "انتخاب فلز برای آزمون",
            options=["طلا", "نقره", "مس"],
            key="tm_metal_select",
        )
    m_key = {"طلا": "xau", "نقره": "xag", "مس": "cu"}[tm_metal_lbl]
    df_m = master_data["ohlcv"].get(m_key, pd.DataFrame())
    if df_m is None or len(df_m) < 480:
        st.warning("داده تاریخی کافی برای اجرای آزمون سفر در زمان این فلز موجود نیست.")
        return

    min_valid_dt = df_m.index[350].date()
    max_valid_dt = df_m.index[-HORIZON_DAYS - 2].date()

    preset_options = {
        "انتخاب دستی از تقویم میلادی": None,
        "فروردین ۱۴۰۴ (2025-04-04)": date(2025, 4, 4),
        "تیر ۱۴۰۴ (2025-07-02)": date(2025, 7, 2),
        "مهر ۱۴۰۴ (2025-10-03)": date(2025, 10, 3),
        "دی ۱۴۰۴ (2026-01-05)": date(2026, 1, 5),
        "فروردین ۱۴۰۵ (2026-04-03)": date(2026, 4, 3),
    }
    valid_presets = [
        k for k, v in preset_options.items()
        if v is None or (min_valid_dt <= v <= max_valid_dt)
    ]

    with c_pre:
        preset_choice = st.selectbox(
            "تاریخ‌های آماده (جلالی / میلادی)",
            options=valid_presets,
            index=1 if len(valid_presets) > 1 else 0,
            key="tm_preset_select",
        )

    default_dt = preset_options.get(preset_choice)
    if default_dt is None or not (min_valid_dt <= default_dt <= max_valid_dt):
        default_dt = min(max_valid_dt, max(min_valid_dt, max_valid_dt - timedelta(days=90)))

    with c_dt:
        chosen_dt = st.date_input(
            "تاریخ مبنای آزمون (میلادی)",
            value=default_dt,
            min_value=min_valid_dt,
            max_value=max_valid_dt,
            key="tm_date_input",
        )

    run_clicked = st.button("🔍 اجرای آزمون واقعی سفر در زمان (۱۰ روز آینده)", type="primary", use_container_width=True)
    cache_state_key = f"tm_result_{m_key}_{chosen_dt.isoformat()}"

    if run_clicked or cache_state_key in st.session_state:
        if run_clicked or cache_state_key not in st.session_state:
            with st.spinner(f"در حال پنهان‌کردن آینده، آموزش علّی مدل تا {date_to_jalali_str(chosen_dt)} و سنجش واقعیت ۱۰ روز بعد..."):
                st.session_state[cache_state_key] = simulate_historical_date_forecast(
                    metal=m_key,
                    master_data=master_data,
                    target_date=chosen_dt,
                )

        sim = st.session_state[cache_state_key]
        if "error" in sim:
            st.error(sim["error"])
            return

        meta = sim["meta"]
        dec = meta["dec"]
        proj = sim["projection"]
        dir_ok = bool(sim["direction_correct"])
        in_q = bool(sim["stayed_in_q10_q90"])
        inv_hit = bool(sim["invalidation_hit"])

        dir_badge = '<span class="ex-j-badge ex-j-win">✅ جهت پیش‌بینی درست بود</span>' if dir_ok else '<span class="ex-j-badge ex-j-loss">❌ جهت پیش‌بینی خطا بود</span>'
        q_badge = '<span class="ex-j-badge ex-j-win">✅ داخل بازه q10..q90 ماند</span>' if in_q else '<span class="ex-j-badge ex-j-loss">⚠️ خارج از بازه بسته شد</span>'
        inv_badge = '<span class="ex-j-badge ex-j-loss">⚠️ مرز ابطال لمس شد</span>' if inv_hit else '<span class="ex-j-badge ex-j-win">🛡️ مرز ابطال حفظ شد</span>'

        render_html(
            f"""
            <div class="ex-hero" style="margin-top:10px">
              <div class="qt-flex">
                <div class="qt-inline" style="flex-wrap:wrap">
                  <span class="xb" style="font-size:15.5px;color:{meta['color']}">نتیجه آزمون {meta['short']} — مبنا: {sim['anchor_jalali']} تا {sim['actual_end_jalali']}</span>
                </div>
                <div class="qt-inline" style="flex-wrap:wrap">{dir_badge} {q_badge} {inv_badge}</div>
              </div>

              <div class="ex-decision-grid">
                <div class="ex-metric-tile">
                  <div class="ex-metric-lbl">پیش‌بینی مدل در آن روز</div>
                  <div class="ex-metric-val">{proj['bias']}</div>
                  <div class="ex-metric-sub">احتمال صعود: <b class="num">{fmt_dec(sim['p_up_final']*100, 1)}٪</b> · امید ریاضی: <b class="num">{fmt_pct(proj['expected_ret_10d_pct'], 2)}</b></div>
                </div>
                <div class="ex-metric-tile">
                  <div class="ex-metric-lbl">واقعیت واقعی ۱۰ روز بعد</div>
                  <div class="ex-metric-val num {'up' if sim['actual_ret_pct'] >= 0 else 'dn'}">{fmt_pct(sim['actual_ret_pct'], 2)}</div>
                  <div class="ex-metric-sub">از <span class="num">${fmt_dec(sim['anchor_price'], dec)}</span> به <b class="num">${fmt_dec(sim['actual_end_price'], dec)}</b></div>
                </div>
                <div class="ex-metric-tile">
                  <div class="ex-metric-lbl">بازه پیش‌بینی‌شده (q10..q90)</div>
                  <div class="ex-metric-val num" style="font-size:14px">${fmt_dec(proj['q10_price'], dec)} – ${fmt_dec(proj['q90_price'], dec)}</div>
                  <div class="ex-metric-sub">رژیم آن روز: {sim['technical_regime']['label']}</div>
                </div>
                <div class="ex-metric-tile ex-metric-tile-warn">
                  <div class="ex-metric-lbl dn">مرز ابطال در آن روز</div>
                  <div class="ex-metric-val dn num">${fmt_dec(proj['levels']['invalidation'], dec)}</div>
                  <div class="ex-metric-sub">وضعیت در طول ۱۰ روز: <b>{"شکسته شد" if inv_hit else "حفظ شد"}</b></div>
                </div>
              </div>
            </div>
            """
        )

        st.plotly_chart(
            chart_time_machine_verification(sim),
            use_container_width=True,
            config={"displayModeBar": False},
        )


# ==============================================================================
# 8. نقطه ورود اصلی اپلیکیشن
# ==============================================================================
def main() -> None:
    with st.spinner("دریافت قیمت‌های واقعی جهانی و آماده‌سازی تحلیل..."):
        master_data = load_master_dataset()

    if all(master_data["ohlcv"][m].empty for m in METAL_KEYS):
        st.error("اتصال به منابع داده جهانی برقرار نشد. لطفاً دکمه بروزرسانی قیمت را بزنید.")
        return

    quotes = fetch_live_quotes(master_data)

    # کش دو مرحله‌ای: آموزش مدل فقط روزانه (ttl=43200 ثانیه، مستقل از نرخ لحظه‌ای)
    daily_cache_key = build_daily_cache_key(master_data)
    with st.spinner("محاسبه مدل پیش‌بینی و تطبیق دوره‌های تاریخی..."):
        cores = run_daily_core_bundle(daily_cache_key, master_data)

    evals = {
        m: attach_live_quote_projection(cores[m], master_data, quotes)
        for m in METAL_KEYS
    }
    for m in METAL_KEYS:
        if "model" in evals[m] and "projection" in evals[m]:
            evals[m]["supervisor"] = evaluate_meta_supervisor(evals[m], master_data)

    # اجرای موتور تصمیم‌یار و دریافت تقویم ۱۴ روزه کلان
    decisions_bundle = evaluate_today_decisions(evals, master_data, quotes)
    upcoming_events = get_upcoming_macro_events_14d(decisions_bundle, evals, master_data)

    # ثبت خودکار ژورنال زنده برای هر ۳ فلز (یک بار در روز/کلید بدون ایجاد کندی)
    auto_log_daily_journal(evals, decisions_bundle, daily_cache_key)

    dt_lbl, is_pro = render_top_section(
        master_data, quotes, evals, decisions_bundle, upcoming_events
    )

    tab_main, tab_iran, tab_tm, tab_audit = st.tabs(
        [
            "📊 تحلیل و پیش‌بینی",
            "🇮🇷 بازار ایران و حباب",
            "🕰️ آزمون تاریخی (هر تاریخ)",
            "🔬 دقت، ناظر و ژورنال",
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
        sel_key = m_map[choice]
        if is_pro:
            render_pro_forecast_tab(evals[sel_key])
        else:
            dec_obj = decisions_bundle["by_metal"].get(sel_key)
            if dec_obj is None:
                st.error(evals[sel_key].get("error", "اطلاعات این فلز در دسترس نیست."))
            else:
                render_simple_forecast_tab(evals[sel_key], dec_obj)

    with tab_iran:
        render_iran_market_tab(master_data, quotes, evals)

    with tab_tm:
        render_time_machine_tab(master_data)

    with tab_audit:
        render_audit_tab(master_data, quotes, evals)

    # دانلود آرشیو روزانه در پایین صفحه
    render_html("<div style='height:12px'></div>")
    md_report, csv_report, iso_date = build_daily_snapshot_exports(
        master_data, quotes, evals, decisions_bundle, dt_lbl
    )
    with st.expander("📦 دانلود گزارش خلاصه امروز (آرشیو پیش‌بینی ۲ هفته‌ای)", expanded=False):
        c_dl1, c_dl2 = st.columns(2)
        with c_dl1:
            st.download_button(
                label="📄 دانلود گزارش متنی (Markdown)",
                data=md_report.encode("utf-8"),
                file_name=f"metalspro_v11_snapshot_{iso_date}.md",
                mime="text/markdown; charset=utf-8",
                use_container_width=True,
            )
        with c_dl2:
            st.download_button(
                label="📊 دانلود جدول اکسل (CSV)",
                data=csv_report,
                file_name=f"metalspro_v11_snapshot_{iso_date}.csv",
                mime="text/csv; charset=utf-8",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
