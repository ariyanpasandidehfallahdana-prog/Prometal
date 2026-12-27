# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v11.0 — Fundamental, Political Noise & MMI Guard
"""
fundamental_news_guard.py
لایه تحلیل فاندامنتال کمی، فیلتر اخبار سیاسی/هیجانی و شاخص دستکاری بازار (MMI) برای MetalsPro Quant v11.0:
1. دریافت غیرمسدودکننده اخبار کلان و کالایی از منابع معتبر (Federal Reserve RSS & Yahoo Finance RSS) با کش ۱۵ دقیقه‌ای
2. رتبه‌بندی منابع (Source Weighting): تفکیک داده‌های سخت اقتصادی و سیاست پولی (وزن ۱.۰) از اظهارنظرهای هیجانی/سیاسی (وزن ۰.۲)
3. شاخص دستکاری و نویز بازار (Market Manipulation Index — MMI از ۰ تا ۱۰۰) بر مبنای ریزساختار کندل، واگرایی حجم، شوک VIX و موج اخبار هیجانی
4. فیلتر جذب شوک موقت (Transitory Noise Filter / Dampening Factor): تضعیف حرکات هیجانیِ بدون تأیید نرخ بهره واقعی و جریان نقدینگی
5. تلفیق ریاضی فاندامنتال با احتمال تکنیکال/کمی (Inference & Fusion) به‌صورت کران‌دار و قابل ممیزی
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ==============================================================================
# 1. کلیدواژه‌های تخصصی اقتصاد کلان (سخت) در برابر نویز سیاسی/هیجانی (نرم)
# ==============================================================================
HARD_MACRO_KEYWORDS: Tuple[str, ...] = (
    "federal reserve", "fomc", "powell", "rate cut", "rate hike", "interest rate",
    "cpi", "inflation", "pce", "nonfarm", "payroll", "unemployment", "gdp",
    "treasury", "real yield", "tips", "pmi", "ism", "pboc", "stimulus",
    "central bank", "reserve", "etf inflow", "etf outflow", "lme", "comex",
    "inventory", "mine supply", "deficit", "surplus", "monetary policy",
    "quantitative", "yield curve", "recession", "industrial output",
)

POLITICAL_NOISE_KEYWORDS: Tuple[str, ...] = (
    "trump", "biden", "white house", "tweet", "social media", "slams", "blasts",
    "threatens", "warns", "rumor", "speculation", "panic", "chaos", "crash",
    "skyrocket", "explodes", "plunges", "frenzy", "shock", "tariff threat",
    "sanction threat", "election", "rhetoric", "headline", "viral", "hype",
    "fears", "jitters", "sparks", "soars on", "tumbles on",
)

BULLISH_METALS_TOKENS: Tuple[str, ...] = (
    "rate cut", "dovish", "easing", "stimulus", "inflow", "central bank buy",
    "safe haven", "geopolitical", "deficit", "supply crunch", "weaker dollar",
    "inflation rises", "sticky inflation", "real yield falls", "china stimulus",
)

BEARISH_METALS_TOKENS: Tuple[str, ...] = (
    "rate hike", "hawkish", "tightening", "outflow", "stronger dollar",
    "dollar surges", "real yield rises", "surplus", "demand slump",
    "china slowdown", "cooling inflation", "higher for longer",
)

RSS_FEEDS_BY_METAL: Dict[str, List[Tuple[str, str, float]]] = {
    "xau": [
        ("https://www.federalreserve.gov/feeds/press_monetary.xml", "Federal Reserve", 1.0),
        ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US", "Yahoo Finance (Gold)", 0.75),
        ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=DX-Y.NYB&region=US&lang=en-US", "Yahoo Finance (DXY)", 0.80),
    ],
    "xag": [
        ("https://www.federalreserve.gov/feeds/press_monetary.xml", "Federal Reserve", 1.0),
        ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=SI=F&region=US&lang=en-US", "Yahoo Finance (Silver)", 0.75),
        ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US", "Yahoo Finance (Gold)", 0.70),
    ],
    "cu": [
        ("https://www.federalreserve.gov/feeds/press_monetary.xml", "Federal Reserve", 1.0),
        ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=HG=F&region=US&lang=en-US", "Yahoo Finance (Copper)", 0.80),
        ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=CNY=X&region=US&lang=en-US", "Yahoo Finance (CNY/China)", 0.75),
    ],
}


def _fetch_single_rss(url: str, source_name: str, base_weight: float, timeout: float = 3.5) -> List[Dict[str, Any]]:
    """دریافت ایمن و غیرمسدودکننده یک فید RSS با XML استاندارد پایتون."""
    items: List[Dict[str, Any]] = []
    try:
        r = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (MetalsProQuant/11.0)"},
        )
        if not r.ok or not r.text:
            return items
        root = ET.fromstring(r.content)
        for node in root.findall(".//item")[:8]:
            title = (node.findtext("title") or "").strip()
            pub = (node.findtext("pubDate") or "").strip()
            link = (node.findtext("link") or "").strip()
            if not title:
                continue
            items.append(
                {
                    "title": title,
                    "pub_date": pub,
                    "link": link,
                    "source": source_name,
                    "base_weight": float(base_weight),
                }
            )
    except Exception:
        pass
    return items


@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_macro_news(metal: str) -> Dict[str, Any]:
    """
    دریافت موازی و کش‌شده اخبار مرجع برای یک فلز و دسته‌بندی آن‌ها به:
    - Hard Macro / Policy (وزن بالا)
    - Political / Emotional Noise (وزن کم + افزایش شاخص نویز رسانه‌ای)
    در صورت آفلاین بودن یا محدودیت شبکه، بدون خطا خروجی خنثی برمی‌گرداند.
    """
    feeds = RSS_FEEDS_BY_METAL.get(metal, RSS_FEEDS_BY_METAL["xau"])
    raw_items: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=len(feeds)) as ex:
        futs = [ex.submit(_fetch_single_rss, u, s, w) for (u, s, w) in feeds]
        for fut in as_completed(futs):
            try:
                raw_items.extend(fut.result())
            except Exception:
                pass

    # حذف تیترهای تکراری
    seen = set()
    classified: List[Dict[str, Any]] = []
    hard_cnt = 0
    noise_cnt = 0
    weighted_tone_num = 0.0
    weighted_tone_den = 0.0

    for it in raw_items:
        key = it["title"].lower()
        if key in seen:
            continue
        seen.add(key)

        is_hard = any(k in key for k in HARD_MACRO_KEYWORDS) or ("federal reserve" in it["source"].lower())
        is_noise = any(k in key for k in POLITICAL_NOISE_KEYWORDS)

        if is_hard and not is_noise:
            category = "hard_macro"
            cat_fa = "داده سخت / سیاست پولی"
            eff_weight = float(it["base_weight"])
            hard_cnt += 1
        elif is_noise:
            category = "political_noise"
            cat_fa = "نویز سیاسی / هیجانی"
            eff_weight = 0.20  # رتبه‌بندی منابع: اظهارنظر هیجانی وزن بسیار پایین می‌گیرد
            noise_cnt += 1
        else:
            category = "market_flow"
            cat_fa = "جریان بازار"
            eff_weight = float(it["base_weight"]) * 0.60

        bull_hits = sum(1 for tok in BULLISH_METALS_TOKENS if tok in key)
        bear_hits = sum(1 for tok in BEARISH_METALS_TOKENS if tok in key)
        raw_tone = float(np.clip((bull_hits - bear_hits) * 0.5, -1.0, 1.0))

        # فقط اخبار غیرنویز روی جهت فاندامنتال اثر معنی‌دار می‌گذارند
        if category != "political_noise":
            weighted_tone_num += raw_tone * eff_weight
            weighted_tone_den += eff_weight

        classified.append(
            {
                "title": it["title"],
                "source": it["source"],
                "pub_date": it["pub_date"],
                "link": it["link"],
                "category": category,
                "category_fa": cat_fa,
                "weight": round(eff_weight, 2),
                "tone": round(raw_tone, 2),
            }
        )

    total = len(classified)
    noise_ratio = (noise_cnt / float(total)) if total > 0 else 0.0
    news_tone = (weighted_tone_num / weighted_tone_den) if weighted_tone_den > 1e-6 else 0.0

    return {
        "feed_live": total > 0,
        "total_headlines": total,
        "hard_macro_count": hard_cnt,
        "political_noise_count": noise_cnt,
        "noise_ratio": round(float(noise_ratio), 3),
        "weighted_news_tone": round(float(np.clip(news_tone, -1.0, 1.0)), 3),
        "headlines": classified[:10],
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


# ==============================================================================
# 2. شاخص دستکاری و نویز بازار (Market Manipulation Index — MMI 0..100)
# ==============================================================================
def compute_market_manipulation_index(
    ind_df: pd.DataFrame,
    vix_z: float = 0.0,
    news_noise_ratio: float = 0.0,
    political_noise_count: int = 0,
) -> Dict[str, Any]:
    """
    محاسبه شاخص دستکاری و هیجان مصنوعی بازار (MMI در بازه ۰ تا ۱۰۰) بر پایه داده‌های واقعی OHLCV و خبر:
    1. نسبت سایه به بدنه در کندل‌های ۳ روز اخیر (شناسایی شکار حد ضرر / Stop-Hunt & Rejection)
    2. انبساط ناگهانی دامنه روزانه نسبت به ATR(14) (شوک خبری/دستکاری)
    3. واگرایی قیمت و حجم (حرکت قیمتی بزرگ با حجم کم یا جهش حجمی با بازگشت سریع)
    4. فشار ترس بازار (VIX Z-Score)
    5. شدت اخبار سیاسی/هیجانی (از RSS زنده در صورت اتصال)
    """
    if ind_df is None or ind_df.empty or len(ind_df) < 15:
        return {
            "mmi_score": 25.0,
            "regime": "normal",
            "regime_label_fa": "عادی (جریان سالم بازار)",
            "badge_color": "#10b981",
            "components": {},
            "summary_fa": "داده ریزساختار کافی نیست؛ شاخص در وضعیت عادی فرض شده است.",
        }

    tail3 = ind_df.iloc[-3:]
    highs = tail3["High"].astype(float).values
    lows = tail3["Low"].astype(float).values
    opens = tail3["Open"].astype(float).values
    closes = tail3["Close"].astype(float).values

    atr14 = float(ind_df["atr14"].dropna().iloc[-1]) if "atr14" in ind_df.columns and ind_df["atr14"].notna().any() else float(np.mean(highs - lows))
    atr14 = max(atr14, 1e-6)

    ranges = np.maximum(highs - lows, 1e-9)
    bodies = np.abs(closes - opens)
    wick_ratios = np.clip((ranges - bodies) / ranges, 0.0, 1.0)
    avg_wick_ratio = float(np.mean(wick_ratios))

    max_range_atr = float(np.max(ranges) / atr14)
    # امتیاز شکار حدضرر / سایه بلند (۰ تا ۳۰)
    wick_score = float(np.clip((avg_wick_ratio - 0.35) / 0.50, 0.0, 1.0) * 30.0)
    # امتیاز انبساط غیرعادی دامنه کندل (۰ تا ۲۵)
    range_spike_score = float(np.clip((max_range_atr - 1.25) / 1.50, 0.0, 1.0) * 25.0)

    # امتیاز واگرایی قیمت و حجم (۰ تا ۲۰)
    vol_div_score = 0.0
    vol_ratio_cur = 1.0
    if "Volume" in ind_df.columns:
        vols = pd.to_numeric(ind_df["Volume"], errors="coerce").fillna(0.0)
        med_vol20 = float(vols.iloc[-20:].median())
        last_vol = float(vols.iloc[-1])
        if med_vol20 > 10.0:
            vol_ratio_cur = last_vol / med_vol20
            ret_3d_abs = abs(float(closes[-1]) / max(float(ind_df["Close"].iloc[-4]), 1e-9) - 1.0)
            vol20 = float(ind_df["vol20"].dropna().iloc[-1]) if "vol20" in ind_df.columns and ind_df["vol20"].notna().any() else 0.012
            big_move = ret_3d_abs > (1.4 * vol20 * math.sqrt(3.0))
            if big_move and vol_ratio_cur < 0.65:
                # حرکت بزرگ با حجم ضعیف -> احتمال دستکاری/نقدینگی پایین بالا
                vol_div_score = 18.0
            elif vol_ratio_cur < 0.45:
                vol_div_score = 14.0
            elif vol_ratio_cur > 2.4 and avg_wick_ratio > 0.65:
                # اوج حجمی همراه با سایه بلند بازگشتی -> دام نقدینگی
                vol_div_score = 16.0

    # امتیاز استرس VIX (۰ تا ۱۵)
    vix_score = float(np.clip((float(vix_z) - 0.8) / 2.2, 0.0, 1.0) * 15.0)

    # امتیاز موج اخبار سیاسی/هیجانی (۰ تا ۱۰)
    news_score = float(np.clip(news_noise_ratio * 10.0 + min(political_noise_count, 3) * 1.2, 0.0, 10.0))

    mmi_score = float(np.clip(wick_score + range_spike_score + vol_div_score + vix_score + news_score, 0.0, 100.0))

    if mmi_score >= 70.0:
        regime = "alert"
        label_fa = "رژیم هشدار (احتمال بالای هیجان/دستکاری)"
        color = "#ef4444"
        summary_fa = (
            "نوسانات غیرعادی، سایه‌های بلند بازگشتی یا موج اخبار هیجانی فعال است؛ "
            "فیلتر جذب شوک فعال شده و ورود تهاجمی مسدود/محدود می‌شود."
        )
    elif mmi_score >= 45.0:
        regime = "elevated"
        label_fa = "نویز متوسط (نیاز به تأیید جریان نقدینگی)"
        color = "#f59e0b"
        summary_fa = (
            "بخشی از نوسانات اخیر ماهیت هیجانی/موقت دارد؛ "
            "سیستم با ضریب تضعیف (Dampening) مانع واکنش عجولانه به تیترها می‌شود."
        )
    else:
        regime = "normal"
        label_fa = "عادی (جریان سالم و واقعی بازار)"
        color = "#10b981"
        summary_fa = "ساختار کندل‌ها، حجم معاملات و فضای خبری نشانه‌ای از دستکاری حاد یا هیجان کاذب نشان نمی‌دهد."

    return {
        "mmi_score": round(mmi_score, 1),
        "regime": regime,
        "regime_label_fa": label_fa,
        "badge_color": color,
        "components": {
            "wick_exhaustion": round(wick_score, 1),
            "range_spike": round(range_spike_score, 1),
            "volume_divergence": round(vol_div_score, 1),
            "vix_stress": round(vix_score, 1),
            "headline_noise": round(news_score, 1),
            "avg_wick_ratio": round(avg_wick_ratio, 2),
            "max_range_atr": round(max_range_atr, 2),
            "vol_ratio_20d": round(vol_ratio_cur, 2),
        },
        "summary_fa": summary_fa,
    }


# ==============================================================================
# 3. فرمول‌های اقتصادی فاندامنتال + فیلتر جذب شوک موقت (Fusion Engine)
# ==============================================================================
def compute_fundamental_and_noise_overlay(
    metal: str,
    ind_df: pd.DataFrame,
    feature_snapshot: Dict[str, float],
    macro_regime: Dict[str, Any],
    p_up_ml: float,
    fetch_rss: bool = True,
) -> Dict[str, Any]:
    """
    محاسبه لایه فاندامنتال کمی (بر پایه فرمول‌های اقتصاد کلان)، فیلتر جذب شوک موقت
    و تلفیق کران‌دار آن با خروجی مدل یادگیری ماشین (p_up_ml).
    """
    fs = feature_snapshot or {}
    dxy_20d = float(fs.get("dxy_20d", 0.0))          # لگاریتم تغییر ۲۰ روزه دلار (~ -0.05..+0.05)
    tips_20d = float(fs.get("tips_20d", 0.0))        # تغییر ۲۰ روزه نرخ بهره واقعی (~ -0.5..+0.5)
    t10yie_20d = float(fs.get("t10yie_20d", 0.0))    # تغییر ۲۰ روزه تورم انتظاری
    yc_20d = float(fs.get("yc_20d", 0.0))            # تغییر ۲۰ روزه شیب منحنی بازده
    vix_z = float(fs.get("vix_z", 0.0))              # زداسکور ۶۰ روزه VIX
    etf_flow = float(fs.get("etf_flow_20d", 0.0))    # جریان پول واقعی ETF (-1..+1)
    intermarket = float(fs.get("intermarket", 0.0))  # GSR z-score برای طلا/نقره، Cu/Au برای مس
    usdcnh_20d = float(fs.get("usdcnh_20d", 0.0))    # رشد USDCNH = تضعیف یوان = فشار بر مس
    comex_lme = float(fs.get("comex_lme_spread", 0.0))

    # نرمال‌سازی متغیرهای سخت اقتصادی به بازه [-1, +1]
    s_tips = float(np.clip(-tips_20d / 0.30, -1.0, 1.0))      # افت بهره واقعی = مثبت برای فلزات
    s_dxy = float(np.clip(-dxy_20d / 0.035, -1.0, 1.0))       # تضعیف دلار = مثبت برای فلزات
    s_infl = float(np.clip(t10yie_20d / 0.25, -1.0, 1.0))     # رشد تورم انتظاری = مثبت برای طلا/کالا
    s_vix_safe = float(np.clip(vix_z / 2.5, -1.0, 1.0))       # رشد VIX = پناهگاه امن برای طلا
    s_flow = float(np.clip(etf_flow * 2.5, -1.0, 1.0))
    s_yc = float(np.clip(yc_20d / 0.30, -1.0, 1.0))           # شیب مثبت‌تر منحنی = رونق صنعتی

    if metal == "xau":
        # فرمول کلاسیک طلا: نرخ بهره واقعی (مهم‌ترین عامل)، دلار، تورم انتظاری، تقاضای امن VIX، جریان ETF
        hard_score = (
            0.34 * s_tips
            + 0.26 * s_dxy
            + 0.16 * s_infl
            + 0.12 * s_vix_safe
            + 0.12 * s_flow
        )
        drivers = [
            ("نرخ بهره واقعی آمریکا (TIPS)", s_tips),
            ("شاخص دلار جهانی (DXY)", s_dxy),
            ("تورم انتظاری ۱۰ ساله (T10YIE)", s_infl),
            ("جریان نقدینگی ETF طلا (GLD)", s_flow),
        ]
    elif metal == "xag":
        # فرمول نقره: ترکیب پولی (بهره واقعی و دلار) + ارزندگی نسبت طلا به نقره (GSR بالا = مثبت برای نقره) + جریان ETF
        s_gsr_val = float(np.clip(intermarket / 2.0, -1.0, 1.0))
        hard_score = (
            0.28 * s_tips
            + 0.24 * s_dxy
            + 0.18 * s_infl
            + 0.16 * s_gsr_val
            + 0.14 * s_flow
        )
        drivers = [
            ("نرخ بهره واقعی آمریکا (TIPS)", s_tips),
            ("شاخص دلار جهانی (DXY)", s_dxy),
            ("ارزندگی نسبت طلا به نقره (GSR)", s_gsr_val),
            ("جریان نقدینگی ETF نقره (SLV)", s_flow),
        ]
    else:
        # فرمول مس (دکتر مس): یوان چین (USDCNH)، دلار، نسبت مس/طلا (رونق صنعتی)، شیب منحنی بازده، شکاف COMEX-LME و جریان ETF
        s_cnh = float(np.clip(-usdcnh_20d / 0.025, -1.0, 1.0))
        s_cu_au = float(np.clip(intermarket / 0.08, -1.0, 1.0))
        s_spread = float(np.clip(comex_lme / 2.5, -1.0, 1.0))
        hard_score = (
            0.25 * s_cnh
            + 0.22 * s_dxy
            + 0.20 * s_cu_au
            + 0.13 * s_yc
            + 0.10 * s_spread
            + 0.10 * s_flow
        )
        drivers = [
            ("نرخ یوان چین (تقاضای فیزیکی)", s_cnh),
            ("شاخص دلار جهانی (DXY)", s_dxy),
            ("چرخه صنعتی (نسبت مس به طلا)", s_cu_au),
            ("جریان ETF مس و شکاف COMEX-LME", 0.5 * (s_flow + s_spread)),
        ]

    # دریافت اخبار زنده مرجع (در صورت فعال بودن)
    news_pack = fetch_live_macro_news(metal) if fetch_rss else {
        "feed_live": False,
        "total_headlines": 0,
        "hard_macro_count": 0,
        "political_noise_count": 0,
        "noise_ratio": 0.0,
        "weighted_news_tone": 0.0,
        "headlines": [],
        "fetched_at_utc": "آفلاین / آزمون تاریخی",
    }

    # ترکیب ۸۵٪ داده‌های سخت کلان + ۱۵٪ تیترهای غیرنویز (سیاست پولی و جریان بازار)
    if news_pack["feed_live"] and news_pack["hard_macro_count"] > 0:
        fund_score = float(np.clip(0.85 * hard_score + 0.15 * float(news_pack["weighted_news_tone"]), -1.0, 1.0))
    else:
        fund_score = float(np.clip(hard_score, -1.0, 1.0))

    # محاسبه شاخص دستکاری و نویز بازار (MMI)
    mmi = compute_market_manipulation_index(
        ind_df=ind_df,
        vix_z=vix_z,
        news_noise_ratio=float(news_pack.get("noise_ratio", 0.0)),
        political_noise_count=int(news_pack.get("political_noise_count", 0)),
    )

    # فیلتر جذب شوک موقت (Transitory Noise Filter / Dampening Factor):
    # بررسی اینکه آیا حرکت کوتاه‌مدت ۳ روزه با فاندامنتال سخت در تضاد است یا نه
    ret_3d = 0.0
    if ind_df is not None and len(ind_df) >= 4:
        ret_3d = (float(ind_df["Close"].iloc[-1]) / max(float(ind_df["Close"].iloc[-4]), 1e-9) - 1.0) * 100.0
    short_term_contradicts_macro = (ret_3d > 1.2 and fund_score < -0.20) or (ret_3d < -1.2 and fund_score > 0.20)

    dampening = 1.0
    noise_reasons: List[str] = []
    if mmi["regime"] == "alert":
        dampening *= 0.65
        noise_reasons.append(f"شاخص دستکاری/هیجان بازار بالا است (MMI={mmi['mmi_score']:.0f}/100)")
    elif mmi["regime"] == "elevated":
        dampening *= 0.82
        noise_reasons.append(f"سطح نویز بازار بالاتر از حد عادی است (MMI={mmi['mmi_score']:.0f}/100)")

    if short_term_contradicts_macro:
        dampening *= 0.85
        noise_reasons.append("حرکت ۳ روز اخیر با جهت داده‌های سخت اقتصاد کلان در تضاد است (احتمال شوک موقت)")

    if int(news_pack.get("political_noise_count", 0)) >= 2:
        dampening *= 0.92
        noise_reasons.append("تراکم تیترهای سیاسی/هیجانی در منابع خبری شناسایی شد")

    dampening = float(np.clip(dampening, 0.55, 1.0))

    # تلفیق ریاضی کران‌دار (حداکثر ±۵٪ تعدیل بنیادی + اعمال ضریب جذب شوک روی انحراف از ۵۰٪)
    fund_delta = float(np.clip(fund_score * 0.05, -0.05, 0.05))
    raw_fused = float(np.clip(p_up_ml + fund_delta, 0.05, 0.95))
    p_up_fused = float(np.clip(0.50 + (raw_fused - 0.50) * dampening, 0.05, 0.95))

    if fund_score >= 0.22:
        fund_bias_fa = "حمایتی / صعودی"
        fund_color = "#10b981"
    elif fund_score <= -0.22:
        fund_bias_fa = "فشاری / نزولی"
        fund_color = "#ef4444"
    else:
        fund_bias_fa = "متعادل / خنثی"
        fund_color = "#94a3b8"

    return {
        "fundamental_score": round(fund_score, 3),
        "hard_macro_score": round(hard_score, 3),
        "fundamental_bias_fa": fund_bias_fa,
        "fundamental_color": fund_color,
        "drivers": [{"name": n, "score": round(float(v), 2)} for (n, v) in drivers],
        "p_up_ml_raw": round(float(p_up_ml), 4),
        "fundamental_delta_pct": round(fund_delta * 100.0, 2),
        "dampening_factor": round(dampening, 3),
        "p_up_fused": round(p_up_fused, 4),
        "short_term_contradicts_macro": bool(short_term_contradicts_macro),
        "noise_reasons": noise_reasons,
        "mmi": mmi,
        "news": news_pack,
    }
