# -*- coding: utf-8 -*-
# Release: MetalsPro Quant v11.0 — Meta-Supervisor & Volume Guard
"""
meta_supervisor.py
هوش ناظر ارشد (Chief Risk Officer الگوریتمی) و محافظ نقدینگی/حجم (Volume Guard) برای MetalsPro Quant v11.0:
۱. ممیزی اعتماد تجربی Walk-Forward بر اساس رژیم فعلی بازار (از جدول مرجع پیش‌محاسبه‌شده بدون تاخیر)
۲. کشف فرسایش اخیر مدل (Model Drift در ۲۰ دوره اخیر در برابر کل تاریخچه)
۳. مدارشکن افت سرمایه انباشته (Cumulative Drawdown Circuit Breaker)
۴. سنجش واگرایی درونی موتورها (لجستیک، GBDT، میانه چندکی، الگوهای ۱۴۰۰ و فصلی ۱۵ ساله)
۵. محافظ حجم و نقدینگی (Volume Guard) + شاخص دستکاری بازار (MMI Alert Veto)
۶. ممیزی سلامت داده‌های آنلاین و ریسک تقویمی کلان
خروجی مستقیم: درصد اعتماد واقعی (۰ تا ۱۰۰٪)، ضریب تعدیل سرمایه (1.0x / 0.5x / 0.25x / 0.0x) و حکم اجرایی شفاف
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def evaluate_meta_supervisor(
    res: Dict[str, Any],
    master_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    ارزیابی مستقل و سخت‌گیرانه اعتبار عملیاتی پیشنهاد یک فلز از quant_engine v11.
    """
    if not isinstance(res, dict) or "model" not in res or "projection" not in res:
        return {
            "trust_score_pct": 0.0,
            "empirical_confidence_pct": 50.0,
            "regime_confidence_pct": 50.0,
            "trust_tier": "halt",
            "trust_label_fa": "🔴 توقف — داده ناکافی",
            "badge_color": "#ef4444",
            "capital_multiplier": 0.0,
            "action_directive_fa": "توقف کامل — داده معتبر برای ممیزی موجود نیست",
            "circuit_breaker_active": True,
            "circuit_breaker_reasons": ["خروجی موتور کمی در دسترس نیست"],
            "volume_guard_status": "blocked",
            "volume_guard_fa": "نامشخص / مسدود",
            "axes": [],
            "deductions_fa": ["داده کافی برای ارزیابی موجود نیست."],
        }

    metal = str(res.get("m", "xau"))
    mdl = res["model"]
    proj = res["projection"]
    tech_reg = res.get("technical_regime") or {}
    tech_code = str(tech_reg.get("code", "ranging"))
    lookup = res.get("wf_confidence_lookup") or {}
    fund_ov = res.get("fundamental_overlay") or {}
    mmi = fund_ov.get("mmi") or {}
    mmi_comps = mmi.get("components") or {}

    overall_wf = lookup.get("overall") or {}
    recent_20 = lookup.get("recent_20") or {}
    by_reg = lookup.get("by_tech_regime") or {}
    cur_reg_stat = by_reg.get(tech_code) or {}

    overall_emp_conf = float(overall_wf.get("empirical_confidence_pct", float(mdl.get("hit_rate", 0.5)) * 100.0))
    overall_n = int(overall_wf.get("n", mdl.get("n_audit", 0)))
    reg_n = int(cur_reg_stat.get("n", 0))
    reg_emp_conf = float(cur_reg_stat.get("empirical_confidence_pct", overall_emp_conf))

    # اعتماد پایه از جدول مرجع Walk-Forward واقعی (وزن‌دهی به رژیم فعلی در صورت کافی بودن نمونه)
    if reg_n >= 10:
        blended_emp_conf = 0.60 * reg_emp_conf + 0.40 * overall_emp_conf
    elif reg_n >= 5:
        blended_emp_conf = 0.35 * reg_emp_conf + 0.65 * overall_emp_conf
    else:
        blended_emp_conf = overall_emp_conf

    brier_score = float(mdl.get("brier_score", 0.25))
    brier_skill = float(mdl.get("brier_skill", 0.0))
    profit_factor = float(mdl.get("profit_factor", 0.0))

    # =========================================================================
    # محور ۱: امتیاز پایه اعتماد تجربی Walk-Forward (حداکثر ۴۰ امتیاز از ۱۰۰)
    # =========================================================================
    # تبدیل دقت تجربی واقعی (۴۵٪ تا ۷۰٪) و مهارت Brier به امتیاز پایه
    hit_pts = _clamp((blended_emp_conf - 45.0) / 22.0, 0.0, 1.0) * 24.0
    skill_pts = _clamp((brier_skill + 0.02) / 0.12, 0.0, 1.0) * 16.0
    score_axis1 = hit_pts + skill_pts

    ax1_status = "pass" if (brier_score < 0.25 and brier_skill > 0.0 and blended_emp_conf >= 53.0) else (
        "warn" if blended_emp_conf >= 49.0 else "fail"
    )
    ax1_detail = (
        f"اعتماد تجربی رژیم فعلی: {reg_emp_conf:.1f}٪ ({reg_n} دوره) · کل تاریخچه: {overall_emp_conf:.1f}٪ ({overall_n} دوره)"
        if reg_n > 0
        else f"اعتماد تجربی کل تاریخچه: {overall_emp_conf:.1f}٪ ({overall_n} دوره واقعی)"
    )

    # =========================================================================
    # محور ۲: ممیزی فرسایش اخیر مدل — Model Drift (حداکثر ۱۵ امتیاز)
    # =========================================================================
    rec_brier = float(recent_20.get("brier_score", brier_score))
    rec_hit = float(recent_20.get("hit_rate_pct", overall_emp_conf))
    drift_delta = float(recent_20.get("drift_delta_brier", 0.0))

    deductions: List[str] = []
    circuit_reasons: List[str] = []

    if rec_brier <= 0.245 and drift_delta <= 0.015:
        score_axis2 = 15.0
        ax2_status = "pass"
        ax2_detail = f"پایدار در ۲۰ دوره اخیر (نرخ اصابت {rec_hit:.0f}٪ · Brier={rec_brier:.3f})"
    elif rec_brier <= 0.260 and drift_delta <= 0.030:
        score_axis2 = 8.5
        ax2_status = "warn"
        ax2_detail = f"افت نسبی اخیر (اصابت ۲۰ دوره: {rec_hit:.0f}٪ · تغییر خطا {drift_delta:+.3f})"
        deductions.append(f"کسر امتیاز به‌دلیل افت نسبی دقت در ۲۰ دوره اخیر (Brier اخیر {rec_brier:.3f})")
    else:
        score_axis2 = 2.0
        ax2_status = "fail"
        ax2_detail = f"فرسایش شدید مدل در ۲۰ دوره اخیر (اصابت {rec_hit:.0f}٪ · Brier={rec_brier:.3f})"
        deductions.append(f"هشدار فرسایش مدل: خطای ۲۰ دوره اخیر به {rec_brier:.3f} افزایش یافته است")
        if rec_brier >= 0.275 and overall_n >= 30:
            circuit_reasons.append("فرسایش حاد دقت مدل در ۲۰ دوره اخیر (Brier ≥ 0.275)")

    # =========================================================================
    # محور ۳: مدارشکن افت سرمایه انباشته — Drawdown Guard (حداکثر ۱۰ امتیاز)
    # =========================================================================
    cur_dd = float(lookup.get("current_drawdown_pct", 0.0))
    max_dd = float(mdl.get("max_drawdown_pct", 0.0))

    if cur_dd >= -8.0 and max_dd >= -18.0:
        score_axis3 = 10.0
        ax3_status = "pass"
        ax3_detail = f"افت سرمایه کنترل‌شده (فعلی {cur_dd:.1f}٪ · بیشینه {max_dd:.1f}٪)"
    elif cur_dd >= -15.0 and max_dd >= -28.0:
        score_axis3 = 5.5
        ax3_status = "warn"
        ax3_detail = f"افت سرمایه متوسط (فعلی {cur_dd:.1f}٪ · بیشینه {max_dd:.1f}٪)"
        deductions.append(f"افت سرمایه استراتژی در بازه احتیاط قرار دارد ({cur_dd:.1f}٪)")
    else:
        score_axis3 = 0.0
        ax3_status = "fail"
        ax3_detail = f"مدارشکن افت سرمایه فعال شد (افت فعلی {cur_dd:.1f}٪ · بیشینه {max_dd:.1f}٪)"
        deductions.append(f"مدارشکن افت سرمایه انباشته فعال شد ({cur_dd:.1f}٪)")
        circuit_reasons.append(f"افت سرمایه انباشته بیش از حد مجاز ({cur_dd:.1f}٪)")

    # =========================================================================
    # محور ۴: همگرایی درونی موتورها — Epistemic Consensus (حداکثر ۱۵ امتیاز)
    # =========================================================================
    p_log = float(mdl.get("p_up_logistic", mdl.get("p_up_live", 0.5)))
    p_gbdt = float(mdl.get("p_up_gbdt", mdl.get("p_up_live", 0.5)))
    p_an = float((res.get("analogs") or {}).get("kernel_prob_up", 0.5))
    p_seas = float((res.get("seasonality") or {}).get("smoothed_prob", 0.5))
    q50 = float(mdl.get("q50_ret_pct", 0.0))
    p_q50_proxy = 0.60 if q50 > 0.35 else (0.40 if q50 < -0.35 else 0.50)

    engine_probs = np.array([p_log, p_gbdt, p_an, p_seas, p_q50_proxy], dtype=float)
    disagreement_std = float(np.std(engine_probs))
    core_ml_gap = abs(p_log - p_gbdt)

    if disagreement_std <= 0.065 and core_ml_gap <= 0.12:
        score_axis4 = 15.0
        ax4_status = "pass"
        ax4_detail = f"هم‌رایی بالای موتورهای درونی (اختلاف لجستیک و درختی فقط {core_ml_gap*100:.1f}٪)"
    elif disagreement_std <= 0.115 and core_ml_gap <= 0.20:
        score_axis4 = 8.5
        ax4_status = "warn"
        ax4_detail = f"اختلاف‌نظر متوسط بین لایه‌ها (انحراف {disagreement_std*100:.1f}٪)"
        deductions.append(f"اختلاف‌نظر بین مدل خطی و درختی ({core_ml_gap*100:.0f}٪)")
    else:
        score_axis4 = 3.0
        ax4_status = "fail"
        ax4_detail = f"واگرایی شدید میان موتورها (اختلاف خطی/درختی {core_ml_gap*100:.1f}٪)"
        deductions.append("عدم‌قطعیت درونی بالا: موتورهای خطی، درختی و الگوها هم‌جهت نیستند")

    # =========================================================================
    # محور ۵: محافظ حجم، نقدینگی و شاخص دستکاری — Volume Guard + MMI (حداکثر ۱۲ امتیاز)
    # =========================================================================
    mmi_score = float(mmi.get("mmi_score", 25.0))
    mmi_regime = str(mmi.get("regime", "normal"))
    vol_ratio = float(mmi_comps.get("vol_ratio_20d", 1.0))

    if mmi_regime == "alert" or vol_ratio < 0.40:
        score_axis5 = 0.0
        vol_guard_status = "blocked"
        vol_guard_fa = "🔴 مسدود (نقدینگی پایین یا هشدار دستکاری MMI)"
        ax5_status = "fail"
        ax5_detail = f"MMI={mmi_score:.0f}/100 · نسبت حجم={vol_ratio:.2f}x میانگین ۲۰ روزه"
        deductions.append(f"محافظ حجم/دستکاری هشدار داد (MMI={mmi_score:.0f} · حجم={vol_ratio:.2f}x)")
        if mmi_score >= 75.0 or vol_ratio < 0.35:
            circuit_reasons.append(f"رژیم هشدار دستکاری/نقدینگی بحرانی (MMI={mmi_score:.0f} · حجم {vol_ratio:.2f}x)")
    elif mmi_regime == "elevated" or vol_ratio < 0.65:
        score_axis5 = 6.0
        vol_guard_status = "caution"
        vol_guard_fa = "🟡 احتیاط (نویز رسانه‌ای یا کاهش نسبی حجم)"
        ax5_status = "warn"
        ax5_detail = f"MMI={mmi_score:.0f}/100 · نسبت حجم={vol_ratio:.2f}x (کاهش حجم پیشنهادی)"
        deductions.append(f"سطح نویز یا ضعف حجم معاملات ({vol_ratio:.2f}x) موجب کاهش امتیاز شد")
    else:
        score_axis5 = 12.0
        vol_guard_status = "ok"
        vol_guard_fa = "🟢 سالم (نقدینگی کافی و بدون نشانه دستکاری)"
        ax5_status = "pass"
        ax5_detail = f"MMI={mmi_score:.0f}/100 · نسبت حجم={vol_ratio:.2f}x میانگین"

    # =========================================================================
    # محور ۶: سلامت داده، فاندامنتال و ریسک تقویمی (حداکثر ۸ امتیاز)
    # =========================================================================
    sources = (master_data or {}).get("sources") or {}
    offline_keys = [k for k, v in sources.items() if "کش آفلاین" in str(v)]
    failed_keys = [k for k, v in sources.items() if str(v) == "ناموفق"]
    ev_level = str((proj.get("macro_events") or {}).get("event_risk_level", "low")).lower()
    fund_contradict = bool(fund_ov.get("short_term_contradicts_macro", False))

    score_axis6 = 8.0
    issues_6: List[str] = []
    if metal in failed_keys:
        score_axis6 = 0.0
        circuit_reasons.append("منبع داده اصلی این فلز قطع است")
        issues_6.append("قطعی منبع اصلی")
    if offline_keys:
        score_axis6 -= 3.0
        issues_6.append(f"کش آفلاین در {len(offline_keys)} سری")
        deductions.append("بخشی از داده‌ها از کش آفلاین SQLite بارگذاری شده است")
    if ev_level == "high":
        score_axis6 -= 2.5
        issues_6.append("خبر کلان مهم پیشِ‌رو (FOMC/CPI)")
        deductions.append("رویداد کلان سطح بالا در ۱۴ روز آینده احتمال نوسان ناگهانی را بالا می‌برد")
    if fund_contradict:
        score_axis6 -= 2.0
        issues_6.append("تضاد کوتاه‌مدت با فاندامنتال")
        deductions.append("فیلتر جذب شوک: حرکت اخیر با داده‌های سخت اقتصاد کلان هم‌خوان نیست")

    score_axis6 = _clamp(score_axis6, 0.0, 8.0)
    ax6_status = "pass" if score_axis6 >= 6.0 else ("warn" if score_axis6 >= 3.0 else "fail")
    ax6_detail = "داده آنلاین سالم و بدون هشدار حاد تقویمی" if not issues_6 else " · ".join(issues_6)

    # =========================================================================
    # جمع‌بندی نهایی درصد اعتماد ناظر + ضریب تعدیل سرمایه (Capital Throttle)
    # =========================================================================
    raw_trust = score_axis1 + score_axis2 + score_axis3 + score_axis4 + score_axis5 + score_axis6
    # اگر کل سیستم آزمون برون‌نمونه‌ای ضعیف دارد (Brier >= 0.25)، سقف اعتماد را روی ۵۴٪ قفل می‌کنیم
    if brier_score >= 0.2500 or brier_skill <= 0.0:
        raw_trust = min(raw_trust, 54.0)
        deductions.append("سقف اعتماد به‌دلیل قرار داشتن خطای Brier در مرز شانس محدود شد")
    if tech_code == "shock":
        raw_trust = min(raw_trust, 62.0)
        deductions.append("بازار در رژیم شوک نوسانی است؛ سقف ضریب سرمایه محدود شد")

    trust_score = round(_clamp(raw_trust, 0.0, 100.0), 1)
    cb_active = len(circuit_reasons) > 0

    if cb_active or trust_score < 40.0:
        trust_tier = "halt"
        trust_label_fa = "🔴 مدارشکن فعال / غیرقابل اتکا"
        badge_color = "#ef4444"
        capital_mult = 0.0
        directive_fa = "توقف کامل ورود جدید (0.0x) — حفظ نقدینگی و پایش حد ابطال"
    elif trust_score >= 75.0 and vol_guard_status == "ok":
        trust_tier = "high"
        trust_label_fa = "🟢 قابل اتکا (عملیاتی)"
        badge_color = "#10b981"
        capital_mult = 1.0
        directive_fa = "تأیید ناظر برای اجرای کامل حجم محاسبه‌شده (1.0x) با رعایت مرز ابطال"
    elif trust_score >= 55.0:
        trust_tier = "moderate"
        trust_label_fa = "🟡 اعتماد متوسط (محتاطانه)"
        badge_color = "#f59e0b"
        capital_mult = 0.5
        directive_fa = "اجرای محتاطانه با نصف حجم استاندارد (0.5x) به‌دلیل ریسک‌های شناسایی‌شده"
    else:
        trust_tier = "low"
        trust_label_fa = "🟠 اعتماد ضعیف (صرفاً پایش)"
        badge_color = "#fb923c"
        capital_mult = 0.25
        directive_fa = "ورود صرفاً محدود (0.25x) یا صبر تا بهبود همگرایی و کاهش نویز"

    axes = [
        {"title": "اعتماد تجربی Walk-Forward", "status": ax1_status, "score": round(score_axis1, 1), "max": 40, "detail_fa": ax1_detail},
        {"title": "پایداری اخیر (Model Drift)", "status": ax2_status, "score": round(score_axis2, 1), "max": 15, "detail_fa": ax2_detail},
        {"title": "کنترل افت سرمایه (Drawdown)", "status": ax3_status, "score": round(score_axis3, 1), "max": 10, "detail_fa": ax3_detail},
        {"title": "هم‌رایی موتورهای درونی", "status": ax4_status, "score": round(score_axis4, 1), "max": 15, "detail_fa": ax4_detail},
        {"title": "محافظ حجم و دستکاری (MMI)", "status": ax5_status, "score": round(score_axis5, 1), "max": 12, "detail_fa": ax5_detail},
        {"title": "سلامت داده، فاندامنتال و خبر", "status": ax6_status, "score": round(score_axis6, 1), "max": 8, "detail_fa": ax6_detail},
    ]

    return {
        "trust_score_pct": trust_score,
        "empirical_confidence_pct": round(blended_emp_conf, 1),
        "regime_confidence_pct": round(reg_emp_conf, 1),
        "overall_confidence_pct": round(overall_emp_conf, 1),
        "regime_samples": reg_n,
        "overall_samples": overall_n,
        "trust_tier": trust_tier,
        "trust_label_fa": trust_label_fa,
        "badge_color": badge_color,
        "capital_multiplier": capital_mult,
        "action_directive_fa": directive_fa,
        "circuit_breaker_active": cb_active,
        "circuit_breaker_reasons": circuit_reasons,
        "volume_guard_status": vol_guard_status,
        "volume_guard_fa": vol_guard_fa,
        "axes": axes,
        "deductions_fa": deductions,
    }
