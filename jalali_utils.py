# -*- coding: utf-8 -*-
"""
jalali_utils.py
موتور دقیق تقویم جلالی (الگوریتم بورکوفسکی - منطبق با کبیسه ۱۴۰۳/۱۴۰۴ و بدون سرریز ۳۰ اسفند)
و توابع قالب‌بندی اعداد و تاریخ فارسی برای MetalsPro Quant v9
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Dict, Tuple

FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

JAL_MONTHS = [
    "فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور",
    "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند",
]

JAL_WEEKDAYS = [
    "دوشنبه", "سه‌شنبه", "چهارشنبه", "پنج‌شنبه", "جمعه", "شنبه", "یکشنبه",
]

EN_MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def to_fa(text: object) -> str:
    """تبدیل ارقام انگلیسی به ارقام فارسی."""
    return str(text).translate(FA_DIGITS)


def fmt_dec(val: float, dec: int = 2) -> str:
    """قالب‌بندی عدد اعشاری با جداکننده هزارگان و ارقام فارسی."""
    if val is None or val != val:  # NaN check
        return "—"
    return to_fa(f"{val:,.{dec}f}")


def fmt_pct(val: float, dec: int = 2, show_plus: bool = True) -> str:
    """قالب‌بندی درصد با علامت و ارقام فارسی."""
    if val is None or val != val:
        return "—"
    sign = "+" if (show_plus and val > 0) else ""
    return to_fa(f"{sign}{val:.{dec}f}٪")


def _div(a: int, b: int) -> int:
    return int(a / b)


def _mod(a: int, b: int) -> int:
    return a - int(a / b) * b


def _jal_cal(jy: int) -> Tuple[int, int, int]:
    """الگوریتم بورکوفسکی برای محاسبه کبیسه و آغاز فروردین در تقویم میلادی."""
    breaks = [
        -61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181,
        1210, 1635, 2060, 2097, 2192, 2262, 2324, 2394, 2456, 3178,
    ]
    gy = jy + 621
    leap_j = -14
    jp = breaks[0]
    jump = 0
    for jm in breaks[1:]:
        jump = jm - jp
        if jy < jm:
            break
        leap_j += _div(jump, 33) * 8 + _div(_mod(jump, 33), 4)
        jp = jm
    n = jy - jp
    leap_j += _div(n, 33) * 8 + _div(_mod(n, 33) + 3, 4)
    if _mod(jump, 33) == 4 and (jump - n) == 4:
        leap_j += 1
    leap_g = _div(gy, 4) - _div((_div(gy, 100) + 1) * 3, 4) - 150
    march = 20 + leap_j - leap_g
    if (jump - n) < 6:
        n = n - jump + _div(jump + 4, 33) * 33
    leap = _mod(_mod(n + 1, 33) - 1, 4)
    if leap == -1:
        leap = 4
    return leap, gy, march


def is_jalali_leap(jy: int) -> bool:
    """بررسی کبیسه بودن سال جلالی."""
    return _jal_cal(jy)[0] == 0


def days_in_jalali_month(jy: int, jm: int) -> int:
    """تعداد روزهای مجاز در هر ماه جلالی."""
    if jm <= 6:
        return 31
    if jm <= 11:
        return 30
    return 30 if is_jalali_leap(jy) else 29


def clamp_jalali(jy: int, jm: int, jd: int) -> Tuple[int, int, int]:
    """محدودسازی روز به سقف مجاز ماه برای جلوگیری از باگ سرریز ۳۰ اسفند در سال‌های عادی."""
    jm = max(1, min(12, jm))
    jd = max(1, min(days_in_jalali_month(jy, jm), jd))
    return jy, jm, jd


def _g2d(gy: int, gm: int, gd: int) -> int:
    d = (
        _div((gy + _div(gm - 8, 6) + 100100) * 1461, 4)
        + _div(153 * _mod(gm + 9, 12) + 2, 5)
        + gd
        - 34840408
    )
    return d - _div(_div(gy + 100100 + _div(gm - 8, 6), 100) * 3, 4) + 752


def _d2g(jdn: int) -> Tuple[int, int, int]:
    j = 4 * jdn + 139361631
    j += _div(_div(4 * jdn + 183187720, 146097) * 3, 4) * 4 - 3908
    i = _div(_mod(j, 1461), 4) * 5 + 308
    gd = _div(_mod(i, 153), 5) + 1
    gm = _mod(_div(i, 153), 12) + 1
    gy = _div(j, 1461) - 100100 + _div(8 - gm, 6)
    return gy, gm, gd


def g2j(gy: int, gm: int, gd: int) -> Tuple[int, int, int]:
    """تبدیل تاریخ میلادی به جلالی."""
    jdn = _g2d(gy, gm, gd)
    jy = gy - 621
    leap, _, march = _jal_cal(jy)
    jdn1f = _g2d(gy, 3, march)
    k = jdn - jdn1f
    if k >= 0:
        if k <= 185:
            return jy, 1 + _div(k, 31), _mod(k, 31) + 1
        k -= 186
    else:
        jy -= 1
        k += 179 + (1 if leap == 1 else 0)
    return jy, 7 + _div(k, 30), _mod(k, 30) + 1


def j2g(jy: int, jm: int, jd: int) -> date:
    """تبدیل تاریخ جلالی به میلادی (با ایمنی کامل در برابر ۳۰ اسفند)."""
    jy, jm, jd = clamp_jalali(jy, jm, jd)
    _, gy, march = _jal_cal(jy)
    jdn = _g2d(gy, 3, march) + (jm - 1) * 31 - _div(jm, 7) * (jm - 7) + jd - 1
    y, m, d = _d2g(jdn)
    return date(y, m, d)


def date_to_jalali_str(dt: date, short: bool = False) -> str:
    """تبدیل شیء date به رشته خوانای جلالی."""
    jy, jm, jd = g2j(dt.year, dt.month, dt.day)
    if short:
        return f"{to_fa(jd)} {JAL_MONTHS[jm - 1]}"
    return f"{to_fa(jd)} {JAL_MONTHS[jm - 1]} {to_fa(str(jy)[-2:])}"


def tehran_now() -> datetime:
    """زمان فعلی تهران (UTC+3:30)."""
    return datetime.now(timezone.utc) + timedelta(hours=3, minutes=30)


def live_date_labels() -> Dict[str, str]:
    """برچسب‌های زنده تاریخ جلالی، میلادی و ساعت تهران برای هدر ترمینال."""
    now_t = tehran_now()
    jy, jm, jd = g2j(now_t.year, now_t.month, now_t.day)
    wd = JAL_WEEKDAYS[now_t.weekday()]
    return {
        "jalali": f"{wd} {to_fa(jd)} {JAL_MONTHS[jm - 1]} {to_fa(jy)}",
        "greg": f"{now_t.day:02d} {EN_MONTHS[now_t.month - 1]} {now_t.year}",
        "clock": to_fa(now_t.strftime("%H:%M:%S")),
    }
