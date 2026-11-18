from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

WIB_TZ = ZoneInfo("Asia/Jakarta")
NY_TZ = ZoneInfo("America/New_York")


def ensure_utc(now_utc: datetime | None = None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def get_trading_day_date_ny(now_utc: datetime | None = None) -> date:
    """
    Mengembalikan tanggal trading day ICT (rollover pukul 17:00 NY).
    Contoh: Minggu 18:00 NY masuk ke trading day Senin.
    """
    now_ny = ensure_utc(now_utc).astimezone(NY_TZ)
    if now_ny.hour >= 17:
        return (now_ny + timedelta(days=1)).date()
    return now_ny.date()


def get_trading_day_start_utc(now_utc: datetime | None = None) -> datetime:
    """Mengembalikan timestamp UTC awal hari trading aktif (17:00 NY sebelumnya, DST-safe)."""
    now_ny = ensure_utc(now_utc).astimezone(NY_TZ)
    ny_date = now_ny.date()
    if now_ny.hour < 17:
        ny_date = ny_date - timedelta(days=1)
    local_start = datetime(ny_date.year, ny_date.month, ny_date.day, 17, 0, tzinfo=NY_TZ)
    return local_start.astimezone(timezone.utc)


def is_forex_market_closed(now_utc: datetime | None = None) -> bool:
    """Pasar FX tutup Jumat 17:00 NY hingga Minggu 17:00 NY."""
    now_ny = ensure_utc(now_utc).astimezone(NY_TZ)
    weekday = now_ny.weekday()
    hour = now_ny.hour

    if weekday == 5:
        return True
    if weekday == 4 and hour >= 17:
        return True
    if weekday == 6 and hour < 17:
        return True
    return False


def is_xau_rollover_break(now_utc: datetime | None = None) -> bool:
    """
    Jeda rollover harian & jeda pembukaan Spot Gold (17:00 - 17:59 NY).
    Mencakup Senin-Kamis (0-3) serta Minggu (6) karena XAU/USD baru buka pukul 18:00 NY.
    """
    now_ny = ensure_utc(now_utc).astimezone(NY_TZ)
    return now_ny.weekday() in (0, 1, 2, 3, 6) and now_ny.hour == 17


def get_finished_trading_day_for_recap(now_utc: datetime | None = None) -> str | None:
    """
    Mengembalikan tanggal trading day (YYYY-MM-DD) yang baru saja selesai
    saat istirahat market harian (~04:00-05:59 WIB / 17:00-17:59 NY Senin-Kamis)
    atau saat penutupan Jumat (>= 17:00 NY). Mengembalikan None pada Minggu pre-open.
    """
    now_ny = ensure_utc(now_utc).astimezone(NY_TZ)
    if now_ny.weekday() in (0, 1, 2, 3) and now_ny.hour == 17:
        return now_ny.date().isoformat()
    if now_ny.weekday() == 4 and now_ny.hour >= 17:
        return now_ny.date().isoformat()
    return None


def get_current_session(now_utc: datetime | None = None) -> str:
    now_ny = ensure_utc(now_utc).astimezone(NY_TZ)
    ny_hour = now_ny.hour

    sessions = []
    if 19 <= ny_hour or ny_hour < 4:
        sessions.append("Tokyo 🇯🇵")
    if 2 <= ny_hour < 11:
        sessions.append("London 🇬🇧")
    if 8 <= ny_hour < 17:
        sessions.append("New York 🇺🇸")
    return " + ".join(sessions) if sessions else "Sydney/Off-hours 🇦🇺"


def get_ict_window_info(now_utc: datetime | None = None) -> dict:
    """
    Mengklasifikasikan jendela waktu ICT secara rinci:
    - London Killzone: 02:00 - 05:00 NY (London Silver Bullet: 03:00 - 04:00 NY)
    - NY Killzone: 07:00 - 11:00 NY
        * Pre-News 07:00 - 08:29 NY (peringatan rilis data US 08:30 NY)
        * NY AM 08:30 - 11:00 NY (NY AM Silver Bullet: 10:00 - 11:00 NY)
    """
    now_ny = ensure_utc(now_utc).astimezone(NY_TZ)
    ny_hour = now_ny.hour
    ny_minute = now_ny.minute
    ny_date_str = now_ny.strftime("%Y%m%d")

    in_london_kz = 2 <= ny_hour < 5
    in_ny_kz = 7 <= ny_hour < 11
    in_ny_pre_news = (ny_hour == 7) or (ny_hour == 8 and ny_minute < 30)
    in_ny_am_kz = (ny_hour == 8 and ny_minute >= 30) or (9 <= ny_hour < 11)
    in_silver_bullet = (ny_hour == 3) or (ny_hour == 10)
    in_kz = in_london_kz or in_ny_kz

    if in_london_kz:
        kz_id = f"LDN_{ny_date_str}"
        kz_base = "London Killzone 🔥"
        session_tag = "London SB" if in_silver_bullet else "London KZ"
        kz_label = f"{kz_base} • 🎯 Silver Bullet" if in_silver_bullet else kz_base
    elif in_ny_kz:
        kz_id = f"NY_{ny_date_str}"
        kz_base = "NY Killzone 🔥"
        if in_ny_pre_news:
            session_tag = "NY Pre-News"
            kz_label = f"{kz_base} • ⚠️ Pre-News 08:30 NY"
        elif in_silver_bullet:
            session_tag = "NY SB"
            kz_label = f"{kz_base} • 🎯 Silver Bullet"
        else:
            session_tag = "NY AM"
            kz_label = f"{kz_base} • AM Session"
    else:
        kz_id = None
        session_tag = "Off-KZ"
        kz_label = "Di Luar Killzone"

    return {
        "now_ny": now_ny,
        "in_kz": in_kz,
        "in_london_kz": in_london_kz,
        "in_ny_kz": in_ny_kz,
        "in_ny_pre_news": in_ny_pre_news,
        "in_ny_am_kz": in_ny_am_kz,
        "in_silver_bullet": in_silver_bullet,
        "kz_id": kz_id,
        "kz_label": kz_label,
        "session_tag": session_tag,
    }


def is_in_ict_killzone(now_utc: datetime | None = None) -> tuple[bool, str]:
    info = get_ict_window_info(now_utc)
    return info["in_kz"], info["kz_label"]


def is_in_wib_active_window(now_utc: datetime | None = None) -> bool:
    """Rentang aktif pengiriman dashboard rutin: 19:00 WIB - 04:00 WIB."""
    now_wib = ensure_utc(now_utc).astimezone(WIB_TZ)
    return now_wib.hour >= 19 or now_wib.hour < 4


def get_clock_aligned_sleep(
    interval_seconds: int, max_remaining: float, offset_seconds: int = 20
) -> float:
    """
    Menyelaraskan sleep ke slot interval jam + offset_seconds (default +20s)
    agar REST API selesai melakukan flush bar yang baru tutup.
    """
    now_ts = time.time()
    next_slot = ((int(now_ts) // interval_seconds) + 1) * interval_seconds + offset_seconds
    sleep_sec = max(5.0, next_slot - now_ts)
    return min(sleep_sec, max_remaining)
