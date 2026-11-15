import time
import os
import json
import html
import signal
import threading
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# ----------------- KONFIGURASI UTAMA -----------------
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TWELVE_API_KEY = os.getenv("TWELVE_API_KEY")
GITHUB_EVENT_NAME = os.getenv("GITHUB_EVENT_NAME", "manual")

WIB_TZ = ZoneInfo("Asia/Jakarta")
NY_TZ = ZoneInfo("America/New_York")
STATE_FILE = "triggered_setups.json"

PORTFOLIO = {
    "XAU/USD": {
        "symbol": "XAU/USD",
        "pip": 0.1,
        "digits": 2,
        "name": "GOLD (Spot)"
    }
}

TIMEFRAME = "15min"
TIMEFRAME_MINUTES = 15
OUTPUTSIZE = 400                     # 400 candle 15m = 100 jam
MAX_RUNTIME_SECONDS = 330 * 60       # 5.5 jam (19.800 detik)
ACTIVE_CHECK_INTERVAL = 300          # Sinkron tiap 5 menit saat Killzone / jam aktif
OFFHOURS_CHECK_INTERVAL = 900        # Sinkron tiap 15 menit di luar Killzone
MAX_FVG_ALERT_AGE_BARS = 3           # Maksimal usia FVG (3 bar = 45 menit)
MAX_SAVED_SETUPS = 200

# Parameter kualitas SMC/ICT & Fibonacci (Opsi B)
DISPLACEMENT_ATR_MULT = 0.65
DISPLACEMENT_BODY_RATIO = 0.50
MIN_FVG_ATR_MULT = 0.15
SL_ATR_BUFFER = 0.35

STOP_EVENT = threading.Event()


def create_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


HTTP_SESSION = create_http_session()


# ----------------- UTILITAS KEAMANAN, STATE & TELEGRAM -----------------
def sanitize_log(text: str) -> str:
    safe_text = str(text)
    for secret in (TWELVE_API_KEY, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID):
        if secret:
            safe_text = safe_text.replace(secret, "***REDACTED***")
    return safe_text


def _dedupe_ordered(items) -> list[str]:
    return list(dict.fromkeys(str(item) for item in items if item))[-MAX_SAVED_SETUPS:]


def load_bot_state() -> tuple[list[str], str]:
    """Memuat daftar setup terurut (FIFO) dan status pasar terakhir (OPEN/CLOSED)."""
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                # Kompatibel dengan format list lama maupun dict baru
                if isinstance(data, list):
                    return _dedupe_ordered(data), "UNKNOWN"
                if isinstance(data, dict):
                    setups = _dedupe_ordered(data.get("triggered_setups", []))
                    market_status = data.get("market_status", "UNKNOWN")
                    return setups, market_status
        except Exception as e:
            print(f"Gagal memuat state file: {sanitize_log(e)}")
    return [], "UNKNOWN"


def save_bot_state(triggered, market_status: str):
    """Menyimpan daftar setup terurut dan status pasar secara atomik ke file JSON."""
    try:
        ordered_setups = _dedupe_ordered(triggered)
        payload = {
            "market_status": market_status,
            "triggered_setups": ordered_setups
        }
        tmp_file = f"{STATE_FILE}.tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_file, STATE_FILE)
    except Exception as e:
        print(f"Gagal menyimpan state file: {sanitize_log(e)}")


def record_triggered_setup(triggered: list[str], setup_id: str) -> list[str]:
    if setup_id and setup_id not in triggered:
        triggered.append(setup_id)
    return _dedupe_ordered(triggered)


def send_telegram(message: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Peringatan: TELEGRAM_TOKEN atau TELEGRAM_CHAT_ID belum diset di Secrets!")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message[:4090],
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    try:
        res = HTTP_SESSION.post(url, json=payload, timeout=12)
        if res.status_code != 200:
            print(f"Gagal kirim Telegram (HTTP {res.status_code}): {sanitize_log(res.text)}")
    except Exception as e:
        print(f"Error koneksi Telegram: {sanitize_log(e)}")


# ----------------- MANAJEMEN WAKTU & SESI MARKET (NY DST-SAFE) -----------------
def _ensure_utc(now_utc: datetime = None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def is_forex_market_closed(now_utc: datetime = None) -> bool:
    now_ny = _ensure_utc(now_utc).astimezone(NY_TZ)
    weekday = now_ny.weekday()
    hour = now_ny.hour

    # Pasar tutup Jumat 17:00 waktu NY hingga Minggu 17:00 waktu NY
    if weekday == 5:
        return True
    if weekday == 4 and hour >= 17:
        return True
    if weekday == 6 and hour < 17:
        return True
    return False


def is_xau_rollover_break(now_utc: datetime = None) -> bool:
    """Jeda rollover harian Spot Gold (17:00 - 18:00 NY, Senin-Kamis)."""
    now_ny = _ensure_utc(now_utc).astimezone(NY_TZ)
    return now_ny.weekday() in (0, 1, 2, 3) and now_ny.hour == 17


def get_current_session(now_utc: datetime = None) -> str:
    now_ny = _ensure_utc(now_utc).astimezone(NY_TZ)
    ny_hour = now_ny.hour

    sessions = []
    if 19 <= ny_hour or ny_hour < 4:
        sessions.append("Tokyo 🇯🇵")
    if 2 <= ny_hour < 11:
        sessions.append("London 🇬🇧")
    if 8 <= ny_hour < 17:
        sessions.append("New York 🇺🇸")
    return " + ".join(sessions) if sessions else "Sydney/Off-hours 🇦🇺"


def is_in_ict_killzone(now_utc: datetime = None) -> tuple[bool, str]:
    now_ny = _ensure_utc(now_utc).astimezone(NY_TZ)
    ny_hour = now_ny.hour

    if 2 <= ny_hour < 5:
        return True, "London Killzone 🔥"
    if 7 <= ny_hour < 11:
        return True, "NY Killzone 🔥"
    return False, "Di Luar Killzone"


def is_in_wib_active_window(now_utc: datetime = None) -> bool:
    """Rentang aktif pengiriman dashboard rutin: 19:00 WIB - 04:00 WIB."""
    now_wib = _ensure_utc(now_utc).astimezone(WIB_TZ)
    return now_wib.hour >= 19 or now_wib.hour < 4


def get_clock_aligned_sleep(interval_seconds: int, max_remaining: float) -> float:
    now_ts = time.time()
    next_slot = ((int(now_ts) // interval_seconds) + 1) * interval_seconds + 5
    sleep_sec = max(5.0, next_slot - now_ts)
    return min(sleep_sec, max_remaining)


# ----------------- DATA FETCHING & INDIKATOR -----------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50)

    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean().bfill()
    return df


def fetch_twelve_data(symbol: str):
    if not TWELVE_API_KEY:
        print("Error: TWELVE_API_KEY belum diset di GitHub Secrets!")
        return None

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": TIMEFRAME,
        "outputsize": OUTPUTSIZE,
        "timezone": "UTC",
        "apikey": TWELVE_API_KEY
    }
    try:
        resp = HTTP_SESSION.get(url, params=params, timeout=15)
        if resp.status_code != 200:
            print(f"HTTP {resp.status_code} Twelve Data ({symbol}): {sanitize_log(resp.text[:300])}")
            return None
        res = resp.json()
        if "values" not in res:
            err_msg = res.get("message", "Unknown API response")
            print(f"Error Twelve Data ({symbol}): {sanitize_log(err_msg)}")
            return None

        df = pd.DataFrame(res["values"]).iloc[::-1].reset_index(drop=True)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = (
            df.dropna(subset=["datetime", "open", "high", "low", "close"])
            .drop_duplicates(subset=["datetime"], keep="last")
            .sort_values("datetime")
            .reset_index(drop=True)
        )
        if len(df) < 100:
            print(f"Data {symbol} terlalu sedikit ({len(df)} baris).")
            return None

        return add_indicators(df)
    except Exception as e:
        print(f"Gagal mengambil {symbol}: {sanitize_log(e)}")
        return None


def split_closed_and_live(
    df: pd.DataFrame, tf_minutes: int, now_utc: datetime = None
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Memisahkan candle yang sudah tutup berdasarkan timestamp aktual (anti iloc[:-1] buta)."""
    df_sorted = df.sort_values("datetime").reset_index(drop=True)
    now_ts = pd.Timestamp(_ensure_utc(now_utc))
    closed_mask = (df_sorted["datetime"] + pd.Timedelta(minutes=tf_minutes)) <= now_ts

    closed_df = df_sorted.loc[closed_mask].copy().reset_index(drop=True)
    live_df = df_sorted.loc[~closed_mask]

    if len(live_df) > 0:
        return closed_df, live_df.iloc[-1], True
    if len(closed_df) > 0:
        return closed_df, closed_df.iloc[-1], False
    return closed_df, df_sorted.iloc[-1], False


def resample_to_1h(df_15m: pd.DataFrame, now_utc: datetime = None) -> pd.DataFrame:
    df_sorted = df_15m.sort_values("datetime").reset_index(drop=True)
    df_htf = (
        df_sorted.set_index("datetime")
        .resample("1h")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            bar_count=("close", "count"),
        )
    )
    if len(df_htf) > 2 and df_sorted.iloc[0]["datetime"].minute != 0:
        df_htf = df_htf.iloc[1:]

    df_htf = df_htf[df_htf["bar_count"] > 0].dropna(subset=["open", "high", "low", "close"]).reset_index()

    now_ts = pd.Timestamp(_ensure_utc(now_utc))
    is_closed_hour = (df_htf["datetime"] + pd.Timedelta(minutes=60)) <= now_ts
    # Bar 1H historis minimal memiliki 2 bar 15M agar anomali rollover tidak membentuk candle 1H palsu
    valid_mask = (~is_closed_hour) | (df_htf["bar_count"] >= 2)
    df_htf = df_htf.loc[valid_mask].reset_index(drop=True)
    return add_indicators(df_htf)


# ----------------- ALGORITMA STRUKTUR SMC, ICT & FIBONACCI -----------------
def find_fractals(df: pd.DataFrame, left: int = 2, right: int = 2):
    swing_highs = []
    swing_lows = []
    highs = df["high"].values
    lows = df["low"].values

    for i in range(left, len(df) - right):
        is_high = all(highs[i] > highs[i - j] for j in range(1, left + 1)) and \
                  all(highs[i] >= highs[i + j] for j in range(1, right + 1))
        is_low = all(lows[i] < lows[i - j] for j in range(1, left + 1)) and \
                 all(lows[i] <= lows[i + j] for j in range(1, right + 1))
        if is_high:
            swing_highs.append((i, float(highs[i])))
        if is_low:
            swing_lows.append((i, float(lows[i])))
    return swing_highs, swing_lows


def extract_structural_range(df_struct: pd.DataFrame, atr_ref: float):
    sh_list, sl_list = find_fractals(df_struct, left=2, right=2)
    min_span = max(0.8 * atr_ref, 1e-9)

    sh_val = sh_list[-1][1] if sh_list else None
    sl_val = sl_list[-1][1] if sl_list else None

    if sh_val is not None and sl_val is not None and sh_val > sl_val and (sh_val - sl_val) >= min_span:
        return sh_val, sl_val

    # Jika pasangan fractal terakhir terbalik (sh <= sl) atau terlalu sempit, pasangkan secara kronologis
    if sh_list and sl_list:
        latest_sh_idx, latest_sh_val = sh_list[-1]
        latest_sl_idx, latest_sl_val = sl_list[-1]
        if latest_sl_idx > latest_sh_idx:
            for idx, cand_sh in reversed(sh_list):
                if cand_sh > latest_sl_val and (cand_sh - latest_sl_val) >= min_span:
                    return cand_sh, latest_sl_val
        else:
            for idx, cand_sl in reversed(sl_list):
                if latest_sh_val > cand_sl and (latest_sh_val - cand_sl) >= min_span:
                    return latest_sh_val, cand_sl

    window = df_struct.iloc[-45:]
    sh_val = float(window["high"].max())
    sl_val = float(window["low"].min())
    if sh_val <= sl_val:
        return None, None
    return sh_val, sl_val


def compute_fib_levels(leg_low: float, leg_high: float, direction: str) -> dict | None:
    leg_range = leg_high - leg_low
    if leg_range <= 0:
        return None

    if direction == "BULLISH":
        return {
            "leg_low": leg_low,
            "leg_high": leg_high,
            "range": leg_range,
            "fib_0": leg_high,
            "fib_50": leg_high - 0.50 * leg_range,
            "fib_618": leg_high - 0.618 * leg_range,
            "fib_705": leg_high - 0.705 * leg_range,
            "fib_786": leg_high - 0.786 * leg_range,
            "fib_100": leg_low,
            "ext_neg272": leg_high + 0.272 * leg_range,
            "ext_neg618": leg_high + 0.618 * leg_range,
        }

    return {
        "leg_low": leg_low,
        "leg_high": leg_high,
        "range": leg_range,
        "fib_0": leg_low,
        "fib_50": leg_low + 0.50 * leg_range,
        "fib_618": leg_low + 0.618 * leg_range,
        "fib_705": leg_low + 0.705 * leg_range,
        "fib_786": leg_low + 0.786 * leg_range,
        "fib_100": leg_high,
        "ext_neg272": leg_low - 0.272 * leg_range,
        "ext_neg618": leg_low - 0.618 * leg_range,
    }


def fib_retracement_ratio(price: float, leg_low: float, leg_high: float, direction: str) -> float:
    leg_range = leg_high - leg_low
    if leg_range <= 0:
        return 0.5
    if direction == "BULLISH":
        return (leg_high - price) / leg_range
    return (price - leg_low) / leg_range


def _detect_htf_structure_bias(closed_1h: pd.DataFrame) -> tuple[str, str]:
    """Menentukan bias struktural 1H berdasarkan BOS fractal terakhir sebelum jatuh ke EMA50."""
    sh_list, sl_list = find_fractals(closed_1h, left=2, right=2)
    last_bull_brk = -1
    last_bear_brk = -1

    lookback_start = max(0, len(closed_1h) - 28)
    for bar_idx in range(lookback_start, len(closed_1h)):
        close_val = float(closed_1h.iloc[bar_idx]["close"])
        prior_sh = [val for idx, val in sh_list if idx <= bar_idx - 2]
        prior_sl = [val for idx, val in sl_list if idx <= bar_idx - 2]
        if prior_sh and close_val > prior_sh[-1]:
            last_bull_brk = bar_idx
        if prior_sl and close_val < prior_sl[-1]:
            last_bear_brk = bar_idx

    if last_bull_brk > last_bear_brk:
        return "BULLISH", "1H Structure"
    if last_bear_brk > last_bull_brk:
        return "BEARISH", "1H Structure"

    last_1h = closed_1h.iloc[-1]
    atr_1h = float(last_1h["atr"])
    ema_diff = float(last_1h["close"] - last_1h["ema_50"])
    if ema_diff > 0.15 * atr_1h:
        return "BULLISH", "EMA50 Trend"
    if ema_diff < -0.15 * atr_1h:
        return "BEARISH", "EMA50 Trend"
    return "NEUTRAL", "Sideways"


def analyze_htf_1h(df_15m: pd.DataFrame, now_utc: datetime = None):
    now_utc = _ensure_utc(now_utc)
    df_1h = resample_to_1h(df_15m, now_utc=now_utc)
    closed_1h, _, _ = split_closed_and_live(df_1h, 60, now_utc)
    if len(closed_1h) > 0:
        closed_1h = add_indicators(closed_1h)

    if len(closed_1h) < 30:
        return {
            "bias": "NEUTRAL",
            "zone": "EQ",
            "model": "Wait",
            "sh": None,
            "sl": None,
            "eq": None,
            "bull_retracement": 0.5,
            "bear_retracement": 0.5,
        }

    struct_1h = closed_1h.iloc[:-3].reset_index(drop=True)
    action_1h = closed_1h.iloc[-3:].reset_index(drop=True)
    last_1h = closed_1h.iloc[-1]
    atr_1h = float(last_1h["atr"])

    htf_sh, htf_sl = extract_structural_range(struct_1h, atr_1h)
    if htf_sh is None or htf_sl is None:
        return {
            "bias": "NEUTRAL",
            "zone": "EQ",
            "model": "Wait",
            "sh": None,
            "sl": None,
            "eq": None,
            "bull_retracement": 0.5,
            "bear_retracement": 0.5,
        }

    # Hitung active range terlebih dahulu agar zone & EQ sinkron
    active_sh = max(htf_sh, float(action_1h["high"].max()))
    active_sl = min(htf_sl, float(action_1h["low"].min()))
    active_eq = (active_sh + active_sl) / 2.0

    df_15m_sorted = df_15m.sort_values("datetime")
    live_price = float(df_15m_sorted.iloc[-1]["close"])
    zone = "DISCOUNT" if live_price <= active_eq else "PREMIUM"
    htf_range = max(active_sh - active_sl, 1e-9)
    bull_ret = (active_sh - live_price) / htf_range
    bear_ret = (live_price - active_sl) / htf_range

    ssl_indices = [idx for idx, row in action_1h.iterrows() if row["low"] < htf_sl]
    bsl_indices = [idx for idx, row in action_1h.iterrows() if row["high"] > htf_sh]
    last_ssl_idx = ssl_indices[-1] if ssl_indices else None
    last_bsl_idx = bsl_indices[-1] if bsl_indices else None

    htf_swept_ssl = (
        last_ssl_idx is not None
        and float(last_1h["close"]) > htf_sl
        and (action_1h.loc[last_ssl_idx:, "close"] < htf_sl).sum() <= 1
    )
    htf_swept_bsl = (
        last_bsl_idx is not None
        and float(last_1h["close"]) < htf_sh
        and (action_1h.loc[last_bsl_idx:, "close"] > htf_sh).sum() <= 1
    )

    htf_bull_bos = (action_1h["close"] > htf_sh).any() and (float(last_1h["close"]) > htf_sh)
    htf_bear_bos = (action_1h["close"] < htf_sl).any() and (float(last_1h["close"]) < htf_sl)

    if htf_swept_ssl and htf_swept_bsl:
        if last_ssl_idx > last_bsl_idx:
            bias, model_1h = "BULLISH", "SSL Sweep"
        elif last_bsl_idx > last_ssl_idx:
            bias, model_1h = "BEARISH", "BSL Sweep"
        else:
            bias, model_1h = "NEUTRAL", "1H Whipsaw"
    elif htf_swept_ssl:
        bias, model_1h = "BULLISH", "SSL Sweep"
    elif htf_swept_bsl:
        bias, model_1h = "BEARISH", "BSL Sweep"
    elif htf_bull_bos:
        bias, model_1h = "BULLISH", "1H BOS"
    elif htf_bear_bos:
        bias, model_1h = "BEARISH", "1H BOS"
    else:
        bias, model_1h = _detect_htf_structure_bias(closed_1h)

    return {
        "bias": bias,
        "model": model_1h,
        "zone": zone,
        "sh": active_sh,
        "sl": active_sl,
        "eq": active_eq,
        "bull_retracement": bull_ret,
        "bear_retracement": bear_ret,
    }


def _evaluate_fvg_fib_entry(
    fvg_bot: float, fvg_top: float, fib: dict, direction: str
) -> tuple[bool, bool, float, float]:
    """
    Mengevaluasi konfirmasi Fibonacci Opsi B pada zona FVG:
    - Wajib menyentuh zona Discount/Premium (>= 0.50).
    - Irisan dengan OTE (0.618 - 0.786) menandai konfluensi OTE untuk grade A+.
    """
    ce_fvg = (fvg_bot + fvg_top) / 2.0
    if direction == "BULLISH":
        if fvg_bot > fib["fib_50"]:
            return False, False, ce_fvg, 0.0
        ote_low, ote_high = fib["fib_786"], fib["fib_618"]
        overlap_low = max(fvg_bot, ote_low)
        overlap_high = min(fvg_top, ote_high)
        has_ote = overlap_low <= overlap_high
        if has_ote:
            planned_entry = min(max(fib["fib_705"], overlap_low), overlap_high)
        else:
            planned_entry = min(ce_fvg, fib["fib_50"])
    else:
        if fvg_top < fib["fib_50"]:
            return False, False, ce_fvg, 0.0
        ote_low, ote_high = fib["fib_618"], fib["fib_786"]
        overlap_low = max(fvg_bot, ote_low)
        overlap_high = min(fvg_top, ote_high)
        has_ote = overlap_low <= overlap_high
        if has_ote:
            planned_entry = min(max(fib["fib_705"], overlap_low), overlap_high)
        else:
            planned_entry = max(ce_fvg, fib["fib_50"])

    entry_ratio = fib_retracement_ratio(planned_entry, fib["leg_low"], fib["leg_high"], direction)
    return True, has_ote, planned_entry, entry_ratio


def _is_front_run(
    after_fvg: pd.DataFrame,
    live_candle: pd.Series,
    has_live_candle: bool,
    entry_price: float,
    tp1_price: float,
    direction: str,
) -> bool:
    """Mendeteksi jika TP1 sudah tersentuh baik pada candle closed setelah FVG maupun live candle."""
    if direction == "BULLISH":
        if len(after_fvg) > 0 and (after_fvg["high"] >= tp1_price).any():
            return True
        if has_live_candle and float(live_candle["high"]) >= tp1_price and float(live_candle["low"]) > entry_price:
            return True
    else:
        if len(after_fvg) > 0 and (after_fvg["low"] <= tp1_price).any():
            return True
        if has_live_candle and float(live_candle["low"]) <= tp1_price and float(live_candle["high"]) < entry_price:
            return True
    return False


def generate_trade_setup(pair: str, df: pd.DataFrame, cfg: dict, now_utc: datetime = None):
    now_utc = _ensure_utc(now_utc)
    digits = cfg["digits"]
    pip_size = cfg["pip"]

    closed_df, live_candle, has_live_candle = split_closed_and_live(df, TIMEFRAME_MINUTES, now_utc)
    live_close = float(live_candle["close"])
    live_low = float(live_candle["low"])
    live_high = float(live_candle["high"])

    htf = analyze_htf_1h(df, now_utc=now_utc)
    htf_bias = htf["bias"]
    htf_zone = htf["zone"]
    htf_summary = f"{htf_bias} ({htf_zone} • {htf['model']})"

    if len(closed_df) < 80:
        return {
            "has_setup": False,
            "order": "WAIT / NO SETUP ⚪",
            "range_15m": "-",
            "setup_id": None,
            "is_fresh": False,
            "htf_info": htf_summary,
            "note": "Data candle closed 15M belum mencukupi."
        }

    last_closed = closed_df.iloc[-1]
    atr = float(last_closed["atr"])
    ema50 = float(last_closed["ema_50"])

    struct_15m = closed_df.iloc[-68:-8].reset_index(drop=True)
    action_15m = closed_df.iloc[-8:]

    swing_high, swing_low = extract_structural_range(struct_15m, atr)
    if swing_high is None or swing_low is None:
        return {
            "has_setup": False,
            "order": "WAIT / NO SETUP ⚪",
            "range_15m": "-",
            "setup_id": None,
            "is_fresh": False,
            "htf_info": htf_summary,
            "note": "Menunggu pembentukan struktur 15M."
        }

    range_str = f"{swing_low:.{digits}f} - {swing_high:.{digits}f}"

    bull_origin_idx = int(action_15m["low"].idxmin())
    bear_origin_idx = int(action_15m["high"].idxmax())

    sweep_low_val = float(closed_df.loc[bull_origin_idx, "low"])
    sweep_high_val = float(closed_df.loc[bear_origin_idx, "high"])

    after_bull_origin = closed_df.loc[bull_origin_idx + 1:]
    after_bear_origin = closed_df.loc[bear_origin_idx + 1:]

    # Konfirmasi MSS menggunakan struktur internal Lower High / Higher Low sebelum Origin Sweep
    pre_bull_df = closed_df.loc[max(0, bull_origin_idx - 12):bull_origin_idx].reset_index(drop=True)
    micro_sh_21, _ = find_fractals(pre_bull_df, left=2, right=1)
    micro_sh_11, _ = find_fractals(pre_bull_df, left=1, right=1)
    internal_sh = [val for _, val in micro_sh_21 if val < swing_high] or [
        val for _, val in micro_sh_11 if val < swing_high
    ]
    mss_bull_level = internal_sh[-1] if internal_sh else float(
        closed_df.loc[max(0, bull_origin_idx - 3):bull_origin_idx, "high"].max()
    )

    pre_bear_df = closed_df.loc[max(0, bear_origin_idx - 12):bear_origin_idx].reset_index(drop=True)
    _, micro_sl_21 = find_fractals(pre_bear_df, left=2, right=1)
    _, micro_sl_11 = find_fractals(pre_bear_df, left=1, right=1)
    internal_sl = [val for _, val in micro_sl_21 if val > swing_low] or [
        val for _, val in micro_sl_11 if val > swing_low
    ]
    mss_bear_level = internal_sl[-1] if internal_sl else float(
        closed_df.loc[max(0, bear_origin_idx - 3):bear_origin_idx, "low"].min()
    )

    swept_ssl_15m = (
        (sweep_low_val < swing_low)
        and (float(last_closed["close"]) > swing_low)
        and (closed_df.loc[bull_origin_idx:, "close"] < swing_low).sum() <= 2
    )
    swept_bsl_15m = (
        (sweep_high_val > swing_high)
        and (float(last_closed["close"]) < swing_high)
        and (closed_df.loc[bear_origin_idx:, "close"] > swing_high).sum() <= 2
    )

    mss_bull_reversal = swept_ssl_15m and len(after_bull_origin) > 0 and (
        after_bull_origin["close"] > mss_bull_level
    ).any()
    bos_slice_bull = closed_df.loc[bull_origin_idx:]
    bos_bull_cont = (
        (bos_slice_bull["close"] > swing_high).any()
        and (float(last_closed["close"]) > swing_high)
        and (float(last_closed["close"]) > ema50)
        and not swept_bsl_15m
    )
    bullish_valid = mss_bull_reversal or bos_bull_cont

    mss_bear_reversal = swept_bsl_15m and len(after_bear_origin) > 0 and (
        after_bear_origin["close"] < mss_bear_level
    ).any()
    bos_slice_bear = closed_df.loc[bear_origin_idx:]
    bos_bear_cont = (
        (bos_slice_bear["close"] < swing_low).any()
        and (float(last_closed["close"]) < swing_low)
        and (float(last_closed["close"]) < ema50)
        and not swept_ssl_15m
    )
    bearish_valid = mss_bear_reversal or bos_bear_cont

    # Hitung Fib Impulse Leg aktual (dari origin sweep/impulse ke puncak/lembah impuls aktif)
    bull_leg_high = float(closed_df.loc[bull_origin_idx:, "high"].max())
    fib_bull = compute_fib_levels(sweep_low_val, bull_leg_high, "BULLISH")

    bear_leg_low = float(closed_df.loc[bear_origin_idx:, "low"].min())
    fib_bear = compute_fib_levels(bear_leg_low, sweep_high_val, "BEARISH")

    bull_fvg = None
    bear_fvg = None

    start_scan = max(0, len(closed_df) - 9)
    end_scan = len(closed_df) - 2

    for i in range(start_scan, end_scan):
        c1 = closed_df.iloc[i]
        c2 = closed_df.iloc[i + 1]
        c3 = closed_df.iloc[i + 2]

        c2_range = float(c2["high"] - c2["low"])
        c2_body = abs(float(c2["close"] - c2["open"]))
        is_displacement = (
            c2_body > (DISPLACEMENT_ATR_MULT * atr)
            and c2_range > 0
            and (c2_body / c2_range) >= DISPLACEMENT_BODY_RATIO
        )
        after_fvg = closed_df.iloc[i + 3:]
        fvg_age_bars = (len(closed_df) - 1) - (i + 2)
        c2_id = c2["datetime"].strftime("%Y%m%d_%H%M")

        # Seleksi Bullish FVG + Fibonacci Opsi B
        if (
            fib_bull is not None
            and (i + 1) >= bull_origin_idx
            and is_displacement
            and (c2["close"] > c2["open"])
            and (c3["low"] - c1["high"]) > (MIN_FVG_ATR_MULT * atr)
        ):
            fvg_bot = float(c1["high"])
            fvg_top = float(c3["low"])
            structural_low = min(sweep_low_val, float(c1["low"]), float(c2["low"]))

            fib_ok, has_ote, planned_entry, entry_fib_ratio = _evaluate_fvg_fib_entry(
                fvg_bot, fvg_top, fib_bull, "BULLISH"
            )

            if fib_ok:
                unviolated = True
                already_used = False
                mitigation_trigger = max(planned_entry, fvg_top - 0.25 * (fvg_top - fvg_bot))

                if len(after_fvg) > 0:
                    if (after_fvg["close"] < fvg_bot).any() or (after_fvg["low"] <= structural_low).any():
                        unviolated = False
                    for idx_after, row_after in after_fvg.iterrows():
                        row_low = float(row_after["low"])
                        row_close = float(row_after["close"])
                        if row_low <= mitigation_trigger:
                            same_bar_bounce = (row_close >= row_low + (0.8 * atr)) and (row_close > fvg_top)
                            subsequent = closed_df.loc[idx_after + 1:]
                            subsequent_bounce = len(subsequent) > 0 and (subsequent["high"] >= row_low + (0.8 * atr)).any()
                            if same_bar_bounce or subsequent_bounce:
                                already_used = True
                                break

                live_ok = (live_low > structural_low) and (live_close >= fvg_bot)
                if unviolated and not already_used and live_ok:
                    is_fresh = fvg_age_bars <= MAX_FVG_ALERT_AGE_BARS
                    candidate = {
                        "fvg_bot": fvg_bot,
                        "fvg_top": fvg_top,
                        "entry_price": planned_entry,
                        "structural_low": structural_low,
                        "c2_id": c2_id,
                        "is_fresh": is_fresh,
                        "has_ote": has_ote,
                        "entry_fib_ratio": entry_fib_ratio,
                        "after_fvg": after_fvg,
                    }
                    # Prioritaskan FVG yang beririsan OTE (0.618-0.786), jika setara ambil extreme pertama
                    if bull_fvg is None or (has_ote and not bull_fvg["has_ote"]):
                        bull_fvg = candidate

        # Seleksi Bearish FVG + Fibonacci Opsi B
        if (
            fib_bear is not None
            and (i + 1) >= bear_origin_idx
            and is_displacement
            and (c2["close"] < c2["open"])
            and (c1["low"] - c3["high"]) > (MIN_FVG_ATR_MULT * atr)
        ):
            fvg_bot = float(c3["high"])
            fvg_top = float(c1["low"])
            structural_high = max(sweep_high_val, float(c1["high"]), float(c2["high"]))

            fib_ok, has_ote, planned_entry, entry_fib_ratio = _evaluate_fvg_fib_entry(
                fvg_bot, fvg_top, fib_bear, "BEARISH"
            )

            if fib_ok:
                unviolated = True
                already_used = False
                mitigation_trigger = min(planned_entry, fvg_bot + 0.25 * (fvg_top - fvg_bot))

                if len(after_fvg) > 0:
                    if (after_fvg["close"] > fvg_top).any() or (after_fvg["high"] >= structural_high).any():
                        unviolated = False
                    for idx_after, row_after in after_fvg.iterrows():
                        row_high = float(row_after["high"])
                        row_close = float(row_after["close"])
                        if row_high >= mitigation_trigger:
                            same_bar_bounce = (row_close <= row_high - (0.8 * atr)) and (row_close < fvg_bot)
                            subsequent = closed_df.loc[idx_after + 1:]
                            subsequent_bounce = len(subsequent) > 0 and (subsequent["low"] <= row_high - (0.8 * atr)).any()
                            if same_bar_bounce or subsequent_bounce:
                                already_used = True
                                break

                live_ok = (live_high < structural_high) and (live_close <= fvg_top)
                if unviolated and not already_used and live_ok:
                    is_fresh = fvg_age_bars <= MAX_FVG_ALERT_AGE_BARS
                    candidate = {
                        "fvg_bot": fvg_bot,
                        "fvg_top": fvg_top,
                        "entry_price": planned_entry,
                        "structural_high": structural_high,
                        "c2_id": c2_id,
                        "is_fresh": is_fresh,
                        "has_ote": has_ote,
                        "entry_fib_ratio": entry_fib_ratio,
                        "after_fvg": after_fvg,
                    }
                    if bear_fvg is None or (has_ote and not bear_fvg["has_ote"]):
                        bear_fvg = candidate

    in_kz, kz_name = is_in_ict_killzone(now_utc)
    default_setup = {
        "has_setup": False,
        "order": "WAIT / NO SETUP ⚪",
        "range_15m": range_str,
        "setup_id": None,
        "is_fresh": False,
        "htf_info": htf_summary,
        "note": "Menunggu sweep likuiditas, displacement FVG baru, atau zona Fib >= 0.50."
    }

    # Evaluasi Setup Bullish XAU/USD
    if htf_bias == "BULLISH" and bullish_valid and bull_fvg and fib_bull:
        if htf_zone == "PREMIUM" and htf["bull_retracement"] < 0.20:
            default_setup["note"] = "Setup Bullish diabaikan (Harga di Deep Premium 1H <20% ke BSL)."
            return default_setup

        entry_price = bull_fvg["entry_price"]
        st_low = bull_fvg["structural_low"]
        sl_price = st_low - (SL_ATR_BUFFER * atr)
        risk = entry_price - sl_price

        if risk <= 0 or live_close <= sl_price:
            default_setup["note"] = "Setup Bullish batal (Harga di bawah level invalidasi SL)."
            return default_setup

        if (swing_high - entry_price) >= (1.3 * risk):
            tp1_price = swing_high
        elif bos_bull_cont:
            ext_tp1 = fib_bull["ext_neg272"]
            tp1_price = ext_tp1 if (ext_tp1 - entry_price) >= (1.3 * risk) else (entry_price + 1.6 * risk)
        else:
            default_setup["note"] = "Setup Bullish diabaikan (R:R ke BSL < 1:1.3)."
            return default_setup

        if _is_front_run(bull_fvg["after_fvg"], live_candle, has_live_candle, entry_price, tp1_price, "BULLISH"):
            default_setup["note"] = "Target TP1 tersentuh sebelum mitigasi entry FVG (Front-run)."
            return default_setup

        if not in_kz:
            default_setup["note"] = "Setup Bullish valid terdeteksi, namun diabaikan (Di Luar ICT Killzone)."
            return default_setup

        rr_tp1 = (tp1_price - entry_price) / risk
        htf_dol = htf["sh"] if (htf["sh"] and htf["sh"] >= entry_price + (2.5 * risk)) else None
        fib_ext_618 = fib_bull["ext_neg618"]
        fib_tp2 = fib_ext_618 if (entry_price + 2.5 * risk <= fib_ext_618 <= entry_price + 6.0 * risk) else fib_bull["ext_neg272"]
        tp2_base = max(tp1_price + risk, entry_price + 3.0 * risk)
        if htf_dol:
            tp2_price = max(tp1_price + risk, htf_dol)
        elif fib_tp2 >= entry_price + 2.5 * risk:
            tp2_price = max(tp1_price + risk, fib_tp2)
        else:
            tp2_price = tp2_base
        rr_tp2 = (tp2_price - entry_price) / risk

        sl_pips = int(round(risk / pip_size))
        tp1_pips = int(round((tp1_price - entry_price) / pip_size))
        tp2_pips = int(round((tp2_price - entry_price) / pip_size))

        has_ote = bull_fvg["has_ote"]
        entry_fib_ratio = bull_fvg["entry_fib_ratio"]
        is_aplus = has_ote and (htf_zone == "DISCOUNT" or swept_ssl_15m)
        grade = f"A+ {kz_name}" if is_aplus else f"B-Grade {kz_name} ⚠️"
        fib_tag = f"OTE {entry_fib_ratio:.3f} (0.618-0.786)" if has_ote else f"Discount {entry_fib_ratio:.3f} (0.50-0.618)"
        model_tag = f"SSL Sweep @ {st_low:.{digits}f} + MSS" if mss_bull_reversal else f"15M BOS + FVG (SL @ {st_low:.{digits}f})"

        return {
            "has_setup": True,
            "direction": "BUY LIMIT 🟢",
            "grade": grade,
            "order": f"BUY LIMIT 🟢 [{grade}]",
            "entry_val": f"{entry_price:.{digits}f}",
            "fvg_zone": f"{bull_fvg['fvg_bot']:.{digits}f} - {bull_fvg['fvg_top']:.{digits}f}",
            "fib_info": f"{fib_tag} | Ext -0.272: {fib_bull['ext_neg272']:.{digits}f}",
            "fib_tag": fib_tag,
            "fib_ext": f"{fib_bull['ext_neg272']:.{digits}f} (-0.272)",
            "sl": f"{sl_price:.{digits}f} (-{sl_pips} Pips)",
            "tp1": f"{tp1_price:.{digits}f} (+{tp1_pips} Pips • 1:{rr_tp1:.1f}R)",
            "tp2": f"{tp2_price:.{digits}f} (+{tp2_pips} Pips • 1:{rr_tp2:.1f}R)",
            "range_15m": range_str,
            "setup_id": f"{pair}_BULL_FVG_{bull_fvg['c2_id']}",
            "is_fresh": bull_fvg["is_fresh"],
            "htf_info": htf_summary,
            "note": model_tag
        }

    # Evaluasi Setup Bearish XAU/USD
    if htf_bias == "BEARISH" and bearish_valid and bear_fvg and fib_bear:
        if htf_zone == "DISCOUNT" and htf["bear_retracement"] < 0.20:
            default_setup["note"] = "Setup Bearish diabaikan (Harga di Deep Discount 1H <20% ke SSL)."
            return default_setup

        entry_price = bear_fvg["entry_price"]
        st_high = bear_fvg["structural_high"]
        sl_price = st_high + (SL_ATR_BUFFER * atr)
        risk = sl_price - entry_price

        if risk <= 0 or live_close >= sl_price:
            default_setup["note"] = "Setup Bearish batal (Harga di atas level invalidasi SL)."
            return default_setup

        if (entry_price - swing_low) >= (1.3 * risk):
            tp1_price = swing_low
        elif bos_bear_cont:
            ext_tp1 = fib_bear["ext_neg272"]
            tp1_price = ext_tp1 if (entry_price - ext_tp1) >= (1.3 * risk) else (entry_price - 1.6 * risk)
        else:
            default_setup["note"] = "Setup Bearish diabaikan (R:R ke SSL < 1:1.3)."
            return default_setup

        if _is_front_run(bear_fvg["after_fvg"], live_candle, has_live_candle, entry_price, tp1_price, "BEARISH"):
            default_setup["note"] = "Target TP1 tersentuh sebelum mitigasi entry FVG (Front-run)."
            return default_setup

        if not in_kz:
            default_setup["note"] = "Setup Bearish valid terdeteksi, namun diabaikan (Di Luar ICT Killzone)."
            return default_setup

        rr_tp1 = (entry_price - tp1_price) / risk
        htf_dol = htf["sl"] if (htf["sl"] and htf["sl"] <= entry_price - (2.5 * risk)) else None
        fib_ext_618 = fib_bear["ext_neg618"]
        fib_tp2 = fib_ext_618 if (entry_price - 6.0 * risk <= fib_ext_618 <= entry_price - 2.5 * risk) else fib_bear["ext_neg272"]
        tp2_base = min(tp1_price - risk, entry_price - 3.0 * risk)
        if htf_dol:
            tp2_price = min(tp1_price - risk, htf_dol)
        elif fib_tp2 <= entry_price - 2.5 * risk:
            tp2_price = min(tp1_price - risk, fib_tp2)
        else:
            tp2_price = tp2_base
        rr_tp2 = (entry_price - tp2_price) / risk

        sl_pips = int(round(risk / pip_size))
        tp1_pips = int(round((entry_price - tp1_price) / pip_size))
        tp2_pips = int(round((entry_price - tp2_price) / pip_size))

        has_ote = bear_fvg["has_ote"]
        entry_fib_ratio = bear_fvg["entry_fib_ratio"]
        is_aplus = has_ote and (htf_zone == "PREMIUM" or swept_bsl_15m)
        grade = f"A+ {kz_name}" if is_aplus else f"B-Grade {kz_name} ⚠️"
        fib_tag = f"OTE {entry_fib_ratio:.3f} (0.618-0.786)" if has_ote else f"Premium {entry_fib_ratio:.3f} (0.50-0.618)"
        model_tag = f"BSL Sweep @ {st_high:.{digits}f} + MSS" if mss_bear_reversal else f"15M BOS + FVG (SH @ {st_high:.{digits}f})"

        return {
            "has_setup": True,
            "direction": "SELL LIMIT 🔴",
            "grade": grade,
            "order": f"SELL LIMIT 🔴 [{grade}]",
            "entry_val": f"{entry_price:.{digits}f}",
            "fvg_zone": f"{bear_fvg['fvg_bot']:.{digits}f} - {bear_fvg['fvg_top']:.{digits}f}",
            "fib_info": f"{fib_tag} | Ext -0.272: {fib_bear['ext_neg272']:.{digits}f}",
            "fib_tag": fib_tag,
            "fib_ext": f"{fib_bear['ext_neg272']:.{digits}f} (-0.272)",
            "sl": f"{sl_price:.{digits}f} (-{sl_pips} Pips)",
            "tp1": f"{tp1_price:.{digits}f} (+{tp1_pips} Pips • 1:{rr_tp1:.1f}R)",
            "tp2": f"{tp2_price:.{digits}f} (+{tp2_pips} Pips • 1:{rr_tp2:.1f}R)",
            "range_15m": range_str,
            "setup_id": f"{pair}_BEAR_FVG_{bear_fvg['c2_id']}",
            "is_fresh": bear_fvg["is_fresh"],
            "htf_info": htf_summary,
            "note": model_tag
        }

    return default_setup


# ----------------- FORMATTER PESAN RINGKAS & JELAS -----------------
def build_single_shot_alert(pair: str, setup: dict, now_utc: datetime) -> str:
    now_wib = _ensure_utc(now_utc).astimezone(WIB_TZ)
    fib_tag = setup.get("fib_tag") or setup.get("fib_info", "-")
    fib_ext = setup.get("fib_ext")

    plan_lines = [
        f"FVG  : {setup['fvg_zone']}",
        f"Fib  : {fib_tag}",
    ]
    if fib_ext:
        plan_lines.append(f"Ext  : {fib_ext}")
    plan_lines.extend([
        f"SL   : {setup['sl']}",
        f"TP 1 : {setup['tp1']}",
        f"TP 2 : {setup['tp2']}",
    ])
    plan_block = html.escape("\n".join(plan_lines))

    return (
        f"🚨 <b>{html.escape(setup['direction'])} · {html.escape(pair)}</b>\n"
        f"🏅 <b>Grade:</b> {html.escape(setup['grade'])}\n"
        f"🕒 <code>{now_wib.strftime('%H:%M')} WIB</code> · <b>1H:</b> {html.escape(setup['htf_info'])}\n"
        f"─────────────────\n"
        f"🎯 <b>Entry Limit:</b> <code>{html.escape(setup['entry_val'])}</code>\n"
        f"<pre>{plan_block}</pre>\n"
        f"💡 <b>Konfluensi:</b> <i>{html.escape(setup['note'])}</i>\n"
        f"⚠️ <i>Risiko maks 0.5%–1% ekuitas · Batal jika TP1 tersentuh sebelum Entry.</i>"
    )


def build_actionable_dashboard(
    data_dict: dict, setups_cache: dict, header_title: str = None, now_utc: datetime = None
):
    valid_pairs = {k: v for k, v in data_dict.items() if v is not None}
    if not valid_pairs:
        return None

    now_utc = _ensure_utc(now_utc)
    now_wib = now_utc.astimezone(WIB_TZ)
    session = get_current_session(now_utc)
    _, kz_label = is_in_ict_killzone(now_utc)

    title = header_title or "⚡ <b>OUTLOOK XAU/USD (UPDATE 3 JAM)</b>"
    msg = (
        f"{title}\n"
        f"🕒 <code>{now_wib.strftime('%H:%M')} WIB</code> · <b>{html.escape(session)}</b> ({html.escape(kz_label)})\n"
        f"─────────────────\n"
    )

    sections = []
    for pair, df in valid_pairs.items():
        cfg = PORTFOLIO[pair]
        curr = df.iloc[-1]
        setup = setups_cache.get(pair) or generate_trade_setup(pair, df, cfg, now_utc=now_utc)
        digits = cfg["digits"]

        block = (
            f"🏆 <b>{html.escape(pair)}</b> · Live <code>{curr['close']:.{digits}f}</code> "
            f"<i>(ATR {curr['atr']:.{digits}f})</i>\n"
        )

        if setup.get("has_setup"):
            fib_tag = setup.get("fib_tag") or setup.get("fib_info", "-")
            info_lines = [
                f"Bias 1H : {setup['htf_info']}",
                f"15M Rng : {setup['range_15m']}",
                f"FVG     : {setup['fvg_zone']}",
                f"Fib     : {fib_tag}",
            ]
            if setup.get("fib_ext"):
                info_lines.append(f"Ext     : {setup['fib_ext']}")
            info_lines.extend([
                f"SL      : {setup['sl']}",
                f"TP 1    : {setup['tp1']}",
            ])
            block += (
                f"🎯 <b>{html.escape(setup['order'])}</b> · Entry "
                f"<code>{html.escape(setup['entry_val'])}</code>\n"
            )
        else:
            info_lines = [
                f"Status  : {setup['order']}",
                f"Bias 1H : {setup['htf_info']}",
                f"15M Rng : {setup['range_15m']}",
            ]

        block += f"<pre>{html.escape(chr(10).join(info_lines))}</pre>\n"
        block += f"📝 <i>{html.escape(str(setup['note']))}</i>"
        sections.append(block)

    return msg + "\n\n".join(sections)


# ----------------- ENGINE LOOP UTAMA (5.5 HOURS RELAY) -----------------
def main():
    start_time = time.time()
    triggered_setups, market_status = load_bot_state()

    def _handle_shutdown(signum, _frame):
        print(f"Sinyal penghentian diterima ({signum}). Menyimpan state sebelum keluar...")
        save_bot_state(triggered_setups, market_status)
        STOP_EVENT.set()

    signal.signal(signal.SIGTERM, _handle_shutdown)
    signal.signal(signal.SIGINT, _handle_shutdown)

    init_utc = datetime.now(timezone.utc)
    init_block = (init_utc.date(), init_utc.hour // 3)

    # Hanya workflow_dispatch yang dianggap start manual; schedule & repository_dispatch diperlakukan sebagai relay
    is_manual_start = (GITHUB_EVENT_NAME == "workflow_dispatch")
    if not is_manual_start and not (init_utc.hour % 3 == 0 and init_utc.minute < 16):
        last_reported_block = init_block
    else:
        last_reported_block = None

    first_cycle = True

    print(
        f"XAU/USD Engine dimulai pada {init_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC "
        f"(Event: {GITHUB_EVENT_NAME}, Market Status Tersimpan: {market_status})."
    )

    while not STOP_EVENT.is_set() and (time.time() - start_time) < MAX_RUNTIME_SECONDS:
        try:
            now_utc = datetime.now(timezone.utc)

            # 1. PENANGANAN SAAT PASAR TUTUP (HANYA KIRIM 1X DI AWAL TUTUP)
            if is_forex_market_closed(now_utc):
                if market_status != "CLOSED":
                    print("Pasar baru saja tutup. Mengambil snapshot penutupan XAU/USD (1x)...")
                    data_cache = {}
                    setups_cache = {}
                    for pair, cfg in PORTFOLIO.items():
                        df = fetch_twelve_data(cfg["symbol"])
                        data_cache[pair] = df
                        if df is not None:
                            setups_cache[pair] = generate_trade_setup(pair, df, cfg, now_utc=now_utc)

                    dashboard = build_actionable_dashboard(
                        data_cache,
                        setups_cache,
                        header_title="⏸️ <b>PASAR XAU/USD TUTUP (AKHIR PEKAN)</b>\n<i>Snapshot penutupan pasar · Mode siaga hingga Senin pagi</i>",
                        now_utc=now_utc,
                    )
                    if dashboard:
                        send_telegram(dashboard)

                    market_status = "CLOSED"
                    save_bot_state(triggered_setups, market_status)

                first_cycle = False
                remaining = MAX_RUNTIME_SECONDS - (time.time() - start_time)
                if remaining <= 0 or STOP_EVENT.is_set():
                    break
                STOP_EVENT.wait(timeout=min(OFFHOURS_CHECK_INTERVAL, remaining))
                continue

            # 2. PENANGANAN SAAT PASAR AKTIF & DETEKSI MARKET BARU BUKA
            just_reopened = (market_status == "CLOSED")
            if not just_reopened and market_status != "OPEN":
                market_status = "OPEN"
                save_bot_state(triggered_setups, market_status)

            # Jeda rollover harian Spot Gold (17:00-18:00 NY) tanpa mengirim sinyal palsu
            if is_xau_rollover_break(now_utc) and not just_reopened:
                print("Sedang jeda rollover harian XAU/USD (17:00-18:00 NY). Menunggu likuiditas kembali...")
                first_cycle = False
                remaining = MAX_RUNTIME_SECONDS - (time.time() - start_time)
                if remaining <= 0 or STOP_EVENT.is_set():
                    break
                STOP_EVENT.wait(timeout=min(OFFHOURS_CHECK_INTERVAL, remaining))
                continue

            data_cache = {}
            setups_cache = {}
            in_kz, _ = is_in_ict_killzone(now_utc)
            in_wib_window = is_in_wib_active_window(now_utc)

            for pair, cfg in PORTFOLIO.items():
                df = fetch_twelve_data(cfg["symbol"])
                data_cache[pair] = df

                if df is not None:
                    setup = generate_trade_setup(pair, df, cfg, now_utc=now_utc)
                    setups_cache[pair] = setup

                    setup_id = setup.get("setup_id")
                    is_fresh = setup.get("is_fresh", False)

                    # Pengiriman sinyal HANYA saat ICT Killzone
                    if in_kz and setup.get("has_setup") and setup_id and is_fresh and setup_id not in triggered_setups:
                        alert_msg = build_single_shot_alert(pair, setup, now_utc)
                        send_telegram(alert_msg)
                        triggered_setups = record_triggered_setup(triggered_setups, setup_id)
                        save_bot_state(triggered_setups, market_status)
                        print(f"Sinyal 1x terkirim dan dikunci: {setup_id}")

            # 3. KIRIM PESAN MARKET BUKA (1X) ATAU LAPORAN RUTIN 3 JAM (HANYA 19:00 - 04:00 WIB)
            current_block = (now_utc.date(), now_utc.hour // 3)
            if just_reopened:
                open_msg = build_actionable_dashboard(
                    data_cache,
                    setups_cache,
                    header_title="🔔 <b>PASAR XAU/USD KEMBALI BUKA (MARKET OPEN)</b>\n<i>Pemindaian otomatis sesi awal pekan telah aktif kembali</i>",
                    now_utc=now_utc,
                )
                if open_msg:
                    send_telegram(open_msg)
                    market_status = "OPEN"
                    save_bot_state(triggered_setups, market_status)
                    last_reported_block = current_block
                    print("Notifikasi Market Open berhasil dikirim.")
            elif in_wib_window and current_block != last_reported_block:
                is_startup_msg = first_cycle and is_manual_start
                hdr = "🟢 <b>XAU/USD ENGINE ACTIVE — INITIAL SCAN</b>" if is_startup_msg else None
                dashboard = build_actionable_dashboard(data_cache, setups_cache, header_title=hdr, now_utc=now_utc)
                if dashboard:
                    send_telegram(dashboard)
                    last_reported_block = current_block
                    print(f"Dashboard rutin terkirim (Blok={current_block}).")
            elif not in_wib_window:
                # Tandai blok di luar jam aktif WIB agar tidak menumpuk saat masa transisi
                last_reported_block = current_block

            first_cycle = False

        except Exception as e:
            print(f"Error pada loop utama: {sanitize_log(e)}")

        remaining_time = MAX_RUNTIME_SECONDS - (time.time() - start_time)
        if remaining_time <= 0 or STOP_EVENT.is_set():
            break

        in_kz_now, _ = is_in_ict_killzone()
        in_wib_now = is_in_wib_active_window()
        interval = ACTIVE_CHECK_INTERVAL if (in_kz_now or in_wib_now) else OFFHOURS_CHECK_INTERVAL
        actual_sleep = get_clock_aligned_sleep(interval, remaining_time)

        if actual_sleep > 0:
            STOP_EVENT.wait(timeout=actual_sleep)

    save_bot_state(triggered_setups, market_status)
    print("Siklus 5.5 jam selesai dengan normal (exit 0). Memicu Auto-Relay ke runner berikutnya...")


if __name__ == "__main__":
    main()
