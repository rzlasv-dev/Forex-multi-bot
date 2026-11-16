from __future__ import annotations

import os
import signal
import threading
import time
from datetime import datetime, timezone

import pandas as pd

from htf_engine import analyze_htf_1h, analyze_htf_narrative
from ict_time import (
    NY_TZ,
    WIB_TZ,
    ensure_utc,
    get_clock_aligned_sleep,
    get_current_session,
    get_ict_window_info,
    is_forex_market_closed,
    is_in_ict_killzone,
    is_in_wib_active_window,
    is_xau_rollover_break,
)
from lifecycle import (
    evaluate_lifecycle,
    has_open_signals,
    has_watching_pois,
    load_bot_state,
    record_triggered_setup,
    register_m5_signal,
    register_poi,
    save_bot_state,
)
from market_data import (
    CACHE_TTL_1D,
    CACHE_TTL_4H,
    OUTPUTSIZE_1D,
    OUTPUTSIZE_4H,
    OUTPUTSIZE_5M,
    OUTPUTSIZE_15M,
    TwelveDataClient,
    add_indicators,
    create_http_session,
    resample_to_1h,
    sanitize_log,
    split_closed_and_live,
)
from notifier import (
    build_actionable_dashboard,
    build_lifecycle_alert,
    build_m5_execution_alert,
    build_poi_alert,
    build_single_shot_alert,
)
from setup_engine import scan_15m_poi, scan_m5_confirmation

# ----------------- KONFIGURASI UTAMA -----------------
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TWELVE_API_KEY = os.getenv("TWELVE_API_KEY")
GITHUB_EVENT_NAME = os.getenv("GITHUB_EVENT_NAME", "manual")

STATE_FILE = "triggered_setups.json"

PORTFOLIO = {
    "XAU/USD": {
        "symbol": "XAU/USD",
        "pip": 0.1,
        "digits": 2,
        "name": "GOLD (Spot)",
    }
}

TIMEFRAME = "15min"
TIMEFRAME_MINUTES = 15
OUTPUTSIZE = OUTPUTSIZE_15M
MAX_RUNTIME_SECONDS = 330 * 60       # 5.5 jam (19.800 detik)
ACTIVE_CHECK_INTERVAL = 300          # 5 menit saat Killzone aktif (selaras M5 & 15M)
OFFHOURS_CHECK_INTERVAL = 900        # 15 menit di luar Killzone (hemat kuota API)

STOP_EVENT = threading.Event()
HTTP_SESSION = create_http_session()
DATA_CLIENT = TwelveDataClient(api_key=TWELVE_API_KEY, session=HTTP_SESSION)


def send_telegram(message: str):
    token = TELEGRAM_TOKEN or os.getenv("TELEGRAM_TOKEN")
    chat_id = TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Peringatan: TELEGRAM_TOKEN atau TELEGRAM_CHAT_ID belum diset di Secrets!")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message[:4090],
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        res = HTTP_SESSION.post(url, json=payload, timeout=12)
        if res.status_code != 200:
            print(f"Gagal kirim Telegram (HTTP {res.status_code}): {sanitize_log(res.text, (token, chat_id))}")
    except Exception as e:
        print(f"Error koneksi Telegram: {sanitize_log(e, (token, chat_id))}")


def fetch_twelve_data(symbol: str, interval: str = TIMEFRAME, outputsize: int = OUTPUTSIZE, cache_ttl: int = 0):
    if TWELVE_API_KEY and not DATA_CLIENT.api_key:
        DATA_CLIENT.api_key = TWELVE_API_KEY
    return DATA_CLIENT.fetch_series(
        symbol=symbol,
        interval=interval,
        outputsize=outputsize,
        min_bars=20 if interval != "15min" else 100,
        cache_ttl=cache_ttl,
    )


def generate_trade_setup(
    pair: str,
    df_15m: pd.DataFrame,
    cfg: dict,
    now_utc: datetime | None = None,
    df_4h: pd.DataFrame | None = None,
    df_1d: pd.DataFrame | None = None,
    htf_ctx: dict | None = None,
) -> dict:
    now_utc = ensure_utc(now_utc)
    if htf_ctx is None:
        htf_ctx = analyze_htf_narrative(df_15m, df_4h=df_4h, df_1d=df_1d, now_utc=now_utc)
    return scan_15m_poi(pair, df_15m, htf_ctx, cfg, now_utc=now_utc, require_killzone=True)


# ----------------- ENGINE LOOP UTAMA (5.5 HOURS RELAY) -----------------
def main():
    start_time = time.time()
    state = load_bot_state(STATE_FILE)

    def _handle_shutdown(signum, _frame):
        print(f"Sinyal penghentian diterima ({signum}). Menyimpan state sebelum keluar...")
        save_bot_state(state, STATE_FILE)
        STOP_EVENT.set()

    signal.signal(signal.SIGTERM, _handle_shutdown)
    signal.signal(signal.SIGINT, _handle_shutdown)

    init_utc = datetime.now(timezone.utc)
    init_block = (init_utc.date(), init_utc.hour // 3)

    is_manual_start = GITHUB_EVENT_NAME == "workflow_dispatch"
    if not is_manual_start and not (init_utc.hour % 3 == 0 and init_utc.minute < 16):
        last_reported_block = init_block
    else:
        last_reported_block = None

    first_cycle = True

    print(
        f"XAU/USD ICT Hybrid Engine dimulai pada {init_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC "
        f"(Event: {GITHUB_EVENT_NAME}, Market Status Tersimpan: {state.get('market_status')})."
    )

    while not STOP_EVENT.is_set() and (time.time() - start_time) < MAX_RUNTIME_SECONDS:
        try:
            now_utc = datetime.now(timezone.utc)

            # 1. PENANGANAN AKHIR PEKAN (KIRIM 1X SNAPSHOT PENUTUPAN)
            if is_forex_market_closed(now_utc):
                if state.get("market_status") != "CLOSED":
                    print("Pasar baru saja tutup. Mengambil snapshot penutupan XAU/USD (1x)...")
                    data_cache = {}
                    setups_cache = {}
                    htf_cache = {}
                    for pair, cfg in PORTFOLIO.items():
                        df_15m = fetch_twelve_data(cfg["symbol"], "15min", OUTPUTSIZE_15M)
                        data_cache[pair] = df_15m
                        if df_15m is not None:
                            df_4h = fetch_twelve_data(cfg["symbol"], "4h", OUTPUTSIZE_4H, cache_ttl=CACHE_TTL_4H)
                            df_1d = fetch_twelve_data(cfg["symbol"], "1day", OUTPUTSIZE_1D, cache_ttl=CACHE_TTL_1D)
                            htf_ctx = analyze_htf_narrative(df_15m, df_4h=df_4h, df_1d=df_1d, now_utc=now_utc)
                            htf_cache[pair] = htf_ctx
                            setups_cache[pair] = generate_trade_setup(
                                pair, df_15m, cfg, now_utc=now_utc, htf_ctx=htf_ctx
                            )

                    dashboard = build_actionable_dashboard(
                        data_cache,
                        setups_cache,
                        PORTFOLIO,
                        htf_cache=htf_cache,
                        state=state,
                        header_title="⏸️ <b>PASAR XAU/USD TUTUP (AKHIR PEKAN)</b>\n<i>Snapshot penutupan pasar · Mode siaga hingga pembukaan Minggu 18:00 NY</i>",
                        now_utc=now_utc,
                    )
                    if dashboard:
                        send_telegram(dashboard)

                    state["market_status"] = "CLOSED"
                    save_bot_state(state, STATE_FILE)

                first_cycle = False
                remaining = MAX_RUNTIME_SECONDS - (time.time() - start_time)
                if remaining <= 0 or STOP_EVENT.is_set():
                    break
                STOP_EVENT.wait(timeout=min(OFFHOURS_CHECK_INTERVAL, remaining))
                continue

            # 2. JEDA ROLLOVER HARIAN & MINGGU 17:00-17:59 NY SPOT GOLD
            if is_xau_rollover_break(now_utc):
                print("Sedang jeda rollover / pre-open XAU/USD (17:00-17:59 NY). Menunggu likuiditas...")
                first_cycle = False
                remaining = MAX_RUNTIME_SECONDS - (time.time() - start_time)
                if remaining <= 0 or STOP_EVENT.is_set():
                    break
                STOP_EVENT.wait(timeout=min(OFFHOURS_CHECK_INTERVAL, remaining))
                continue

            # 3. PASAR AKTIF & DETEKSI MARKET BARU BUKA
            just_reopened = state.get("market_status") == "CLOSED"
            if not just_reopened and state.get("market_status") != "OPEN":
                state["market_status"] = "OPEN"
                save_bot_state(state, STATE_FILE)

            data_cache = {}
            setups_cache = {}
            htf_cache = {}
            win_info = get_ict_window_info(now_utc)
            in_kz = win_info["in_kz"]
            in_wib_window = is_in_wib_active_window(now_utc)

            for pair, cfg in PORTFOLIO.items():
                df_15m = fetch_twelve_data(cfg["symbol"], "15min", OUTPUTSIZE_15M)
                data_cache[pair] = df_15m
                if df_15m is None:
                    continue

                df_4h = fetch_twelve_data(cfg["symbol"], "4h", OUTPUTSIZE_4H, cache_ttl=CACHE_TTL_4H)
                df_1d = fetch_twelve_data(cfg["symbol"], "1day", OUTPUTSIZE_1D, cache_ttl=CACHE_TTL_1D)
                htf_ctx = analyze_htf_narrative(df_15m, df_4h=df_4h, df_1d=df_1d, now_utc=now_utc)
                htf_cache[pair] = htf_ctx

                # Fetch 5min secara selektif hanya saat Killzone dan ada pantauan POI/Sinyal
                df_5m = None
                if in_kz and (has_watching_pois(state, pair) or has_open_signals(state, pair)):
                    df_5m = fetch_twelve_data(cfg["symbol"], "5min", OUTPUTSIZE_5M)

                # Evaluasi Lifecycle POI & Sinyal Aktif (Cancel Front-run / Invalid / Expired / Fill / TP / SL)
                lc_events = evaluate_lifecycle(state, pair, df_15m, df_5m, win_info, now_utc=now_utc)
                for ev in lc_events:
                    send_telegram(build_lifecycle_alert(ev, digits=cfg["digits"], now_utc=now_utc))
                if lc_events:
                    save_bot_state(state, STATE_FILE)

                # Stage 1: Scan 15M POI
                setup = generate_trade_setup(pair, df_15m, cfg, now_utc=now_utc, htf_ctx=htf_ctx)
                setups_cache[pair] = setup

                setup_id = setup.get("setup_id")
                triggered = state.get("triggered_setups", [])
                if in_kz and setup.get("has_setup") and setup_id and setup.get("is_fresh") and setup_id not in triggered:
                    send_telegram(build_poi_alert(pair, setup, now_utc))
                    register_poi(state, setup, pair, now_utc=now_utc)
                    save_bot_state(state, STATE_FILE)
                    print(f"Stage 1 POI 15M terkirim: {setup_id}")

                # Stage 2: Scan Konfirmasi M5 pada POI WATCHING_M5
                if in_kz and has_watching_pois(state, pair):
                    if df_5m is None:
                        ready_for_m5 = any(
                            poi.get("pair") == pair
                            and poi.get("status") == "WATCHING_M5"
                            and (now_utc - (pd.Timestamp(poi["c3_ts"]).to_pydatetime().astimezone(timezone.utc) + pd.Timedelta(minutes=15).to_pytimedelta())).total_seconds() >= 900
                            for poi in state.get("active_pois", {}).values()
                        )
                        if ready_for_m5:
                            df_5m = fetch_twelve_data(cfg["symbol"], "5min", OUTPUTSIZE_5M)
                    if df_5m is not None:
                        for poi_id, poi in list(state.get("active_pois", {}).items()):
                            if poi.get("pair") != pair or poi.get("status") != "WATCHING_M5":
                                continue
                            m5_sig = scan_m5_confirmation(pair, poi, df_5m, cfg, now_utc=now_utc)
                            if m5_sig and m5_sig["signal_id"] not in state.get("triggered_setups", []):
                                send_telegram(build_m5_execution_alert(pair, m5_sig, now_utc))
                                register_m5_signal(state, m5_sig, pair)
                                save_bot_state(state, STATE_FILE)
                                print(f"Stage 2 Sniper M5 terkirim: {m5_sig['signal_id']}")

            # 4. MARKET OPEN (1X) ATAU DASHBOARD RUTIN 3 JAM (19:00 - 04:00 WIB)
            current_block = (now_utc.date(), now_utc.hour // 3)
            if just_reopened:
                open_msg = build_actionable_dashboard(
                    data_cache,
                    setups_cache,
                    PORTFOLIO,
                    htf_cache=htf_cache,
                    state=state,
                    header_title="🔔 <b>PASAR XAU/USD KEMBALI BUKA (MARKET OPEN)</b>\n<i>Pemindaian otomatis sesi awal pekan telah aktif kembali</i>",
                    now_utc=now_utc,
                )
                if open_msg:
                    send_telegram(open_msg)
                    state["market_status"] = "OPEN"
                    save_bot_state(state, STATE_FILE)
                    last_reported_block = current_block
                    print("Notifikasi Market Open berhasil dikirim.")
            elif in_wib_window and current_block != last_reported_block:
                is_startup_msg = first_cycle and is_manual_start
                hdr = "🟢 <b>XAU/USD ENGINE ACTIVE — INITIAL SCAN</b>" if is_startup_msg else None
                dashboard = build_actionable_dashboard(
                    data_cache,
                    setups_cache,
                    PORTFOLIO,
                    htf_cache=htf_cache,
                    state=state,
                    header_title=hdr,
                    now_utc=now_utc,
                )
                if dashboard:
                    send_telegram(dashboard)
                    last_reported_block = current_block
                    print(f"Dashboard rutin terkirim (Blok={current_block}).")
            elif not in_wib_window:
                last_reported_block = current_block

            first_cycle = False

        except Exception as e:
            print(f"Error pada loop utama: {sanitize_log(e)}")

        remaining_time = MAX_RUNTIME_SECONDS - (time.time() - start_time)
        if remaining_time <= 0 or STOP_EVENT.is_set():
            break

        in_kz_now, _ = is_in_ict_killzone()
        interval = ACTIVE_CHECK_INTERVAL if in_kz_now else OFFHOURS_CHECK_INTERVAL
        actual_sleep = get_clock_aligned_sleep(interval, remaining_time)

        if actual_sleep > 0:
            STOP_EVENT.wait(timeout=actual_sleep)

    save_bot_state(state, STATE_FILE)
    print("Siklus 5.5 jam selesai dengan normal (exit 0). Memicu Auto-Relay ke runner berikutnya...")


if __name__ == "__main__":
    main()
