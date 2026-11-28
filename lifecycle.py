from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from ict_time import ensure_utc, get_trading_day_date_ny
from market_data import sanitize_log, split_closed_and_live
from risk_config import JOURNAL_RETENTION_DAYS, POI_TTL_MINUTES, SIGNAL_PENDING_TTL_MINUTES, SPREAD_USD
from trade_sim import DEFAULT_COST, OPEN_STATUSES, TERMINAL_STATUSES, CostModel, step_trade_bar

MAX_SAVED_SETUPS = 200
MAX_ARCHIVED_ITEMS = 30

EVENT_REASONS = {
    "ENTRY_FILLED": "Harga menyentuh Limit M5",
    "TP1_HIT": "TP1 tercapai — amankan parsial & geser SL ke Breakeven",
    "TP2_HIT": "TP2 / External DOL tercapai",
    "SL_HIT": "Stop Loss tersentuh",
    "CLOSED_BE": "Sisa posisi tertutup di Breakeven setelah TP1",
    "CANCELLED_FRONTRUN": "TP1 tersentuh sebelum Limit M5 terisi",
    "CANCELLED_INVALIDATED": "SL ditembus sebelum Entry terisi",
}


def pending_expiry_reason(
    start_ts,
    ttl_minutes: int,
    now_utc: datetime | None = None,
    trading_day: str | None = None,
) -> str | None:
    """
    Aturan kedaluwarsa bersama (live & backtest) untuk POI WATCHING_M5 dan Limit M5 PENDING:
    - melewati TTL (menit) sejak start_ts, ATAU
    - trading day sudah berganti (rollover 17:00 NY).
    Mengembalikan alasan (str) bila kedaluwarsa, None bila masih aktif.
    """
    now_dt = ensure_utc(now_utc)
    start = pd.Timestamp(start_ts)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    start_dt = start.to_pydatetime().astimezone(timezone.utc)
    if (now_dt - start_dt) > timedelta(minutes=ttl_minutes):
        return f"Melewati batas waktu {ttl_minutes} menit tanpa konfirmasi/fill"
    tday = trading_day or get_trading_day_date_ny(start_dt).isoformat()
    if get_trading_day_date_ny(now_dt).isoformat() != str(tday):
        return "Trading day berganti (rollover 17:00 NY)"
    return None


def poi_expiry_reason(poi: dict, now_utc: datetime | None = None) -> str | None:
    c3_close = pd.Timestamp(poi["c3_ts"]) + pd.Timedelta(minutes=15)
    return pending_expiry_reason(c3_close, POI_TTL_MINUTES, now_utc, poi.get("trading_day"))


def signal_expiry_reason(sig: dict, now_utc: datetime | None = None) -> str | None:
    start = sig.get("created_at") or sig.get("sent_at")
    if not start:
        return None
    return pending_expiry_reason(start, SIGNAL_PENDING_TTL_MINUTES, now_utc, sig.get("trading_day"))


def _dedupe_ordered(items) -> list[str]:
    return list(dict.fromkeys(str(item) for item in items if item))[-MAX_SAVED_SETUPS:]


def default_bot_state() -> dict:
    return {
        "schema_version": 2,
        "market_status": "UNKNOWN",
        "last_updated_utc": None,
        "triggered_setups": [],
        "active_pois": {},
        "active_signals": {},
        "daily_journal": {},
        "last_recap_day": None,
    }


def load_bot_state(state_file: str = "triggered_setups.json") -> dict:
    """Memuat state v2 secara aman dan tetap kompatibel dengan format v1 lama."""
    state = default_bot_state()
    if not os.path.exists(state_file):
        return state

    try:
        with open(state_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            state["triggered_setups"] = _dedupe_ordered(data)
            return state
        if isinstance(data, dict):
            state["market_status"] = str(data.get("market_status", "UNKNOWN"))
            state["last_updated_utc"] = data.get("last_updated_utc")
            state["triggered_setups"] = _dedupe_ordered(data.get("triggered_setups", []))
            if isinstance(data.get("active_pois"), dict):
                state["active_pois"] = data["active_pois"]
            if isinstance(data.get("active_signals"), dict):
                state["active_signals"] = data["active_signals"]
            if isinstance(data.get("daily_journal"), dict):
                state["daily_journal"] = data["daily_journal"]
            state["last_recap_day"] = data.get("last_recap_day")
            return state
    except Exception as e:
        print(f"Gagal memuat state file: {sanitize_log(e)}")
    return state


def save_bot_state(state: dict, state_file: str = "triggered_setups.json"):
    """Menyimpan state v2 secara atomik ke file JSON."""
    try:
        payload = {
            "schema_version": 2,
            "market_status": state.get("market_status", "UNKNOWN"),
            "last_updated_utc": datetime.now(timezone.utc).isoformat(),
            "triggered_setups": _dedupe_ordered(state.get("triggered_setups", [])),
            "active_pois": state.get("active_pois", {}),
            "active_signals": state.get("active_signals", {}),
            "daily_journal": state.get("daily_journal", {}),
            "last_recap_day": state.get("last_recap_day"),
        }
        tmp_file = f"{state_file}.tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_file, state_file)
    except Exception as e:
        print(f"Gagal menyimpan state file: {sanitize_log(e)}")


def record_triggered_setup(state: dict, setup_id: str) -> list[str]:
    triggered = list(state.get("triggered_setups", []))
    if setup_id and setup_id not in triggered:
        triggered.append(setup_id)
    deduped = _dedupe_ordered(triggered)
    state["triggered_setups"] = deduped
    return deduped


def _ensure_journal_day(state: dict, day_str: str) -> dict:
    journal = state.setdefault("daily_journal", {})
    day_bucket = journal.setdefault(
        day_str,
        {"pois": {}, "signals": {}, "recap_sent": False},
    )
    day_bucket.setdefault("pois", {})
    day_bucket.setdefault("signals", {})
    day_bucket.setdefault("recap_sent", False)
    return day_bucket


def _sync_poi_journal(state: dict, poi: dict):
    day_str = poi.get("trading_day")
    if not day_str:
        return
    bucket = _ensure_journal_day(state, day_str)
    bucket["pois"][poi["poi_id"]] = {
        "poi_id": poi["poi_id"],
        "pair": poi.get("pair", "XAU/USD"),
        "direction": poi.get("direction"),
        "grade_key": poi.get("grade_key", "A"),
        "counter_htf": bool(poi.get("counter_htf", False)),
        "status": poi.get("status"),
        "created_at": poi.get("created_at"),
        "closed_at": poi.get("closed_at"),
    }


def _sync_signal_journal(state: dict, sig: dict):
    day_str = sig.get("trading_day")
    if not day_str:
        return
    bucket = _ensure_journal_day(state, day_str)
    bucket["signals"][sig["signal_id"]] = {
        "signal_id": sig["signal_id"],
        "poi_id": sig.get("poi_id"),
        "pair": sig.get("pair", "XAU/USD"),
        "direction": sig.get("direction"),
        "grade_key": sig.get("grade_key", "A+"),
        "counter_htf": bool(sig.get("counter_htf", False)),
        "entry": float(sig["entry"]),
        "sl": float(sig["sl"]),
        "tp1": float(sig["tp1"]),
        "tp2": float(sig["tp2"]),
        "status": sig.get("status"),
        "pnl_r": round(float(sig.get("pnl_r", 0.0)), 4),
        "sent_at": sig.get("sent_at"),
        "closed_at": sig.get("closed_at"),
    }


def _prune_journal(state: dict, now_utc: datetime):
    journal = state.get("daily_journal")
    if not isinstance(journal, dict):
        return
    cutoff_day = (get_trading_day_date_ny(now_utc) - timedelta(days=JOURNAL_RETENTION_DAYS)).isoformat()
    for day_key in list(journal.keys()):
        if str(day_key) < cutoff_day:
            journal.pop(day_key, None)


def register_poi(state: dict, setup: dict, pair: str, now_utc: datetime | None = None) -> dict:
    poi_id = setup["setup_id"]
    now_dt = ensure_utc(now_utc)
    now_iso = now_dt.isoformat()
    trading_day = get_trading_day_date_ny(now_dt).isoformat()
    poi_record = {
        "poi_id": poi_id,
        "pair": pair,
        "direction": setup["raw_direction"],
        "zone_low": float(setup["fvg_bot"]),
        "zone_high": float(setup["fvg_top"]),
        "limit_low": float(setup["limit_low"]),
        "limit_high": float(setup["limit_high"]),
        "entry": float(setup["entry_price"]),
        "sl": float(setup["sl_price"]),
        "tp1": float(setup["tp1_price"]),
        "tp2": float(setup["tp2_price"]),
        "c3_ts": setup["c3_ts"],
        "kz_id": setup["kz_id"],
        "htf_info": setup["htf_info"],
        "grade_key": setup.get("grade_key", "A"),
        "counter_htf": bool(setup.get("counter_htf", False)),
        "trading_day": trading_day,
        "sent_at": now_iso,
        "status": "WATCHING_M5",
        "created_at": now_iso,
        "closed_at": None,
    }
    state.setdefault("active_pois", {})[poi_id] = poi_record
    record_triggered_setup(state, poi_id)
    _sync_poi_journal(state, poi_record)
    return poi_record


def register_m5_signal(
    state: dict, m5_sig: dict, pair: str, now_utc: datetime | None = None
) -> dict:
    sig_id = m5_sig["signal_id"]
    poi_id = m5_sig["poi_id"]
    now_dt = ensure_utc(now_utc)
    now_iso = now_dt.isoformat()
    trading_day = get_trading_day_date_ny(now_dt).isoformat()

    c3_ts = pd.Timestamp(m5_sig["created_at"])
    # Mulai evaluasi hanya dari bar setelah alert benar-benar dikirim (anti phantom fill)
    sent_floor_ts = pd.Timestamp(now_dt) - pd.Timedelta(minutes=5)
    init_last_closed = max(c3_ts, sent_floor_ts)

    parent_poi = state.get("active_pois", {}).get(poi_id, {})
    counter_htf = bool(m5_sig.get("counter_htf", parent_poi.get("counter_htf", False)))
    grade_key = m5_sig.get("grade_key", "B" if counter_htf else "A+")

    sig_record = {
        "signal_id": sig_id,
        "poi_id": poi_id,
        "pair": pair,
        "direction": m5_sig["raw_direction"],
        "entry": float(m5_sig["entry_price"]),
        "sl": float(m5_sig["sl_price"]),
        "tp1": float(m5_sig["tp1_price"]),
        "tp2": float(m5_sig["tp2_price"]),
        "kz_id": m5_sig["kz_id"],
        "grade_key": grade_key,
        "counter_htf": counter_htf,
        "trading_day": trading_day,
        "created_at": m5_sig["created_at"],
        "sent_at": now_iso,
        "last_closed_ts": init_last_closed.isoformat(),
        "filled_bar_ts": None,
        "tp1_bar_ts": None,
        "pnl_r": 0.0,
        "status": "PENDING",
        "closed_at": None,
    }
    state.setdefault("active_signals", {})[sig_id] = sig_record
    record_triggered_setup(state, sig_id)
    _sync_signal_journal(state, sig_record)

    if poi_id in state.get("active_pois", {}):
        state["active_pois"][poi_id]["status"] = "CONFIRMED_M5"
        _sync_poi_journal(state, state["active_pois"][poi_id])
    return sig_record


def has_watching_pois(state: dict, pair: str | None = None) -> bool:
    for poi in state.get("active_pois", {}).values():
        if poi.get("status") == "WATCHING_M5":
            if pair is None or poi.get("pair") == pair:
                return True
    return False


def has_open_signals(state: dict, pair: str | None = None) -> bool:
    for sig in state.get("active_signals", {}).values():
        if sig.get("status") in OPEN_STATUSES:
            if pair is None or sig.get("pair") == pair:
                return True
    return False


def build_daily_recap_stats(state: dict, trading_day: str) -> dict:
    """Menyusun ringkasan harian (valid/profit vs SL vs batal/running) untuk satu trading day."""
    journal = state.get("daily_journal", {})
    bucket = journal.get(trading_day, {})
    pois = list(bucket.get("pois", {}).values())
    signals = list(bucket.get("signals", {}).values())

    tp2_cnt = sum(1 for s in signals if s.get("status") == "TP2_HIT")
    tp1_cnt = sum(1 for s in signals if s.get("status") == "TP1_HIT")
    be_cnt = sum(1 for s in signals if s.get("status") == "CLOSED_BE")
    sl_cnt = sum(1 for s in signals if s.get("status") == "SL_HIT")
    running_cnt = sum(1 for s in signals if s.get("status") == "FILLED")
    frontrun_cnt = sum(1 for s in signals if s.get("status") == "CANCELLED_FRONTRUN")
    invalid_cnt = sum(1 for s in signals if s.get("status") == "CANCELLED_INVALIDATED")
    expired_cnt = sum(1 for s in signals if s.get("status") == "EXPIRED_KZ")
    pending_cnt = sum(1 for s in signals if s.get("status") == "PENDING")

    valid_win = tp2_cnt + tp1_cnt + be_cnt
    decided = valid_win + sl_cnt
    winrate_pct = round((valid_win / decided) * 100.0, 1) if decided > 0 else 0.0
    net_r = round(sum(float(s.get("pnl_r", 0.0)) for s in signals), 2)

    hr_sigs = [s for s in signals if s.get("counter_htf")]
    hr_valid = sum(1 for s in hr_sigs if s.get("status") in ("TP2_HIT", "TP1_HIT", "CLOSED_BE"))
    hr_sl = sum(1 for s in hr_sigs if s.get("status") == "SL_HIT")

    poi_confirmed = sum(1 for p in pois if p.get("status") == "CONFIRMED_M5")
    poi_invalid = sum(
        1 for p in pois if p.get("status") in ("CANCELLED_INVALIDATED", "CANCELLED_BIAS_FLIP")
    )
    poi_frontrun = sum(1 for p in pois if p.get("status") == "CANCELLED_FRONTRUN")
    poi_expired = sum(1 for p in pois if p.get("status") == "EXPIRED_KZ")
    poi_watching = sum(1 for p in pois if p.get("status") == "WATCHING_M5")

    return {
        "trading_day": trading_day,
        "poi_total": len(pois),
        "poi_confirmed": poi_confirmed,
        "poi_invalid": poi_invalid,
        "poi_frontrun": poi_frontrun,
        "poi_expired": poi_expired,
        "poi_watching": poi_watching,
        "sig_total": len(signals),
        "sig_valid": valid_win,
        "sig_tp2": tp2_cnt,
        "sig_tp1": tp1_cnt,
        "sig_be": be_cnt,
        "sig_sl": sl_cnt,
        "sig_running": running_cnt,
        "sig_unfilled": frontrun_cnt + invalid_cnt + expired_cnt + pending_cnt,
        "sig_frontrun": frontrun_cnt,
        "sig_invalid": invalid_cnt,
        "sig_expired": expired_cnt,
        "sig_pending": pending_cnt,
        "winrate_pct": winrate_pct,
        "net_r": net_r,
        "high_risk_total": len(hr_sigs),
        "high_risk_valid": hr_valid,
        "high_risk_sl": hr_sl,
    }


def is_daily_recap_sent(state: dict, trading_day: str) -> bool:
    if state.get("last_recap_day") == trading_day:
        return True
    bucket = state.get("daily_journal", {}).get(trading_day, {})
    return bool(bucket.get("recap_sent", False))


def mark_daily_recap_sent(state: dict, trading_day: str):
    bucket = _ensure_journal_day(state, trading_day)
    bucket["recap_sent"] = True
    state["last_recap_day"] = trading_day


def _prune_terminal_records(bucket: dict, now_utc: datetime):
    cutoff = now_utc - timedelta(hours=24)
    terminal_keys = []
    for key, rec in bucket.items():
        if rec.get("closed_at"):
            try:
                closed_dt = pd.Timestamp(rec["closed_at"]).to_pydatetime().astimezone(timezone.utc)
                if closed_dt < cutoff:
                    terminal_keys.append(key)
            except Exception:
                terminal_keys.append(key)
    for k in terminal_keys:
        bucket.pop(k, None)

    closed_items = [(k, v.get("closed_at", "")) for k, v in bucket.items() if v.get("closed_at")]
    if len(closed_items) > MAX_ARCHIVED_ITEMS:
        closed_items.sort(key=lambda x: x[1])
        for k, _ in closed_items[:-MAX_ARCHIVED_ITEMS]:
            bucket.pop(k, None)


def evaluate_lifecycle(
    state: dict,
    pair: str,
    df_15m: pd.DataFrame | None,
    df_5m: pd.DataFrame | None,
    win_info: dict,
    now_utc: datetime | None = None,
    htf_bias: str | None = None,
    cost: CostModel = DEFAULT_COST,
) -> list[dict]:
    """
    Catatan: `htf_bias` sebaiknya bias STRUKTUR 4H (stabil). POI yang sejak awal counter-4H
    (counter_htf=True) tidak dibatalkan oleh bias flip.
    Mengevaluasi seluruh POI 15M dan Sinyal M5 aktif menggunakan state machine bersama (trade_sim):
    - WATCHING_M5 -> CANCELLED_FRONTRUN / CANCELLED_INVALIDATED / CANCELLED_BIAS_FLIP / EXPIRED_KZ
    - PENDING -> ENTRY_FILLED (+ SL_HIT bila bar sama) / CANCELLED_FRONTRUN / CANCELLED_INVALIDATED / EXPIRED_KZ
    - FILLED -> SL_HIT / TP1_HIT (+ TP2_HIT)
    - TP1_HIT -> CLOSED_BE / TP2_HIT
    """
    now_utc = ensure_utc(now_utc)
    now_iso = now_utc.isoformat()
    events: list[dict] = []

    closed_15m = live_15m = None
    if df_15m is not None and len(df_15m) > 0:
        closed_15m, live_15m, has_live_15m = split_closed_and_live(df_15m, 15, now_utc)
    else:
        has_live_15m = False

    closed_5m = live_5m = None
    if df_5m is not None and len(df_5m) > 0:
        closed_5m, live_5m, has_live_5m = split_closed_and_live(df_5m, 5, now_utc)
    else:
        has_live_5m = False

    # 1. Evaluasi POI 15M yang berstatus WATCHING_M5
    for poi_id, poi in state.get("active_pois", {}).items():
        if poi.get("pair") != pair or poi.get("status") != "WATCHING_M5":
            continue

        is_bull = poi["direction"] == "BULLISH"
        zone_low = float(poi["zone_low"])
        zone_high = float(poi["zone_high"])
        limit_trigger = float(poi["limit_high"]) if is_bull else float(poi["limit_low"])
        sl = float(poi["sl"])
        tp1 = float(poi["tp1"])

        new_status = None
        reason = None
        touched_limit = False
        if closed_15m is not None and len(closed_15m) > 0:
            c3_ts = pd.Timestamp(poi["c3_ts"])
            after_bars = closed_15m[closed_15m["datetime"] > c3_ts]

            for _, bar in after_bars.iterrows():
                b_low = float(bar["low"])
                b_high = float(bar["high"])
                b_close = float(bar["close"])
                if is_bull:
                    if b_low <= sl or b_close < zone_low:
                        new_status = "CANCELLED_INVALIDATED"
                        reason = "Candle 15M menutup/menembus batas invalidasi POI"
                        break
                    if (b_low + cost.spread) <= limit_trigger:
                        touched_limit = True
                    if b_high >= tp1 and not touched_limit:
                        new_status = "CANCELLED_FRONTRUN"
                        reason = "TP1 tersentuh sebelum harga masuk Limit Zone POI"
                        break
                else:
                    if (b_high + cost.spread) >= sl or b_close > zone_high:
                        new_status = "CANCELLED_INVALIDATED"
                        reason = "Candle 15M menutup/menembus batas invalidasi POI"
                        break
                    if b_high >= limit_trigger:
                        touched_limit = True
                    if (b_low + cost.spread) <= tp1 and not touched_limit:
                        new_status = "CANCELLED_FRONTRUN"
                        reason = "TP1 tersentuh sebelum harga masuk Limit Zone POI"
                        break

        if new_status is None and has_live_15m and live_15m is not None:
            l_low = float(live_15m["low"])
            l_high = float(live_15m["high"])
            if is_bull:
                if l_low <= sl:
                    new_status = "CANCELLED_INVALIDATED"
                    reason = "Harga live menembus Stop Loss POI"
                elif l_high >= tp1 and (l_low + cost.spread) > limit_trigger and not touched_limit:
                    new_status = "CANCELLED_FRONTRUN"
                    reason = "Harga live menyentuh TP1 sebelum mengisi POI"
            else:
                if (l_high + cost.spread) >= sl:
                    new_status = "CANCELLED_INVALIDATED"
                    reason = "Harga live menembus Stop Loss POI"
                elif (l_low + cost.spread) <= tp1 and l_high < limit_trigger and not touched_limit:
                    new_status = "CANCELLED_FRONTRUN"
                    reason = "Harga live menyentuh TP1 sebelum mengisi POI"

        if (
            new_status is None
            and not poi.get("counter_htf")
            and htf_bias in ("BULLISH", "BEARISH")
            and htf_bias != poi["direction"]
        ):
            new_status = "CANCELLED_BIAS_FLIP"
            reason = f"Struktur HTF 4H berbalik ke {htf_bias} sebelum konfirmasi M5 terbentuk"

        if new_status is None:
            exp_reason = poi_expiry_reason(poi, now_utc)
            if exp_reason:
                new_status = "EXPIRED_KZ"
                reason = f"POI kedaluwarsa: {exp_reason}"

        if new_status:
            poi["status"] = new_status
            poi["closed_at"] = now_iso
            _sync_poi_journal(state, poi)
            events.append(
                {
                    "event": new_status,
                    "kind": "POI",
                    "id": poi_id,
                    "pair": pair,
                    "direction": poi["direction"],
                    "entry": poi["entry"],
                    "sl": sl,
                    "tp1": tp1,
                    "tp2": poi["tp2"],
                    "reason": reason,
                }
            )

    # 2. Evaluasi Sinyal M5 Sniper via trade_sim.step_trade_bar (konsisten dengan backtest)
    for sig_id, sig in state.get("active_signals", {}).items():
        if sig.get("pair") != pair or sig.get("status") not in OPEN_STATUSES:
            continue

        entry = float(sig["entry"])
        sl = float(sig["sl"])
        tp1 = float(sig["tp1"])
        tp2 = float(sig["tp2"])
        created_ts = pd.Timestamp(sig["created_at"])
        sent_ts = pd.Timestamp(sig["sent_at"]) if sig.get("sent_at") else None
        last_closed_ts = pd.Timestamp(sig.get("last_closed_ts") or sig["created_at"])

        # Pilih bar 5M jika tersedia; bila tidak (mis. di luar Killzone), fallback ke bar 15M
        bar_items: list[tuple[dict, bool, int]] = []
        if closed_5m is not None and len(closed_5m) > 0:
            sub = closed_5m[closed_5m["datetime"] > last_closed_ts]
            for _, row in sub.iterrows():
                bar_items.append((row.to_dict(), True, 5))
            if has_live_5m and live_5m is not None and pd.Timestamp(live_5m["datetime"]) > last_closed_ts:
                bar_items.append((live_5m.to_dict(), False, 5))
        elif closed_15m is not None and len(closed_15m) > 0:
            last_end_ts = last_closed_ts + pd.Timedelta(minutes=5)
            sub = closed_15m[
                (closed_15m["datetime"] > created_ts)
                & ((closed_15m["datetime"] + pd.Timedelta(minutes=15)) > last_end_ts)
            ]
            for _, row in sub.iterrows():
                bar_items.append((row.to_dict(), True, 15))
            if (
                has_live_15m
                and live_15m is not None
                and pd.Timestamp(live_15m["datetime"]) > created_ts
                and (pd.Timestamp(live_15m["datetime"]) + pd.Timedelta(minutes=15)) > last_end_ts
            ):
                bar_items.append((live_15m.to_dict(), False, 15))

        for bar, is_closed_bar, bar_tf in bar_items:
            b_dt = pd.Timestamp(bar["datetime"])
            b_dt_iso = b_dt.isoformat()
            b_close_ts = b_dt + pd.Timedelta(minutes=bar_tf)

            if is_closed_bar:
                mark_ts = b_dt + pd.Timedelta(minutes=10 if bar_tf == 15 else 0)
                if mark_ts > last_closed_ts:
                    sig["last_closed_ts"] = mark_ts.isoformat()
                    last_closed_ts = mark_ts

            # Abaikan bar yang sudah selesai ditutup SEBELUM alert benar-benar dikirim (anti phantom fill)
            if sent_ts is not None and b_close_ts <= sent_ts:
                continue

            step_events = step_trade_bar(
                sig,
                bar_low=float(bar["low"]),
                bar_high=float(bar["high"]),
                bar_ts=b_dt_iso,
                cost=cost,
            )
            for ev_name in step_events:
                if ev_name in TERMINAL_STATUSES:
                    sig["closed_at"] = now_iso
                events.append(
                    {
                        "event": ev_name,
                        "kind": "SIGNAL",
                        "id": sig_id,
                        "pair": pair,
                        "direction": sig["direction"],
                        "entry": entry,
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": tp2,
                        "pnl_r": round(float(sig.get("pnl_r", 0.0)), 2),
                        "reason": EVENT_REASONS.get(ev_name, ev_name),
                    }
                )
            if step_events:
                _sync_signal_journal(state, sig)
            if sig["status"] in TERMINAL_STATUSES:
                break

        sig_exp_reason = signal_expiry_reason(sig, now_utc) if sig["status"] == "PENDING" else None
        if sig_exp_reason:
            sig["status"] = "EXPIRED_KZ"
            sig["closed_at"] = now_iso
            _sync_signal_journal(state, sig)
            events.append(
                {
                    "event": "EXPIRED_KZ",
                    "kind": "SIGNAL",
                    "id": sig_id,
                    "pair": pair,
                    "direction": sig["direction"],
                    "entry": entry,
                    "sl": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                    "pnl_r": 0.0,
                    "reason": f"Limit M5 kedaluwarsa: {sig_exp_reason}",
                }
            )

    _prune_terminal_records(state.get("active_pois", {}), now_utc)
    _prune_terminal_records(state.get("active_signals", {}), now_utc)
    _prune_journal(state, now_utc)
    return events
