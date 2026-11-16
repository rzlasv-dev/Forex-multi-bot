from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from ict_time import ensure_utc
from market_data import sanitize_log, split_closed_and_live

MAX_SAVED_SETUPS = 200
MAX_ARCHIVED_ITEMS = 30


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


def register_poi(state: dict, setup: dict, pair: str, now_utc: datetime | None = None) -> dict:
    poi_id = setup["setup_id"]
    now_iso = ensure_utc(now_utc).isoformat()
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
        "status": "WATCHING_M5",
        "created_at": now_iso,
        "closed_at": None,
    }
    state.setdefault("active_pois", {})[poi_id] = poi_record
    record_triggered_setup(state, poi_id)
    return poi_record


def register_m5_signal(state: dict, m5_sig: dict, pair: str) -> dict:
    sig_id = m5_sig["signal_id"]
    poi_id = m5_sig["poi_id"]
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
        "created_at": m5_sig["created_at"],
        "last_closed_ts": m5_sig["created_at"],
        "filled_bar_ts": None,
        "tp1_bar_ts": None,
        "status": "PENDING",
        "closed_at": None,
    }
    state.setdefault("active_signals", {})[sig_id] = sig_record
    record_triggered_setup(state, sig_id)
    if poi_id in state.get("active_pois", {}):
        state["active_pois"][poi_id]["status"] = "CONFIRMED_M5"
    return sig_record


def has_watching_pois(state: dict, pair: str | None = None) -> bool:
    for poi in state.get("active_pois", {}).values():
        if poi.get("status") == "WATCHING_M5":
            if pair is None or poi.get("pair") == pair:
                return True
    return False


def has_open_signals(state: dict, pair: str | None = None) -> bool:
    for sig in state.get("active_signals", {}).values():
        if sig.get("status") in ("PENDING", "FILLED", "TP1_HIT"):
            if pair is None or sig.get("pair") == pair:
                return True
    return False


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
) -> list[dict]:
    """
    Mengevaluasi seluruh POI 15M dan Sinyal M5 aktif untuk menghasilkan notifikasi lifecycle:
    - WATCHING_M5 -> CANCELLED_FRONTRUN / CANCELLED_INVALIDATED / EXPIRED_KZ
    - PENDING -> FILLED / CANCELLED_FRONTRUN / CANCELLED_INVALIDATED / EXPIRED_KZ
    - FILLED -> TP1_HIT / SL_HIT
    - TP1_HIT -> TP2_HIT / CLOSED_BE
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
                    if b_low <= limit_trigger:
                        touched_limit = True
                    if b_high >= tp1 and not touched_limit:
                        new_status = "CANCELLED_FRONTRUN"
                        reason = "TP1 tersentuh sebelum harga masuk Limit Zone POI"
                        break
                else:
                    if b_high >= sl or b_close > zone_high:
                        new_status = "CANCELLED_INVALIDATED"
                        reason = "Candle 15M menutup/menembus batas invalidasi POI"
                        break
                    if b_high >= limit_trigger:
                        touched_limit = True
                    if b_low <= tp1 and not touched_limit:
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
                elif l_high >= tp1 and l_low > limit_trigger and not touched_limit:
                    new_status = "CANCELLED_FRONTRUN"
                    reason = "Harga live menyentuh TP1 sebelum mengisi POI"
            else:
                if l_high >= sl:
                    new_status = "CANCELLED_INVALIDATED"
                    reason = "Harga live menembus Stop Loss POI"
                elif l_low <= tp1 and l_high < limit_trigger and not touched_limit:
                    new_status = "CANCELLED_FRONTRUN"
                    reason = "Harga live menyentuh TP1 sebelum mengisi POI"

        if new_status is None and win_info.get("kz_id") != poi.get("kz_id"):
            new_status = "EXPIRED_KZ"
            reason = "Sesi Killzone berakhir sebelum konfirmasi M5 terbentuk"

        if new_status:
            poi["status"] = new_status
            poi["closed_at"] = now_iso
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

    # 2. Evaluasi Sinyal M5 Sniper
    for sig_id, sig in state.get("active_signals", {}).items():
        if sig.get("pair") != pair or sig.get("status") not in ("PENDING", "FILLED", "TP1_HIT"):
            continue

        is_bull = sig["direction"] == "BULLISH"
        entry = float(sig["entry"])
        sl = float(sig["sl"])
        tp1 = float(sig["tp1"])
        tp2 = float(sig["tp2"])
        created_ts = pd.Timestamp(sig["created_at"])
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

        status = sig["status"]
        for bar, is_closed_bar, bar_tf in bar_items:
            b_dt = pd.Timestamp(bar["datetime"])
            b_dt_iso = b_dt.isoformat()
            b_low = float(bar["low"])
            b_high = float(bar["high"])

            if is_closed_bar:
                mark_ts = b_dt + pd.Timedelta(minutes=10 if bar_tf == 15 else 0)
                if mark_ts > last_closed_ts:
                    sig["last_closed_ts"] = mark_ts.isoformat()
                    last_closed_ts = mark_ts

            if status == "PENDING":
                if is_bull:
                    if b_high >= tp1 and b_low > entry:
                        status = "CANCELLED_FRONTRUN"
                        sig["status"] = status
                        sig["closed_at"] = now_iso
                        events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "TP1 tersentuh sebelum Limit M5 terisi"})
                        break
                    if b_low <= sl:
                        status = "CANCELLED_INVALIDATED"
                        sig["status"] = status
                        sig["closed_at"] = now_iso
                        events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "SL ditembus sebelum Entry terisi"})
                        break
                    if b_low <= entry <= b_high:
                        status = "FILLED"
                        sig["status"] = status
                        sig["filled_bar_ts"] = b_dt_iso
                        events.append({"event": "ENTRY_FILLED", "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "Harga menyentuh Limit M5"})
                else:
                    if b_low <= tp1 and b_high < entry:
                        status = "CANCELLED_FRONTRUN"
                        sig["status"] = status
                        sig["closed_at"] = now_iso
                        events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "TP1 tersentuh sebelum Limit M5 terisi"})
                        break
                    if b_high >= sl:
                        status = "CANCELLED_INVALIDATED"
                        sig["status"] = status
                        sig["closed_at"] = now_iso
                        events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "SL ditembus sebelum Entry terisi"})
                        break
                    if b_low <= entry <= b_high:
                        status = "FILLED"
                        sig["status"] = status
                        sig["filled_bar_ts"] = b_dt_iso
                        events.append({"event": "ENTRY_FILLED", "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "Harga menyentuh Limit M5"})

            elif status == "FILLED":
                if (is_bull and b_low <= sl) or (not is_bull and b_high >= sl):
                    status = "SL_HIT"
                    sig["status"] = status
                    sig["closed_at"] = now_iso
                    events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "Stop Loss tersentuh"})
                    break
                if (is_bull and b_high >= tp1) or (not is_bull and b_low <= tp1):
                    status = "TP1_HIT"
                    sig["status"] = status
                    sig["tp1_bar_ts"] = b_dt_iso
                    events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "TP1 tercapai — amankan parsial & geser SL ke Breakeven"})

            elif status == "TP1_HIT":
                tp1_ts = pd.Timestamp(sig["tp1_bar_ts"]) if sig.get("tp1_bar_ts") else None
                if (is_bull and b_high >= tp2) or (not is_bull and b_low <= tp2):
                    status = "TP2_HIT"
                    sig["status"] = status
                    sig["closed_at"] = now_iso
                    events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "TP2 / External DOL tercapai"})
                    break
                if tp1_ts is None or b_dt > tp1_ts:
                    if (is_bull and b_low <= entry) or (not is_bull and b_high >= entry):
                        status = "CLOSED_BE"
                        sig["status"] = status
                        sig["closed_at"] = now_iso
                        events.append({"event": status, "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "Sisa posisi tertutup di Breakeven setelah TP1"})
                        break

        if sig["status"] == "PENDING" and win_info.get("kz_id") != sig.get("kz_id"):
            sig["status"] = "EXPIRED_KZ"
            sig["closed_at"] = now_iso
            events.append({"event": "EXPIRED_KZ", "kind": "SIGNAL", "id": sig_id, "pair": pair, "direction": sig["direction"], "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "reason": "Sesi Killzone berakhir saat Limit M5 belum terisi"})

    _prune_terminal_records(state.get("active_pois", {}), now_utc)
    _prune_terminal_records(state.get("active_signals", {}), now_utc)
    return events
