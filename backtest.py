from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from htf_engine import analyze_htf_narrative
from ict_time import get_ict_window_info, get_trading_day_date_ny, is_forex_market_closed, is_xau_rollover_break
from lifecycle import poi_expiry_reason, signal_expiry_reason
from market_data import add_indicators, resample_to_1d, resample_to_4h
from setup_engine import scan_15m_poi, scan_m5_confirmation
from trade_sim import DEFAULT_COST, OPEN_STATUSES, CostModel, step_trade_bar

DEFAULT_CFG = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD (Spot)"}


def load_ohlc_file(path: str) -> pd.DataFrame:
    if path.lower().endswith(".json"):
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path)

    df.columns = [str(c).strip().lower() for c in df.columns]
    time_col = next((c for c in ("datetime", "timestamp", "time", "date") if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"Kolom waktu tidak ditemukan pada {path}. Kolom tersedia: {list(df.columns)}")

    df = df.rename(columns={time_col: "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna(subset=["datetime", "open", "high", "low", "close"])
        .drop_duplicates(subset=["datetime"], keep="last")
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return add_indicators(df)


def _step_trade_bar(trade: dict, bar: pd.Series, win_info: dict, cost: CostModel = DEFAULT_COST):
    status = trade["status"]
    if status not in OPEN_STATUSES:
        return

    # Aturan kedaluwarsa sama dengan live lifecycle (TTL + rollover), bukan pergantian Killzone
    if status == "PENDING":
        bar_close_utc = pd.Timestamp(bar["datetime"]).to_pydatetime().astimezone(timezone.utc) + timedelta(
            minutes=int(trade.get("bar_minutes", 5))
        )
        if trade.get("kind") == "POI_LIMIT":
            expired = poi_expiry_reason(trade, bar_close_utc)
        else:
            expired = signal_expiry_reason(trade, bar_close_utc)
        if expired:
            trade["status"] = "EXPIRED_KZ"
            return

    bar_ts = pd.Timestamp(bar["datetime"]).isoformat()
    events = step_trade_bar(
        trade,
        bar_low=float(bar["low"]),
        bar_high=float(bar["high"]),
        bar_ts=bar_ts,
        cost=cost,
    )
    if "ENTRY_FILLED" in events:
        trade["filled_at"] = bar_ts


def summarize_trades(trades: list[dict], label: str, cost: CostModel = DEFAULT_COST) -> dict:
    total_signals = len(trades)
    filled = [t for t in trades if t["status"] in ("FILLED", "TP1_HIT", "TP2_HIT", "SL_HIT", "CLOSED_BE")]
    closed = [t for t in trades if t["status"] in ("TP1_HIT", "TP2_HIT", "SL_HIT", "CLOSED_BE")]
    wins = [t for t in closed if t["pnl_r"] > 0]
    losses = [t for t in closed if t["pnl_r"] < 0]

    gross_win = sum(t["pnl_r"] for t in wins)
    gross_loss = abs(sum(t["pnl_r"] for t in losses))
    net_r = sum(t["pnl_r"] for t in closed)

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    max_consec_loss = 0
    curr_consec_loss = 0
    for t in closed:
        equity += t["pnl_r"]
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        if t["pnl_r"] < 0:
            curr_consec_loss += 1
            max_consec_loss = max(max_consec_loss, curr_consec_loss)
        else:
            curr_consec_loss = 0

    fill_rate = (len(filled) / total_signals * 100.0) if total_signals else 0.0
    winrate = (len(wins) / len(closed) * 100.0) if closed else 0.0
    expectancy = (net_r / len(closed)) if closed else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    by_session: dict[str, dict] = {}
    by_grade: dict[str, dict] = {}
    for t in closed:
        tag = t.get("session_tag", "Unknown")
        bucket = by_session.setdefault(tag, {"trades": 0, "wins": 0, "net_r": 0.0})
        bucket["trades"] += 1
        if t["pnl_r"] > 0:
            bucket["wins"] += 1
        bucket["net_r"] = round(bucket["net_r"] + t["pnl_r"], 3)

        g_key = "B (HIGH RISK)" if t.get("counter_htf") else t.get("grade_key", "A")
        gb = by_grade.setdefault(g_key, {"trades": 0, "wins": 0, "net_r": 0.0})
        gb["trades"] += 1
        if t["pnl_r"] > 0:
            gb["wins"] += 1
        gb["net_r"] = round(gb["net_r"] + t["pnl_r"], 3)

    return {
        "mode": label,
        "total_signals": total_signals,
        "filled_count": len(filled),
        "closed_count": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "cancelled_frontrun": sum(1 for t in trades if t["status"] == "CANCELLED_FRONTRUN"),
        "cancelled_invalid": sum(1 for t in trades if t["status"] == "CANCELLED_INVALIDATED"),
        "expired_kz": sum(1 for t in trades if t["status"] == "EXPIRED_KZ"),
        "fill_rate_pct": round(fill_rate, 2),
        "winrate_pct": round(winrate, 2),
        "net_r": round(net_r, 2),
        "expectancy_r": round(expectancy, 3),
        "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else "inf",
        "max_drawdown_r": round(max_dd, 2),
        "max_consec_losses": max_consec_loss,
        "spread_usd": cost.spread,
        "slippage_usd": cost.slippage,
        "by_session": by_session,
        "by_grade": by_grade,
    }


def run_backtest(
    df_15m: pd.DataFrame,
    df_5m: pd.DataFrame | None = None,
    df_4h: pd.DataFrame | None = None,
    df_1d: pd.DataFrame | None = None,
    mode: str = "both",
    cfg: dict | None = None,
    warmup_bars: int = 120,
    cost: CostModel = DEFAULT_COST,
) -> dict:
    """
    Walk-forward zero-lookahead backtester untuk membandingkan Mode 15M Limit vs Mode Hybrid M5
    menggunakan state machine & biaya spread/slippage yang sama dengan live engine.
    """
    cfg = cfg or DEFAULT_CFG
    df_15m = df_15m.sort_values("datetime").reset_index(drop=True)
    if "atr" not in df_15m.columns:
        df_15m = add_indicators(df_15m)

    if df_4h is None:
        df_4h = resample_to_4h(df_15m)
    if df_1d is None and len(df_15m) >= 96:
        df_1d = resample_to_1d(df_15m)

    if df_5m is not None:
        df_5m = df_5m.sort_values("datetime").reset_index(drop=True)
        if "atr" not in df_5m.columns:
            df_5m = add_indicators(df_5m)

    trades_limit: list[dict] = []
    seen_poi_ids: set[str] = set()

    watching_pois: dict[str, dict] = {}
    trades_m5: list[dict] = []
    seen_m5_ids: set[str] = set()

    run_limit = mode in ("both", "limit_15m")
    run_m5 = mode in ("both", "hybrid_m5") and df_5m is not None

    for idx in range(warmup_bars, len(df_15m)):
        cur_bar = df_15m.iloc[idx]
        bar_start = cur_bar["datetime"].to_pydatetime().astimezone(timezone.utc)
        now_utc = bar_start + timedelta(minutes=15)
        win_info = get_ict_window_info(now_utc)

        # 1. Update open trades pada bar [bar_start, now_utc)
        if df_5m is not None:
            m5_sub = df_5m[(df_5m["datetime"] >= pd.Timestamp(bar_start)) & (df_5m["datetime"] < pd.Timestamp(now_utc))]
            intrabar_rows = [row for _, row in m5_sub.iterrows()] or [cur_bar]
        else:
            intrabar_rows = [cur_bar]

        if run_limit:
            for tr in trades_limit:
                if tr["status"] in OPEN_STATUSES:
                    for b in intrabar_rows:
                        _step_trade_bar(tr, b, win_info, cost=cost)

        if run_m5:
            # Cek konfirmasi M5 di setiap penutupan bar M5 dalam interval 15M ini
            for m5_bar in intrabar_rows:
                m5_close_utc = m5_bar["datetime"].to_pydatetime().astimezone(timezone.utc) + timedelta(minutes=5)
                m5_win = get_ict_window_info(m5_close_utc)

                for tr in trades_m5:
                    if tr["status"] in OPEN_STATUSES:
                        _step_trade_bar(tr, m5_bar, m5_win, cost=cost)

                if not watching_pois:
                    continue

                m5_slice = df_5m[df_5m["datetime"] < pd.Timestamp(m5_close_utc)]
                for poi_id, poi in list(watching_pois.items()):
                    if poi["status"] != "WATCHING_M5":
                        continue
                    if poi_expiry_reason(poi, m5_close_utc):
                        poi["status"] = "EXPIRED_KZ"
                        continue
                    # Cek invalidasi POI pada bar M5 berjalan (Bid/Ask konsisten dengan live)
                    is_bull = poi["direction"] == "BULLISH"
                    if (is_bull and float(m5_bar["low"]) <= poi["sl"]) or (
                        not is_bull and (float(m5_bar["high"]) + cost.spread) >= poi["sl"]
                    ):
                        poi["status"] = "CANCELLED_INVALIDATED"
                        continue

                    m5_sig = scan_m5_confirmation("XAU/USD", poi, m5_slice, cfg, now_utc=m5_close_utc)
                    if m5_sig and m5_sig["signal_id"] not in seen_m5_ids:
                        seen_m5_ids.add(m5_sig["signal_id"])
                        poi["status"] = "CONFIRMED_M5"
                        risk = abs(m5_sig["entry_price"] - m5_sig["sl_price"])
                        rr_tp1 = abs(m5_sig["tp1_price"] - m5_sig["entry_price"]) / max(risk, 1e-9)
                        rr_tp2 = abs(m5_sig["tp2_price"] - m5_sig["entry_price"]) / max(risk, 1e-9)
                        trades_m5.append(
                            {
                                "id": m5_sig["signal_id"],
                                "direction": m5_sig["raw_direction"],
                                "entry": float(m5_sig["entry_price"]),
                                "sl": float(m5_sig["sl_price"]),
                                "tp1": float(m5_sig["tp1_price"]),
                                "tp2": float(m5_sig["tp2_price"]),
                                "rr_tp1": rr_tp1,
                                "rr_tp2": rr_tp2,
                                "kz_id": m5_sig["kz_id"],
                                "kind": "M5_SIGNAL",
                                "created_at": m5_sig["created_at"],
                                "trading_day": get_trading_day_date_ny(m5_close_utc).isoformat(),
                                "session_tag": m5_win["session_tag"],
                                "grade_key": m5_sig.get("grade_key", "A+"),
                                "counter_htf": bool(m5_sig.get("counter_htf", False)),
                                "status": "PENDING",
                                "pnl_r": 0.0,
                            }
                        )

        # 2. Scan POI baru hanya saat Killzone aktif & market buka
        if is_forex_market_closed(now_utc) or is_xau_rollover_break(now_utc) or not win_info["in_kz"]:
            continue

        slice_15m = df_15m.iloc[:idx + 1]
        slice_4h = df_4h[df_4h["datetime"] < pd.Timestamp(now_utc)] if df_4h is not None else None
        slice_1d = df_1d[df_1d["datetime"] < pd.Timestamp(now_utc)] if df_1d is not None else None

        htf_ctx = analyze_htf_narrative(slice_15m, df_4h=slice_4h, df_1d=slice_1d, now_utc=now_utc)
        # Batalkan POI WATCHING_M5 jika struktur 4H berbalik (konsisten dengan live lifecycle)
        bias_4h = htf_ctx.get("bias_4h")
        if run_m5 and bias_4h in ("BULLISH", "BEARISH"):
            for poi in watching_pois.values():
                if (
                    poi["status"] == "WATCHING_M5"
                    and not poi.get("counter_htf")
                    and poi["direction"] != bias_4h
                ):
                    poi["status"] = "CANCELLED_BIAS_FLIP"

        setup = scan_15m_poi("XAU/USD", slice_15m, htf_ctx, cfg, now_utc=now_utc, require_killzone=True)

        if setup.get("has_setup") and setup.get("is_fresh") and setup["setup_id"] not in seen_poi_ids:
            poi_id = setup["setup_id"]
            seen_poi_ids.add(poi_id)
            # Mode 15M Limit memakai tepi fill realistis (sentuhan pertama limit zone)
            limit_entry = float(setup.get("fill_edge", setup["entry_price"]))
            risk = abs(limit_entry - float(setup["sl_price"]))
            rr_tp1 = abs(float(setup["tp1_price"]) - limit_entry) / max(risk, 1e-9)
            rr_tp2 = abs(float(setup["tp2_price"]) - limit_entry) / max(risk, 1e-9)

            if run_limit:
                trades_limit.append(
                    {
                        "id": poi_id,
                        "direction": setup["raw_direction"],
                        "entry": limit_entry,
                        "sl": float(setup["sl_price"]),
                        "tp1": float(setup["tp1_price"]),
                        "tp2": float(setup["tp2_price"]),
                        "rr_tp1": rr_tp1,
                        "rr_tp2": rr_tp2,
                        "kz_id": setup["kz_id"],
                        "kind": "POI_LIMIT",
                        "bar_minutes": 15 if df_5m is None else 5,
                        "c3_ts": setup["c3_ts"],
                        "trading_day": get_trading_day_date_ny(now_utc).isoformat(),
                        "session_tag": setup["session_tag"],
                        "grade_key": setup.get("grade_key", "A"),
                        "counter_htf": bool(setup.get("counter_htf", False)),
                        "status": "PENDING",
                        "pnl_r": 0.0,
                    }
                )
            if run_m5:
                watching_pois[poi_id] = {
                    "poi_id": poi_id,
                    "direction": setup["raw_direction"],
                    "zone_low": float(setup["fvg_bot"]),
                    "zone_high": float(setup["fvg_top"]),
                    "sl": float(setup["sl_price"]),
                    "tp1": float(setup["tp1_price"]),
                    "tp2": float(setup["tp2_price"]),
                    "c3_ts": setup["c3_ts"],
                    "kz_id": setup["kz_id"],
                    "trading_day": get_trading_day_date_ny(now_utc).isoformat(),
                    "htf_info": setup["htf_info"],
                    "grade_key": setup.get("grade_key", "A"),
                    "counter_htf": bool(setup.get("counter_htf", False)),
                    "status": "WATCHING_M5",
                }

    results = {}
    if run_limit:
        results["limit_15m"] = summarize_trades(trades_limit, "15M Limit Zone", cost=cost)
        results["trades_limit"] = trades_limit
    if run_m5:
        results["hybrid_m5"] = summarize_trades(trades_m5, "Hybrid M5 Confirmation", cost=cost)
        results["trades_m5"] = trades_m5
    return results


def build_self_test_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menghasilkan dataset sintetis multi-hari (15M & 5M konsisten) dengan ATR realistis XAU/USD (~$3.50),
    warmup cukup (>160 bar 15M), serta skenario SSL Sweep -> CISD/MSS + FVG -> M5 Confirmation -> TP1/TP2.
    """
    start_utc = datetime(2026, 11, 15, 23, 0, tzinfo=timezone.utc)  # Minggu 18:00 NY (buka pasar Gold)
    rows_5m = []
    price = 2610.0

    # 3 hari data (~864 bar 5M = 288 bar 15M) -> setup utama muncul di hari ke-3 (18 Nov)
    for k in range(864):
        ts = start_utc + timedelta(minutes=5 * k)
        d = ts.date()

        # Osilasi realistis agar terbentuk swing high/low (~$3.5 ATR 15M) & Asia range jelas
        wave = np.sin(k * 0.22) * 0.95
        step = wave + (0.25 if k % 2 == 0 else -0.20)
        wick_pad = 1.15

        if d == datetime(2026, 11, 17).date() and 5 <= ts.hour < 18:
            # Hari sebelumnya membentuk struktur bullish tinggi lalu turun menuju akhir sesi
            step = 0.25 if ts.hour < 12 else -0.25
        elif d == datetime(2026, 11, 18).date() and 0 <= ts.hour < 5:
            # Asia range (19:00-00:00 NY = 00:00-05:00 UTC)
            step = np.sin(k * 0.45) * 0.85
        elif d == datetime(2026, 11, 18).date() and 5 <= ts.hour < 12:
            # Sesi London membentuk London High lebih tinggi (~+14) lalu turun perlahan mendekati Asia Low (tanpa menembusnya)
            step = 0.45 if ts.hour < 8 else -0.28
        elif d == datetime(2026, 11, 18).date() and ts.hour == 12:
            # 12:00-12:40 UTC turun mendekati Asia Low; 12:45-12:55 UTC sweep singkat di bawah Asia Low lalu mulai balik
            if ts.minute < 45:
                step = -0.35
            elif ts.minute == 45:
                step = -3.80
            elif ts.minute == 50:
                step = -1.80
            else:
                step = 3.20
        elif d == datetime(2026, 11, 18).date() and ts.hour == 13 and ts.minute < 15:
            # 13:00-13:10 UTC: 15M Displacement c2 naik bersih melewati CISD & Asia Low
            step = 3.20
            wick_pad = 0.25
        elif d == datetime(2026, 11, 18).date() and ts.hour == 13 and ts.minute < 30:
            # 13:15-13:25 UTC: 15M c3 bertahan tinggi meninggalkan FVG bersih
            step = 0.65
            wick_pad = 0.35
        elif d == datetime(2026, 11, 18).date() and ts.hour == 13 and 30 <= ts.minute < 45:
            # 13:30-13:45 UTC: Retrace 5M masuk ke 15M OTE FVG lalu tap & mulai memantul
            if ts.minute == 30:
                step = -4.20
            elif ts.minute == 35:
                step = -2.80
            else:
                step = 1.60
        elif d == datetime(2026, 11, 18).date() and ts.hour == 13 and ts.minute >= 45:
            # 13:45-13:55 UTC: M5 displacement FVG naik kuat keluar dari POI 15M
            if ts.minute == 45:
                step = 1.10
            elif ts.minute == 50:
                step = 3.10
            else:
                step = 1.40
            wick_pad = 0.20
        elif d == datetime(2026, 11, 18).date() and ts.hour == 14:
            # 14:00-14:55 UTC: Retest M5 FVG di 14:00 lalu rally menembus TP1 & TP2
            if ts.minute == 0:
                step = -2.20
            elif ts.minute == 5:
                step = 1.60
            else:
                step = 1.55

        o = price
        c = o + step
        h = max(o, c) + wick_pad
        l = min(o, c) - wick_pad
        rows_5m.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        price = c

    df_5m = pd.DataFrame(rows_5m)
    df_15m = (
        df_5m.set_index("datetime")
        .resample("15min")
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        .dropna()
        .reset_index()
    )
    return add_indicators(df_15m), add_indicators(df_5m)


def _print_summary(res: dict):
    for key in ("limit_15m", "hybrid_m5"):
        if key not in res:
            continue
        s = res[key]
        print(f"\n=== {s['mode']} (Spread ${s['spread_usd']:.2f} | Slippage ${s['slippage_usd']:.2f}) ===")
        print(
            f"Sinyal: {s['total_signals']} | Filled: {s['filled_count']} ({s['fill_rate_pct']}%) | "
            f"Closed: {s['closed_count']} | Win: {s['wins']} | Loss: {s['losses']}"
        )
        print(
            f"Winrate: {s['winrate_pct']}% | Net R: {s['net_r']}R | "
            f"Expectancy: {s['expectancy_r']}R | PF: {s['profit_factor']} | MaxDD: {s['max_drawdown_r']}R"
        )
        print(
            f"Batal -> Front-run: {s['cancelled_frontrun']} | Invalid: {s['cancelled_invalid']} | "
            f"Expired KZ: {s['expired_kz']}"
        )
        if s["by_session"]:
            print("Per Sesi:", s["by_session"])
        if s.get("by_grade"):
            print("Per Grade:", s["by_grade"])


def main():
    parser = argparse.ArgumentParser(description="Walk-Forward Backtester ICT Hybrid XAU/USD")
    parser.add_argument("--csv-15m", help="Path ke file CSV/JSON candle 15M XAU/USD")
    parser.add_argument("--csv-5m", help="Path ke file CSV/JSON candle 5M XAU/USD (untuk Mode Hybrid M5)")
    parser.add_argument("--csv-4h", help="Opsional: Path CSV/JSON candle 4H")
    parser.add_argument("--csv-1d", help="Opsional: Path CSV/JSON candle 1D")
    parser.add_argument("--mode", choices=["both", "limit_15m", "hybrid_m5"], default="both")
    parser.add_argument("--warmup", type=int, default=120, help="Jumlah bar 15M pemanasan awal")
    parser.add_argument("--spread", type=float, default=DEFAULT_COST.spread, help="Spread broker USD/oz (default Exness)")
    parser.add_argument("--slippage", type=float, default=DEFAULT_COST.slippage, help="Slippage stop order USD/oz")
    parser.add_argument("--self-test", action="store_true", help="Jalankan simulasi pada dataset sintetis")
    args = parser.parse_args()

    cost = CostModel(spread=args.spread, slippage=args.slippage)

    if args.self_test:
        df_15m, df_5m = build_self_test_datasets()
        res = run_backtest(df_15m, df_5m=df_5m, mode="both", warmup_bars=120, cost=cost)
        _print_summary(res)
        return

    if not args.csv_15m:
        parser.error("--csv-15m wajib diisi kecuali menggunakan --self-test.")

    df_15m = load_ohlc_file(args.csv_15m)
    df_5m = load_ohlc_file(args.csv_5m) if args.csv_5m else None
    df_4h = load_ohlc_file(args.csv_4h) if args.csv_4h else None
    df_1d = load_ohlc_file(args.csv_1d) if args.csv_1d else None

    res = run_backtest(
        df_15m,
        df_5m=df_5m,
        df_4h=df_4h,
        df_1d=df_1d,
        mode=args.mode,
        warmup_bars=args.warmup,
        cost=cost,
    )
    _print_summary(res)


if __name__ == "__main__":
    main()
