import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

import bot


def make_candles(
    start_utc: datetime,
    bars: int,
    base_price: float = 2620.0,
    drift: float = 0.0,
    spread: float = 2.0,
) -> pd.DataFrame:
    rows = []
    price = base_price
    for idx in range(bars):
        ts = start_utc + timedelta(minutes=15 * idx)
        o = price
        c = price + drift + (0.4 if idx % 2 == 0 else -0.2)
        h = max(o, c) + spread * 0.5
        l = min(o, c) - spread * 0.5
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        price = c
    return pd.DataFrame(rows)


def build_bullish_smc_dataset(
    now_utc: datetime,
    fvg_zone_mode: str = "ote",
    include_live_bar: bool = True,
    htf_high_cap: float = 2626.0,
    struct_swing_high: float = 2625.0,
) -> pd.DataFrame:
    """
    Membuat dataset 15M sintetis 400 bar dengan struktur 1H Bullish yang jelas,
    lalu di action window 15M membentuk SSL Sweep + Displacement FVG.
    """
    total_closed = 399
    first_closed_start = now_utc - timedelta(minutes=15 * total_closed)
    minute_aligned = (first_closed_start.minute // 15) * 15
    first_closed_start = first_closed_start.replace(minute=minute_aligned, second=0, microsecond=0)

    rows = []
    price = 2590.0
    # ~331 bar tren naik halus; bisa membentuk puncak 1H awal di htf_high_cap
    early_bars = total_closed - 68
    for idx in range(early_bars):
        ts = first_closed_start + timedelta(minutes=15 * idx)
        step = 0.25 if idx % 4 != 0 else -0.35
        o = price
        c = price + step
        h = max(o, c) + 0.9
        l = min(o, c) - 0.9
        if idx == early_bars - 25:
            h = max(h, htf_high_cap)
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        price = c

    # 60 bar struct_15m: swing low ~ 2602.0, swing high ~ struct_swing_high
    struct_base_idx = len(rows)
    peak = struct_swing_high - 1.0
    cycle_closes = [
        2614.0, 2617.0, 2621.0, peak - 0.5, peak, 2622.0, 2618.0, 2614.0, 2610.0, 2606.0,
        2603.5, 2605.0, 2609.0, 2613.0, 2617.0, 2620.0, peak - 1.5, 2621.0, 2617.0, 2612.0,
    ]
    prev_c = 2612.0
    for k in range(60):
        ts = first_closed_start + timedelta(minutes=15 * (struct_base_idx + k))
        c = cycle_closes[k % len(cycle_closes)]
        o = prev_c
        h = max(o, c) + (1.0 if abs(c - peak) < 0.2 else 0.7)
        l = min(o, c) - (1.5 if abs(c - 2603.5) < 0.2 else 0.7)
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        prev_c = c

    # 8 bar action_15m: membentuk micro Lower High (2609.5) lalu sweep < 2602.0 ke 2597.0
    act_start = len(rows)
    if fvg_zone_mode == "ote":
        action_bars = [
            (2610.0, 2610.5, 2606.5, 2607.0),
            (2607.0, 2609.5, 2606.0, 2608.5),
            (2608.5, 2608.8, 2603.5, 2604.0),
            (2604.0, 2604.5, 2597.0, 2602.0),  # bull_origin_idx (2597.0)
            (2602.0, 2602.5, 2601.0, 2602.2),  # c1: high = 2602.5
            (2602.2, 2614.5, 2602.0, 2614.0),  # c2: strong bullish displacement
            (2614.0, 2619.0, 2607.0, 2617.0),  # c3: low = 2607.0 -> FVG [2602.5..2607.0]
            (2617.0, 2617.5, 2612.0, 2613.5),
        ]
    elif fvg_zone_mode == "shallow":
        # Leg low = 2597.0, leg high = 2620.0 -> Fib 0.50 = 2608.5, Fib 0.618 = 2605.79
        # FVG [2606.5 - 2611.0] -> masuk Discount >= 0.50 namun Non-OTE (> 2605.79)
        action_bars = [
            (2610.0, 2610.5, 2606.5, 2607.0),
            (2607.0, 2609.5, 2606.0, 2608.5),
            (2608.5, 2608.8, 2603.5, 2604.0),
            (2604.0, 2604.5, 2597.0, 2602.5),  # bull_origin_idx (2597.0)
            (2602.5, 2606.5, 2602.0, 2606.0),  # c1: high = 2606.5
            (2606.0, 2616.5, 2605.5, 2616.0),  # c2: displacement
            (2616.0, 2620.0, 2611.0, 2618.5),  # c3: low = 2611.0 -> FVG [2606.5..2611.0]
            (2618.5, 2619.0, 2614.0, 2615.0),
        ]
    else:
        # 'premium': seluruh FVG di atas Fib 0.50 (tanpa FVG kedua di bawahnya)
        action_bars = [
            (2610.0, 2610.5, 2606.5, 2607.0),
            (2607.0, 2609.5, 2606.0, 2608.5),
            (2608.5, 2608.8, 2603.5, 2604.0),
            (2604.0, 2604.5, 2597.0, 2602.5),
            (2602.5, 2610.5, 2602.0, 2604.5),  # c1: body kecil 2.0 (bukan displacement), high = 2610.5
            (2604.5, 2618.5, 2604.0, 2618.0),  # c2: displacement
            (2618.0, 2620.0, 2614.0, 2619.0),  # c3: low = 2614.0 -> satu-satunya FVG [2610.5..2614.0]
            (2619.0, 2619.5, 2615.5, 2616.5),
        ]

    for j, (o, h, l, c) in enumerate(action_bars):
        ts = first_closed_start + timedelta(minutes=15 * (act_start + j))
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})

    if include_live_bar:
        live_ts = first_closed_start + timedelta(minutes=15 * len(rows))
        rows.append({"datetime": live_ts, "open": 2613.5, "high": 2614.0, "low": 2611.5, "close": 2612.5})

    df = pd.DataFrame(rows)
    return bot.add_indicators(df)


def build_bearish_smc_dataset(now_utc: datetime) -> pd.DataFrame:
    """Dataset 15M sintetis 400 bar untuk skenario Bearish BSL Sweep + OTE FVG."""
    total_closed = 399
    first_closed_start = now_utc - timedelta(minutes=15 * total_closed)
    minute_aligned = (first_closed_start.minute // 15) * 15
    first_closed_start = first_closed_start.replace(minute=minute_aligned, second=0, microsecond=0)

    rows = []
    price = 2670.0
    for idx in range(total_closed - 68):
        ts = first_closed_start + timedelta(minutes=15 * idx)
        step = -0.25 if idx % 4 != 0 else 0.35
        o = price
        c = price + step
        h = max(o, c) + 0.9
        l = min(o, c) - 0.9
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        price = c

    struct_base_idx = len(rows)
    cycle_closes = [
        2618.0, 2614.0, 2610.0, 2606.5, 2605.0, 2608.0, 2612.0, 2616.0, 2620.0, 2624.0,
        2626.5, 2624.0, 2620.0, 2616.0, 2612.0, 2609.0, 2607.0, 2609.0, 2613.0, 2618.0,
    ]
    prev_c = 2620.0
    for k in range(60):
        ts = first_closed_start + timedelta(minutes=15 * (struct_base_idx + k))
        c = cycle_closes[k % len(cycle_closes)]
        o = prev_c
        h = max(o, c) + (1.5 if abs(c - 2626.5) < 0.2 else 0.7)
        l = min(o, c) - (1.0 if abs(c - 2605.0) < 0.2 else 0.7)
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        prev_c = c

    act_start = len(rows)
    action_bars = [
        (2620.0, 2623.5, 2619.5, 2623.0),
        (2623.0, 2624.0, 2620.5, 2621.5),
        (2621.5, 2626.5, 2621.2, 2626.0),
        (2626.0, 2633.0, 2625.5, 2628.0),  # bear_origin_idx (BSL sweep > 2628)
        (2628.0, 2629.0, 2627.5, 2627.8),  # c1: low = 2627.5
        (2627.8, 2628.0, 2615.5, 2616.0),  # c2: strong bearish displacement
        (2616.0, 2623.0, 2611.0, 2613.0),  # c3: high = 2623.0 -> FVG [2623.0..2627.5]
        (2613.0, 2618.0, 2612.5, 2616.5),
    ]
    for j, (o, h, l, c) in enumerate(action_bars):
        ts = first_closed_start + timedelta(minutes=15 * (act_start + j))
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})

    live_ts = first_closed_start + timedelta(minutes=15 * len(rows))
    rows.append({"datetime": live_ts, "open": 2616.5, "high": 2618.5, "low": 2616.0, "close": 2617.5})

    df = pd.DataFrame(rows)
    return bot.add_indicators(df)


class TestForexBot(unittest.TestCase):
    def test_killzone_and_wib_active_window_est_and_edt(self):
        nov_ny_kz = datetime(2026, 11, 16, 12, 30, tzinfo=timezone.utc)  # 07:30 NY, 19:30 WIB
        in_kz, label = bot.is_in_ict_killzone(nov_ny_kz)
        self.assertTrue(in_kz)
        self.assertIn("NY Killzone", label)
        self.assertTrue(bot.is_in_wib_active_window(nov_ny_kz))

        nov_ldn_kz = datetime(2026, 11, 16, 8, 0, tzinfo=timezone.utc)  # 03:00 NY, 15:00 WIB
        in_kz_ldn, label_ldn = bot.is_in_ict_killzone(nov_ldn_kz)
        self.assertTrue(in_kz_ldn)
        self.assertIn("London Killzone", label_ldn)
        self.assertFalse(bot.is_in_wib_active_window(nov_ldn_kz))

        self.assertTrue(bot.is_in_wib_active_window(datetime(2026, 11, 16, 20, 59, tzinfo=timezone.utc)))
        self.assertFalse(bot.is_in_wib_active_window(datetime(2026, 11, 16, 21, 0, tzinfo=timezone.utc)))

        jul_ny_kz = datetime(2026, 7, 15, 11, 15, tzinfo=timezone.utc)  # EDT: 07:15 NY, 18:15 WIB
        in_kz_jul, _ = bot.is_in_ict_killzone(jul_ny_kz)
        self.assertTrue(in_kz_jul)
        self.assertFalse(bot.is_in_wib_active_window(jul_ny_kz))

    def test_market_closed_and_rollover_break(self):
        self.assertFalse(bot.is_forex_market_closed(datetime(2026, 11, 20, 21, 59, tzinfo=timezone.utc)))
        self.assertTrue(bot.is_forex_market_closed(datetime(2026, 11, 20, 22, 0, tzinfo=timezone.utc)))
        self.assertTrue(bot.is_forex_market_closed(datetime(2026, 11, 22, 21, 59, tzinfo=timezone.utc)))
        self.assertFalse(bot.is_forex_market_closed(datetime(2026, 11, 22, 22, 0, tzinfo=timezone.utc)))
        self.assertFalse(bot.is_xau_rollover_break(datetime(2026, 11, 22, 22, 30, tzinfo=timezone.utc)))

        mon_rollover = datetime(2026, 11, 16, 22, 30, tzinfo=timezone.utc)
        self.assertFalse(bot.is_forex_market_closed(mon_rollover))
        self.assertTrue(bot.is_xau_rollover_break(mon_rollover))

    def test_state_persistence_fifo_ordered(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "triggered_setups.json")
            with patch.object(bot, "STATE_FILE", state_path):
                ids = [f"XAU/USD_BULL_FVG_{i:04d}" for i in range(250)]
                bot.save_bot_state(ids, "OPEN")
                loaded, status = bot.load_bot_state()
                self.assertEqual(status, "OPEN")
                self.assertEqual(len(loaded), 200)
                self.assertEqual(loaded, ids[-200:])

                updated = bot.record_triggered_setup(loaded, "XAU/USD_BULL_FVG_0250")
                self.assertEqual(updated[-1], "XAU/USD_BULL_FVG_0250")
                self.assertEqual(len(updated), 200)

                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump(["OLD_1", "OLD_2", "OLD_1"], f)
                old_loaded, old_status = bot.load_bot_state()
                self.assertEqual(old_loaded, ["OLD_1", "OLD_2"])
                self.assertEqual(old_status, "UNKNOWN")

    def test_split_closed_and_live_timestamp_based(self):
        start = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
        df = make_candles(start, 4)
        closed_df, live, has_live = bot.split_closed_and_live(df, 15, datetime(2026, 11, 16, 12, 50, tzinfo=timezone.utc))
        self.assertTrue(has_live)
        self.assertEqual(len(closed_df), 3)
        self.assertEqual(live["datetime"], start + timedelta(minutes=45))

        closed_df2, live2, has_live2 = bot.split_closed_and_live(df, 15, datetime(2026, 11, 16, 13, 0, 5, tzinfo=timezone.utc))
        self.assertFalse(has_live2)
        self.assertEqual(len(closed_df2), 4)
        self.assertEqual(live2["datetime"], start + timedelta(minutes=45))

    def test_analyze_htf_1h_zone_synced_and_whipsaw_neutral(self):
        now_utc = datetime(2026, 11, 16, 14, 5, tzinfo=timezone.utc)
        df = build_bullish_smc_dataset(now_utc, fvg_zone_mode="ote", include_live_bar=True)
        htf = bot.analyze_htf_1h(df, now_utc=now_utc)
        self.assertIn(htf["bias"], ("BULLISH", "BEARISH", "NEUTRAL"))
        live_price = float(df.sort_values("datetime").iloc[-1]["close"])
        expected_zone = "DISCOUNT" if live_price <= htf["eq"] else "PREMIUM"
        self.assertEqual(htf["zone"], expected_zone)

        # Outside bar dua arah pada 1H menghasilkan NEUTRAL (1H Whipsaw) alih-alih EMA50 Trend
        df_whip = df.copy()
        df_whip.loc[df_whip.index[-3], "high"] = 2635.0
        htf_whip = bot.analyze_htf_1h(df_whip, now_utc=now_utc)
        self.assertEqual(htf_whip["bias"], "NEUTRAL")
        self.assertEqual(htf_whip["model"], "1H Whipsaw")

    def test_fib_levels_and_bullish_ote_aplus_and_killzone_gate(self):
        cfg = bot.PORTFOLIO["XAU/USD"]
        now_kz = datetime(2026, 11, 16, 14, 5, tzinfo=timezone.utc)
        df = build_bullish_smc_dataset(now_kz, fvg_zone_mode="ote", include_live_bar=True)

        setup = bot.generate_trade_setup("XAU/USD", df, cfg, now_utc=now_kz)
        self.assertTrue(setup["has_setup"], f"Expected setup, got: {setup}")
        self.assertTrue(setup["grade"].startswith("A+ NY Killzone"))
        self.assertIn("OTE", setup["fib_info"])
        self.assertIn("_BULL_FVG_", setup["setup_id"])

        entry_val = float(setup["entry_val"])
        self.assertGreaterEqual(entry_val, 2601.70)
        self.assertLessEqual(entry_val, 2605.41)

        # Geser 1 candle maju (tanpa mengubah FVG) -> setup_id wajib tetap identik
        next_ts = df.iloc[-1]["datetime"] + timedelta(minutes=15)
        extra_row = pd.DataFrame([{"datetime": next_ts, "open": 2612.5, "high": 2614.5, "low": 2611.0, "close": 2613.0}])
        df_shifted = bot.add_indicators(pd.concat([df, extra_row], ignore_index=True))
        setup_shifted = bot.generate_trade_setup("XAU/USD", df_shifted, cfg, now_utc=now_kz + timedelta(minutes=15))
        self.assertTrue(setup_shifted["has_setup"])
        self.assertEqual(setup["setup_id"], setup_shifted["setup_id"])

        # Di luar Killzone harus diabaikan
        now_out_kz = datetime(2026, 11, 16, 17, 5, tzinfo=timezone.utc)
        df_out = build_bullish_smc_dataset(now_out_kz, fvg_zone_mode="ote", include_live_bar=True)
        setup_out = bot.generate_trade_setup("XAU/USD", df_out, cfg, now_utc=now_out_kz)
        self.assertFalse(setup_out["has_setup"])
        self.assertIsNone(setup_out["setup_id"])
        self.assertIn("Di Luar ICT Killzone", setup_out["note"])

    def test_bearish_ote_aplus_in_london_killzone(self):
        cfg = bot.PORTFOLIO["XAU/USD"]
        now_ldn = datetime(2026, 11, 16, 8, 5, tzinfo=timezone.utc)
        df = build_bearish_smc_dataset(now_ldn)
        setup = bot.generate_trade_setup("XAU/USD", df, cfg, now_utc=now_ldn)
        self.assertTrue(setup["has_setup"], f"Expected bearish setup, got: {setup}")
        self.assertEqual(setup["direction"], "SELL LIMIT 🔴")
        self.assertTrue(setup["grade"].startswith("A+ London Killzone"))
        self.assertIn("_BEAR_FVG_", setup["setup_id"])
        entry_val = float(setup["entry_val"])
        self.assertGreaterEqual(entry_val, 2624.59)
        self.assertLessEqual(entry_val, 2628.30)

    def test_fib_opsi_b_bgrade_and_premium_rejection(self):
        cfg = bot.PORTFOLIO["XAU/USD"]
        now_kz = datetime(2026, 11, 16, 14, 5, tzinfo=timezone.utc)

        # Swing high 2629.0 memberi R:R >= 1:1.3 untuk entry di 0.50 (2608.5)
        df_shallow = build_bullish_smc_dataset(
            now_kz, fvg_zone_mode="shallow", include_live_bar=True, htf_high_cap=2632.0, struct_swing_high=2629.0
        )
        setup_shallow = bot.generate_trade_setup("XAU/USD", df_shallow, cfg, now_utc=now_kz)
        self.assertTrue(setup_shallow["has_setup"], f"Expected B-Grade setup, got: {setup_shallow}")
        self.assertTrue(setup_shallow["grade"].startswith("B-Grade"))
        self.assertLessEqual(float(setup_shallow["entry_val"]), 2608.51)

        df_prem = build_bullish_smc_dataset(
            now_kz, fvg_zone_mode="premium", include_live_bar=True, htf_high_cap=2632.0, struct_swing_high=2629.0
        )
        setup_prem = bot.generate_trade_setup("XAU/USD", df_prem, cfg, now_utc=now_kz)
        self.assertFalse(setup_prem["has_setup"])

    def test_historical_front_run_and_same_bar_bounce_rejected(self):
        cfg = bot.PORTFOLIO["XAU/USD"]
        now_kz = datetime(2026, 11, 16, 14, 5, tzinfo=timezone.utc)

        # htf_high_cap=2635 menjaga 1H tidak menjadi whipsaw saat 15M bar menyentuh TP1 (2623.7)
        df = build_bullish_smc_dataset(now_kz, fvg_zone_mode="ote", include_live_bar=True, htf_high_cap=2635.0)
        df.loc[df.index[-2], "high"] = 2625.0
        df = bot.add_indicators(df)
        setup = bot.generate_trade_setup("XAU/USD", df, cfg, now_utc=now_kz)
        self.assertFalse(setup["has_setup"])
        self.assertIn("Front-run", setup["note"])

        # Same-candle touch entry + bounce kuat > fvg_top -> already_used
        df2 = build_bullish_smc_dataset(now_kz, fvg_zone_mode="ote", include_live_bar=True)
        df2.loc[df2.index[-2], "low"] = 2603.5
        df2.loc[df2.index[-2], "close"] = 2616.0
        df2 = bot.add_indicators(df2)
        setup2 = bot.generate_trade_setup("XAU/USD", df2, cfg, now_utc=now_kz)
        self.assertFalse(setup2["has_setup"])

    def test_anti_bull_trap_bos_rejected(self):
        cfg = bot.PORTFOLIO["XAU/USD"]
        now_kz = datetime(2026, 11, 16, 14, 5, tzinfo=timezone.utc)
        df = build_bullish_smc_dataset(now_kz, fvg_zone_mode="ote", include_live_bar=True, htf_high_cap=2635.0)
        # Ubah bar origin agar TIDAK sweep SSL (>2602), lalu bar c3 tembus > swing_high (2623.7)
        # tetapi bar terakhir (last_closed) berbalik close < swing_high (Bull Trap!)
        df.loc[df.index[-7], "low"] = 2602.5
        df.loc[df.index[-6], "low"] = 2602.5
        df.loc[df.index[-5], "low"] = 2602.5
        df.loc[df.index[-4], "high"] = 2626.0
        df.loc[df.index[-4], "close"] = 2625.0
        df.loc[df.index[-2], "high"] = 2625.5
        df.loc[df.index[-2], "close"] = 2619.0
        df = bot.add_indicators(df)
        setup = bot.generate_trade_setup("XAU/USD", df, cfg, now_utc=now_kz)
        self.assertFalse(setup["has_setup"])

    def test_main_loop_wib_killzone_and_market_open_close_gating(self):
        sent_messages = []

        def _fake_send(msg):
            sent_messages.append(msg)

        def _run_one_cycle(now_dt, initial_status="OPEN", event_name="workflow_dispatch", has_setup=True):
            sent_messages.clear()
            bot.STOP_EVENT.clear()
            df_dummy = bot.add_indicators(make_candles(now_dt - timedelta(hours=50), 200))

            def _fake_setup(pair, df, cfg, now_utc=None):
                in_kz, kz_name = bot.is_in_ict_killzone(now_utc)
                if has_setup and in_kz:
                    return {
                        "has_setup": True,
                        "direction": "BUY LIMIT 🟢",
                        "grade": f"A+ {kz_name}",
                        "order": f"BUY LIMIT 🟢 [A+ {kz_name}]",
                        "entry_val": "2603.49",
                        "fvg_zone": "2602.50 - 2607.00",
                        "fib_info": "OTE 0.705 (0.618-0.786) | Ext -0.272: 2624.98",
                        "fib_tag": "OTE 0.705 (0.618-0.786)",
                        "fib_ext": "2624.98 (-0.272)",
                        "sl": "2596.00 (-75 Pips)",
                        "tp1": "2626.00 (+225 Pips • 1:3.0R)",
                        "tp2": "2635.00 (+315 Pips • 1:4.2R)",
                        "range_15m": "2602.00 - 2625.00",
                        "setup_id": "XAU/USD_BULL_FVG_20261116_0800",
                        "is_fresh": True,
                        "htf_info": "BULLISH (DISCOUNT • SSL Sweep)",
                        "note": "SSL Sweep + MSS",
                    }
                return {
                    "has_setup": False,
                    "order": "WAIT / NO SETUP ⚪",
                    "range_15m": "2602.00 - 2625.00",
                    "setup_id": None,
                    "is_fresh": False,
                    "htf_info": "BULLISH (DISCOUNT • SSL Sweep)",
                    "note": "Di luar Killzone",
                }

            class _FakeDatetime(datetime):
                @classmethod
                def now(cls, tz=None):
                    return now_dt if tz else now_dt.replace(tzinfo=None)

            def _stop_after_wait(timeout=None):
                bot.STOP_EVENT.set()
                return True

            with tempfile.TemporaryDirectory() as tmpdir:
                state_path = os.path.join(tmpdir, "triggered_setups.json")
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump({"market_status": initial_status, "triggered_setups": []}, f)

                with patch.object(bot, "STATE_FILE", state_path), \
                     patch.object(bot, "GITHUB_EVENT_NAME", event_name), \
                     patch.object(bot, "datetime", _FakeDatetime), \
                     patch.object(bot, "fetch_twelve_data", return_value=df_dummy), \
                     patch.object(bot, "generate_trade_setup", side_effect=_fake_setup), \
                     patch.object(bot, "send_telegram", side_effect=_fake_send), \
                     patch.object(bot.STOP_EVENT, "wait", side_effect=_stop_after_wait):
                    bot.main()
                with open(state_path, "r", encoding="utf-8") as f:
                    saved_state = json.load(f)
                return list(sent_messages), saved_state

        # 1. Luar Killzone + Luar WIB (02:00 UTC = 09:00 WIB) -> 0 pesan (bahkan saat manual start!)
        msgs, _ = _run_one_cycle(datetime(2026, 11, 16, 2, 0, tzinfo=timezone.utc), "OPEN", "workflow_dispatch")
        self.assertEqual(len(msgs), 0)

        # 2. Dalam London Killzone (08:00 UTC = 15:00 WIB) -> kirim sinyal saja, TIDAK kirim dashboard/startup!
        msgs, state = _run_one_cycle(datetime(2026, 11, 16, 8, 0, tzinfo=timezone.utc), "OPEN", "workflow_dispatch")
        self.assertEqual(len(msgs), 1)
        self.assertIn("BUY LIMIT", msgs[0])
        self.assertIn("XAU/USD_BULL_FVG_20261116_0800", state["triggered_setups"])

        # 3. Dalam WIB aktif (18:00 UTC = 01:00 WIB) + Luar Killzone -> hanya dashboard 3-jam, tidak kirim sinyal
        msgs, _ = _run_one_cycle(datetime(2026, 11, 16, 18, 0, tzinfo=timezone.utc), "OPEN", "repository_dispatch")
        self.assertEqual(len(msgs), 1)
        self.assertIn("OUTLOOK XAU/USD", msgs[0])

        # 4. Market Close (Jumat 22:00 UTC = Sabtu 05:00 WIB, di luar WIB & Killzone) -> tetap kirim 1x Market Close!
        msgs, state = _run_one_cycle(datetime(2026, 11, 20, 22, 0, tzinfo=timezone.utc), "OPEN", "repository_dispatch")
        self.assertEqual(len(msgs), 1)
        self.assertIn("PASAR XAU/USD TUTUP", msgs[0])
        self.assertEqual(state["market_status"], "CLOSED")

        # 5. Market Open (Minggu 22:00 UTC = Senin 05:00 WIB, di luar WIB & Killzone) -> tetap kirim 1x Market Open!
        msgs, state = _run_one_cycle(datetime(2026, 11, 22, 22, 0, tzinfo=timezone.utc), "CLOSED", "repository_dispatch")
        self.assertEqual(len(msgs), 1)
        self.assertIn("MARKET OPEN", msgs[0])
        self.assertEqual(state["market_status"], "OPEN")

    def test_alert_formatting_includes_fib_and_escapes_html(self):
        now_kz = datetime(2026, 11, 16, 14, 5, tzinfo=timezone.utc)
        setup = {
            "direction": "BUY LIMIT 🟢",
            "grade": "A+ NY Killzone 🔥",
            "htf_info": "BULLISH (DISCOUNT • SSL Sweep & BOS)",
            "entry_val": "2603.49",
            "fvg_zone": "2602.50 - 2607.00",
            "fib_info": "OTE 0.705 (0.618-0.786) | Ext -0.272: 2624.98",
            "fib_tag": "OTE 0.705 (0.618-0.786)",
            "fib_ext": "2624.98 (-0.272)",
            "sl": "2596.00 (-75 Pips)",
            "tp1": "2626.00 (+225 Pips • 1:3.0R)",
            "tp2": "2635.00 (+315 Pips • 1:4.2R)",
            "note": "SSL Sweep @ 2597.00 + MSS (<20%)",
        }
        msg = bot.build_single_shot_alert("XAU/USD", setup, now_kz)
        self.assertIn("<b>Entry Limit:</b> <code>2603.49</code>", msg)
        self.assertIn("<pre>", msg)
        self.assertIn("FVG  : 2602.50 - 2607.00", msg)
        self.assertIn("Fib  : OTE 0.705 (0.618-0.786)", msg)
        self.assertIn("Ext  : 2624.98 (-0.272)", msg)
        self.assertIn("SL   : 2596.00 (-75 Pips)", msg)
        self.assertIn("TP 1 : 2626.00 (+225 Pips • 1:3.0R)", msg)
        self.assertIn("TP 2 : 2635.00 (+315 Pips • 1:4.2R)", msg)
        self.assertIn("&amp; BOS", msg)
        self.assertIn("&lt;20%", msg)

    def test_dashboard_formatting_clean_and_escaped(self):
        now_wib_active = datetime(2026, 11, 16, 14, 5, tzinfo=timezone.utc)
        df = bot.add_indicators(make_candles(now_wib_active - timedelta(hours=10), 40))

        wait_cache = {
            "XAU/USD": {
                "has_setup": False,
                "order": "WAIT / NO SETUP ⚪",
                "range_15m": "2602.00 - 2625.00",
                "htf_info": "BULLISH (DISCOUNT • 1H BOS)",
                "note": "Menunggu sweep & displacement (<20% range)",
            }
        }
        wait_msg = bot.build_actionable_dashboard({"XAU/USD": df}, wait_cache, now_utc=now_wib_active)
        self.assertIn("OUTLOOK XAU/USD", wait_msg)
        self.assertIn("<code>21:05 WIB</code>", wait_msg)
        self.assertIn("<pre>", wait_msg)
        self.assertIn("Status  : WAIT / NO SETUP ⚪", wait_msg)
        self.assertIn("Bias 1H : BULLISH (DISCOUNT • 1H BOS)", wait_msg)
        self.assertIn("&lt;20% range", wait_msg)

        active_cache = {
            "XAU/USD": {
                "has_setup": True,
                "order": "BUY LIMIT 🟢 [A+ NY Killzone 🔥]",
                "entry_val": "2603.49",
                "range_15m": "2602.00 - 2625.00",
                "fvg_zone": "2602.50 - 2607.00",
                "fib_tag": "OTE 0.705 (0.618-0.786)",
                "fib_ext": "2624.98 (-0.272)",
                "sl": "2596.00 (-75 Pips)",
                "tp1": "2626.00 (+225 Pips • 1:3.0R)",
                "htf_info": "BULLISH (DISCOUNT • SSL Sweep)",
                "note": "SSL Sweep @ 2597.00 + MSS",
            }
        }
        active_msg = bot.build_actionable_dashboard({"XAU/USD": df}, active_cache, now_utc=now_wib_active)
        self.assertIn("<code>2603.49</code>", active_msg)
        self.assertIn("Fib     : OTE 0.705 (0.618-0.786)", active_msg)
        self.assertIn("Ext     : 2624.98 (-0.272)", active_msg)


if __name__ == "__main__":
    unittest.main()
