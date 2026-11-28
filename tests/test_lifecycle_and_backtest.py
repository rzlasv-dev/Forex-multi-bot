import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import pandas as pd

import backtest
import ict_time
import lifecycle
import market_data


class TestLifecycleAndBacktest(unittest.TestCase):
    def test_state_v1_to_v2_migration_and_atomic_save(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "triggered_setups.json")

            # Format list lama
            with open(path, "w", encoding="utf-8") as f:
                json.dump(["OLD_1", "OLD_2", "OLD_1"], f)
            s1 = lifecycle.load_bot_state(path)
            self.assertEqual(s1["triggered_setups"], ["OLD_1", "OLD_2"])
            self.assertEqual(s1["market_status"], "UNKNOWN")

            # Simpan v2 & reload
            s1["market_status"] = "OPEN"
            lifecycle.save_bot_state(s1, path)
            s2 = lifecycle.load_bot_state(path)
            self.assertEqual(s2["schema_version"], 2)
            self.assertEqual(s2["market_status"], "OPEN")
            self.assertIsNotNone(s2["last_updated_utc"])

    def test_poi_lifecycle_frontrun_invalidated_and_kz_expired(self):
        base_t = datetime(2026, 11, 18, 13, 15, tzinfo=timezone.utc)
        win_ny = ict_time.get_ict_window_info(datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc))

        def _make_poi():
            return {
                "poi_id": "XAU/USD_POI_BULL_1",
                "pair": "XAU/USD",
                "direction": "BULLISH",
                "zone_low": 2610.0,
                "zone_high": 2615.0,
                "limit_low": 2611.0,
                "limit_high": 2612.5,
                "entry": 2611.0,
                "sl": 2605.0,
                "tp1": 2630.0,
                "tp2": 2640.0,
                "c3_ts": base_t.isoformat(),
                "kz_id": win_ny["kz_id"],
                "status": "WATCHING_M5",
            }

        # 1. Front-run TP1 sebelum menyentuh limit_high (2612.5)
        state_fr = lifecycle.default_bot_state()
        state_fr["active_pois"]["XAU/USD_POI_BULL_1"] = _make_poi()
        df_fr = pd.DataFrame([
            {"datetime": base_t, "open": 2615.0, "high": 2620.0, "low": 2615.0, "close": 2619.0},
            {"datetime": base_t + timedelta(minutes=15), "open": 2619.0, "high": 2631.0, "low": 2618.0, "close": 2629.0},
        ])
        evs_fr = lifecycle.evaluate_lifecycle(
            state_fr, "XAU/USD", df_fr, None, win_ny, now_utc=base_t + timedelta(minutes=30)
        )
        self.assertEqual(evs_fr[0]["event"], "CANCELLED_FRONTRUN")

        # 2. Invalidated karena close menembus zone_low (2610.0)
        state_inv = lifecycle.default_bot_state()
        state_inv["active_pois"]["XAU/USD_POI_BULL_1"] = _make_poi()
        df_inv = pd.DataFrame([
            {"datetime": base_t, "open": 2615.0, "high": 2620.0, "low": 2615.0, "close": 2619.0},
            {"datetime": base_t + timedelta(minutes=15), "open": 2614.0, "high": 2615.0, "low": 2608.5, "close": 2609.0},
        ])
        evs_inv = lifecycle.evaluate_lifecycle(
            state_inv, "XAU/USD", df_inv, None, win_ny, now_utc=base_t + timedelta(minutes=30)
        )
        self.assertEqual(evs_inv[0]["event"], "CANCELLED_INVALIDATED")

        df_ok = pd.DataFrame([
            {"datetime": base_t, "open": 2615.0, "high": 2620.0, "low": 2615.0, "close": 2619.0},
            {"datetime": base_t + timedelta(minutes=15), "open": 2619.0, "high": 2621.0, "low": 2617.0, "close": 2620.0},
        ])

        # 3a. Killzone berakhir (11:05 NY = 16:05 UTC) TIDAK lagi membunuh POI selama TTL belum habis
        state_alive = lifecycle.default_bot_state()
        state_alive["active_pois"]["XAU/USD_POI_BULL_1"] = _make_poi()
        t_off = datetime(2026, 11, 18, 16, 5, tzinfo=timezone.utc)
        evs_alive = lifecycle.evaluate_lifecycle(
            state_alive, "XAU/USD", df_ok, None, ict_time.get_ict_window_info(t_off), now_utc=t_off
        )
        self.assertEqual(evs_alive, [])
        self.assertEqual(state_alive["active_pois"]["XAU/USD_POI_BULL_1"]["status"], "WATCHING_M5")

        # 3b. Expired setelah TTL POI (default 240 menit sejak c3 close 13:30 UTC)
        state_exp = lifecycle.default_bot_state()
        state_exp["active_pois"]["XAU/USD_POI_BULL_1"] = _make_poi()
        t_exp = datetime(2026, 11, 18, 17, 45, tzinfo=timezone.utc)
        evs_exp = lifecycle.evaluate_lifecycle(
            state_exp, "XAU/USD", df_ok, None, ict_time.get_ict_window_info(t_exp), now_utc=t_exp
        )
        self.assertEqual(evs_exp[0]["event"], "EXPIRED_KZ")

    def test_m5_signal_lifecycle_no_false_breakeven_on_entry_bar(self):
        t0 = datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc)
        win_ny = ict_time.get_ict_window_info(t0)
        state = lifecycle.default_bot_state()
        state["active_signals"]["SIG_1"] = {
            "signal_id": "SIG_1",
            "poi_id": "POI_1",
            "pair": "XAU/USD",
            "direction": "BULLISH",
            "entry": 2615.0,
            "sl": 2610.0,
            "tp1": 2630.0,
            "tp2": 2645.0,
            "kz_id": win_ny["kz_id"],
            "created_at": t0.isoformat(),
            "last_closed_ts": t0.isoformat(),
            "filled_bar_ts": None,
            "tp1_bar_ts": None,
            "status": "PENDING",
            "closed_at": None,
        }

        # Siklus 1 (14:10): bar 14:05 menyentuh entry (low=2614 <= 2615) -> FILLED
        df5_1 = market_data.add_indicators(pd.DataFrame([
            {"datetime": t0, "open": 2618.0, "high": 2619.0, "low": 2617.0, "close": 2618.5},
            {"datetime": t0 + timedelta(minutes=5), "open": 2618.5, "high": 2619.0, "low": 2614.0, "close": 2617.0},
        ]))
        evs1 = lifecycle.evaluate_lifecycle(state, "XAU/USD", None, df5_1, win_ny, now_utc=t0 + timedelta(minutes=10))
        self.assertEqual([e["event"] for e in evs1], ["ENTRY_FILLED"])

        # Siklus 2 (14:15): bar 14:10 tembus TP1 (2631 >= 2630) -> TP1_HIT
        df5_2 = market_data.add_indicators(pd.concat([
            df5_1,
            pd.DataFrame([{"datetime": t0 + timedelta(minutes=10), "open": 2617.0, "high": 2631.0, "low": 2616.5, "close": 2630.5}]),
        ], ignore_index=True))
        evs2 = lifecycle.evaluate_lifecycle(state, "XAU/USD", None, df5_2, win_ny, now_utc=t0 + timedelta(minutes=15))
        self.assertEqual([e["event"] for e in evs2], ["TP1_HIT"])

        # Siklus 3 (14:20): bar 14:15 hanya konsolidasi di 2630 -> JANGAN memicu CLOSED_BE dari bar 14:05!
        df5_3 = market_data.add_indicators(pd.concat([
            df5_2,
            pd.DataFrame([{"datetime": t0 + timedelta(minutes=15), "open": 2630.5, "high": 2634.0, "low": 2628.0, "close": 2633.0}]),
        ], ignore_index=True))
        evs3 = lifecycle.evaluate_lifecycle(state, "XAU/USD", None, df5_3, win_ny, now_utc=t0 + timedelta(minutes=20))
        self.assertEqual(evs3, [])
        self.assertEqual(state["active_signals"]["SIG_1"]["status"], "TP1_HIT")

        # Siklus 4 (14:25): bar 14:20 tembus TP2 (2646 >= 2645) -> TP2_HIT!
        df5_4 = market_data.add_indicators(pd.concat([
            df5_3,
            pd.DataFrame([{"datetime": t0 + timedelta(minutes=20), "open": 2633.0, "high": 2646.0, "low": 2632.0, "close": 2645.5}]),
        ], ignore_index=True))
        evs4 = lifecycle.evaluate_lifecycle(state, "XAU/USD", None, df5_4, win_ny, now_utc=t0 + timedelta(minutes=25))
        self.assertEqual([e["event"] for e in evs4], ["TP2_HIT"])
        self.assertEqual(state["active_signals"]["SIG_1"]["status"], "TP2_HIT")

    def test_m5_signal_15m_fallback_monotonic_without_reprocessing(self):
        t_c3 = datetime(2026, 11, 18, 15, 45, tzinfo=timezone.utc)
        win_off = ict_time.get_ict_window_info(datetime(2026, 11, 18, 16, 16, tzinfo=timezone.utc))
        state = lifecycle.default_bot_state()
        state["active_signals"]["SIG_FB"] = {
            "signal_id": "SIG_FB",
            "poi_id": "POI_FB",
            "pair": "XAU/USD",
            "direction": "BULLISH",
            "entry": 2615.0,
            "sl": 2610.0,
            "tp1": 2630.0,
            "tp2": 2645.0,
            "kz_id": "NY_20261118",
            "created_at": t_c3.isoformat(),
            "last_closed_ts": t_c3.isoformat(),
            "filled_bar_ts": None,
            "tp1_bar_ts": None,
            "status": "FILLED",
            "closed_at": None,
        }
        # Bar 15:45 (berisi pembentukan c3) punya low=2614 -> jangan dianggap breakeven/re-evaluate
        # Bar 16:00 menyentuh TP1 (2631) -> harus memicu TP1_HIT 1x, lalu tidak false CLOSED_BE di 16:15
        df15 = market_data.add_indicators(pd.DataFrame([
            {"datetime": t_c3, "open": 2614.0, "high": 2620.0, "low": 2613.5, "close": 2619.0},
            {"datetime": datetime(2026, 11, 18, 16, 0, tzinfo=timezone.utc), "open": 2619.0, "high": 2631.0, "low": 2614.0, "close": 2629.0},
            {"datetime": datetime(2026, 11, 18, 16, 15, tzinfo=timezone.utc), "open": 2629.0, "high": 2634.0, "low": 2625.0, "close": 2633.0},
        ]))
        evs1 = lifecycle.evaluate_lifecycle(state, "XAU/USD", df15, None, win_off, now_utc=datetime(2026, 11, 18, 16, 31, tzinfo=timezone.utc))
        self.assertEqual([e["event"] for e in evs1], ["TP1_HIT"])
        self.assertEqual(state["active_signals"]["SIG_FB"]["status"], "TP1_HIT")

        # Evaluasi ulang pada siklus berikutnya tanpa bar baru harus menghasilkan []
        evs2 = lifecycle.evaluate_lifecycle(state, "XAU/USD", df15, None, win_off, now_utc=datetime(2026, 11, 18, 16, 40, tzinfo=timezone.utc))
        self.assertEqual(evs2, [])

    def test_backtest_self_test_runs_both_modes_with_metrics(self):
        df_15m, df_5m = backtest.build_self_test_datasets()
        res = backtest.run_backtest(df_15m, df_5m=df_5m, mode="both", warmup_bars=120)
        self.assertIn("limit_15m", res)
        self.assertIn("hybrid_m5", res)
        self.assertGreaterEqual(res["limit_15m"]["total_signals"], 1)
        self.assertGreaterEqual(res["hybrid_m5"]["total_signals"], 1)
        self.assertGreater(res["limit_15m"]["net_r"], 0.0)
        self.assertGreater(res["hybrid_m5"]["net_r"], 0.0)


if __name__ == "__main__":
    unittest.main()
