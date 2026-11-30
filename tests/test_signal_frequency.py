"""
Regresi untuk perbaikan frekuensi sinyal:
- A: sentuhan Limit Zone sebelum alert -> IN_ZONE / RETEST, bukan otomatis dibuang
- B: scan dua arah (counter-bias 1H & HTF range -> Grade B)
- C: bias flip hanya dari struktur 4H & tidak membatalkan POI counter-4H
- D: POI/sinyal kedaluwarsa berbasis TTL + rollover, bukan pergantian Killzone
- E: fallback TP untuk model sweep tanpa DOL nyata
- H: funnel counter penolakan kandidat
"""

import unittest
from datetime import datetime, timedelta, timezone

import pandas as pd

import backtest
import htf_engine
import ict_time
import lifecycle
import setup_engine
from tests.test_htf_and_setup import _build_multi_session_df

CFG = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
NOW_KZ = datetime(2026, 11, 18, 15, 15, tzinfo=timezone.utc)


def _bull_ctx(df, bias="BULLISH"):
    htf_ctx = htf_engine.analyze_htf_narrative(df, now_utc=NOW_KZ)
    htf_ctx["bias"] = bias
    htf_ctx["dol_above"] = [{"name": "PDH", "price": float(df["high"].max()) + 20.0}]
    return htf_ctx


def _poi(base_t, **extra):
    poi = {
        "poi_id": "POI_X",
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
        "kz_id": "NY_20261118",
        "status": "WATCHING_M5",
    }
    poi.update(extra)
    return poi


class TestSignalFrequencyFixes(unittest.TestCase):
    def setUp(self):
        self.df, _ = _build_multi_session_df(NOW_KZ, direction="BULLISH", sweep_age_hours=2.0)

    def test_a_price_inside_limit_zone_is_sent_as_in_zone(self):
        htf_ctx = _bull_ctx(self.df)
        base = setup_engine.scan_15m_poi("XAU/USD", self.df, htf_ctx, CFG, now_utc=NOW_KZ)
        self.assertTrue(base["has_setup"])
        self.assertEqual(base["entry_mode"], "LIMIT")

        df_in = self.df.copy()
        last = df_in.index[-1]
        df_in.loc[last, "low"] = base["fill_edge"] - 0.10
        df_in.loc[last, "close"] = base["fill_edge"] - 0.05
        df_in.loc[last, "open"] = max(df_in.loc[last, "open"], df_in.loc[last, "close"])
        setup = setup_engine.scan_15m_poi("XAU/USD", df_in, htf_ctx, CFG, now_utc=NOW_KZ)

        self.assertTrue(setup["has_setup"])
        self.assertEqual(setup["entry_mode"], "IN_ZONE")
        live_close = float(df_in.loc[last, "close"])
        # Fill realistis tidak lebih baik dari harga sekarang, entry tidak di atas fill edge
        self.assertLessEqual(setup["fill_edge"], live_close + 1e-9)
        self.assertLessEqual(setup["entry_price"], setup["fill_edge"] + 1e-9)
        self.assertGreater(setup["entry_price"], setup["sl_price"])
        self.assertIn("di dalam POI", setup["note"])

    def test_a_price_ran_away_after_touch_is_skipped_and_counted(self):
        htf_ctx = _bull_ctx(self.df)
        base = setup_engine.scan_15m_poi("XAU/USD", self.df, htf_ctx, CFG, now_utc=NOW_KZ)
        df_t = self.df.copy()
        df_t.loc[df_t.index[-1], "low"] = base["fill_edge"] - 0.10
        setup = setup_engine.scan_15m_poi("XAU/USD", df_t, htf_ctx, CFG, now_utc=NOW_KZ)
        self.assertFalse(setup["has_setup"])
        self.assertGreaterEqual(setup["reject_stats"].get("moved_away_after_touch", 0), 1)

    def test_b_counter_1h_bias_and_range_scanned_as_grade_b(self):
        counter = setup_engine.scan_15m_poi("XAU/USD", self.df, _bull_ctx(self.df, "BEARISH"), CFG, now_utc=NOW_KZ)
        self.assertTrue(counter["has_setup"])
        self.assertEqual(counter["raw_direction"], "BULLISH")
        self.assertTrue(counter["counter_1h"])
        self.assertEqual(counter["grade_key"], "B")
        self.assertIn("Counter-Bias 1H", counter["grade"])

        ranging = setup_engine.scan_15m_poi(
            "XAU/USD", self.df, _bull_ctx(self.df, "CONSOLIDATION"), CFG, now_utc=NOW_KZ
        )
        self.assertTrue(ranging["has_setup"])
        self.assertEqual(ranging["grade_key"], "B")
        self.assertIn("HTF Range", ranging["grade"])

        aligned = setup_engine.scan_15m_poi("XAU/USD", self.df, _bull_ctx(self.df), CFG, now_utc=NOW_KZ)
        self.assertFalse(aligned["counter_1h"])
        self.assertNotEqual(aligned["grade_key"], "B")

    def test_c_bias_flip_does_not_cancel_counter_htf_poi(self):
        base_t = datetime(2026, 11, 18, 13, 15, tzinfo=timezone.utc)
        win = ict_time.get_ict_window_info(datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc))
        df = pd.DataFrame([
            {"datetime": base_t, "open": 2615.0, "high": 2620.0, "low": 2615.0, "close": 2619.0},
            {"datetime": base_t + timedelta(minutes=15), "open": 2619.0, "high": 2621.0, "low": 2616.0, "close": 2618.0},
        ])
        state = lifecycle.default_bot_state()
        state["active_pois"]["POI_X"] = _poi(base_t, counter_htf=True)
        evs = lifecycle.evaluate_lifecycle(
            state, "XAU/USD", df, None, win, now_utc=base_t + timedelta(minutes=30), htf_bias="BEARISH"
        )
        self.assertEqual(evs, [])
        self.assertEqual(state["active_pois"]["POI_X"]["status"], "WATCHING_M5")

    def test_d_expiry_by_ttl_and_rollover(self):
        start = datetime(2026, 11, 18, 9, 0, tzinfo=timezone.utc)  # 04:00 NY (London KZ)
        # Masuk NY Killzone (13:00 UTC = 08:00 NY): masih hidup
        self.assertIsNone(lifecycle.pending_expiry_reason(start, 240, start + timedelta(hours=3, minutes=59)))
        self.assertIsNotNone(lifecycle.pending_expiry_reason(start, 240, start + timedelta(hours=4, minutes=1)))
        # Rollover 17:00 NY (22:00 UTC) mengakhiri POI walau TTL panjang
        late = datetime(2026, 11, 18, 21, 30, tzinfo=timezone.utc)
        self.assertIsNotNone(lifecycle.pending_expiry_reason(late, 600, late + timedelta(minutes=45)))

        # Backtester memakai aturan yang sama: Limit M5 tidak expire saat Killzone berganti
        trade = {
            "direction": "BULLISH", "entry": 2610.0, "sl": 2605.0, "tp1": 2620.0, "tp2": 2630.0,
            "kz_id": "LDN_20261118", "kind": "M5_SIGNAL", "created_at": start.isoformat(),
            "status": "PENDING", "pnl_r": 0.0,
        }
        bar = pd.Series({"datetime": pd.Timestamp(start + timedelta(minutes=70)),
                         "open": 2615.0, "high": 2616.0, "low": 2614.0, "close": 2615.0})
        backtest._step_trade_bar(trade, bar, ict_time.get_ict_window_info(start + timedelta(minutes=75)))
        self.assertEqual(trade["status"], "PENDING")
        bar_late = bar.copy()
        bar_late["datetime"] = pd.Timestamp(start + timedelta(minutes=130))
        backtest._step_trade_bar(trade, bar_late, ict_time.get_ict_window_info(start + timedelta(minutes=135)))
        self.assertEqual(trade["status"], "EXPIRED_KZ")

    def test_e_sweep_model_target_fallback_without_dol(self):
        fib = setup_engine.compute_fib_levels(2600.0, 2610.0, "BULLISH")  # ext -0.272 = 2612.72
        targets = setup_engine._select_targets(
            direction="BULLISH", entry_price=2604.0, risk=8.0, min_rr=1.4, is_bos_cont=False,
            last_closed_close=2608.0, c3_extreme=2609.0, struct_opp_level=None, fib=fib,
            htf_ctx={"dol_above": []},
        )
        self.assertIsNotNone(targets)
        tp1, lbl, tp2, _ = targets
        self.assertEqual(lbl, "2R Projection")
        self.assertAlmostEqual(tp1, 2620.0)  # floor 1.4R = 2615.2 > Fib -0.272 -> proyeksi 2R
        self.assertGreater(tp2, tp1)

        fib_bear = setup_engine.compute_fib_levels(2590.0, 2640.0, "BEARISH")  # ext -0.272 = 2576.4
        targets_bear = setup_engine._select_targets(
            direction="BEARISH", entry_price=2600.0, risk=5.0, min_rr=1.4, is_bos_cont=False,
            last_closed_close=2595.0, c3_extreme=2592.0, struct_opp_level=None, fib=fib_bear,
            htf_ctx={"dol_below": []},
        )
        self.assertEqual(targets_bear[1], "Fib -0.272")

    def test_displacement_strong_body_or_wide_range_but_not_news_spike(self):
        atr = 10.0
        # Body kuat 0.75 ATR, rasio 0.6 -> displacement
        self.assertTrue(setup_engine._is_displacement(7.5, 12.5, atr, 0.70, 0.55))
        # Body hanya 0.65 ATR tapi range lebar 1.3 ATR dan body 50% -> displacement (jalur alternatif)
        self.assertTrue(setup_engine._is_displacement(6.5, 13.0, atr, 0.70, 0.55))
        # Candle doji/wick panjang -> bukan displacement
        self.assertFalse(setup_engine._is_displacement(3.0, 14.0, atr, 0.70, 0.55))
        # News spike > 3.2 ATR -> ditolak
        self.assertFalse(setup_engine._is_displacement(30.0, 35.0, atr, 0.70, 0.55))

    def test_h_reject_stats_always_present(self):
        htf_ctx = _bull_ctx(self.df)
        off_kz = datetime(2026, 11, 18, 18, 15, tzinfo=timezone.utc)
        off = setup_engine.scan_15m_poi("XAU/USD", self.df, htf_ctx, CFG, now_utc=off_kz)
        self.assertEqual(off["reject_stats"], {"out_of_killzone": 1})
        ok = setup_engine.scan_15m_poi("XAU/USD", self.df, htf_ctx, CFG, now_utc=NOW_KZ)
        self.assertIsInstance(ok["reject_stats"], dict)


if __name__ == "__main__":
    unittest.main()
