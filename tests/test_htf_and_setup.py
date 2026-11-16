import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import htf_engine
import market_data
import setup_engine


def _build_multi_session_df(
    target_now_utc: datetime,
    direction: str = "BULLISH",
    sweep_age_hours: float = 0.75,
    news_spike: bool = False,
    deep_discount_fvg: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Membangun dataset 15M (~240 bar = 60 jam) + 5M konsisten yang punya:
    - PDH/PDL jelas pada hari sebelumnya
    - Asia Range (19:00-00:00 NY)
    - Skenario Sweep + Causal CISD/MSS + Displacement FVG + OTE / Extreme FVG
    """
    total_bars_15m = 240
    aligned_now = target_now_utc.replace(minute=(target_now_utc.minute // 15) * 15, second=0, microsecond=0)
    start_15m = aligned_now - timedelta(minutes=15 * total_bars_15m)

    rows_15m = []
    price = 2610.0 if direction == "BULLISH" else 2640.0

    sweep_offset_bars = int(round(sweep_age_hours * 4))
    sweep_bar_idx = total_bars_15m - max(4, sweep_offset_bars)

    for idx in range(total_bars_15m):
        ts = start_15m + timedelta(minutes=15 * idx)
        # Bangun ayunan bersih agar swing confirmed & Asia/PDH/PDL realistis
        if idx < sweep_bar_idx - 12:
            wave = np.sin(idx * 0.35) * 2.2
            o = price
            c = price + wave + (0.2 if direction == "BULLISH" else -0.2)
            h = max(o, c) + 1.4
            l = min(o, c) - 1.4
            price = c
        elif idx < sweep_bar_idx - 7:
            # Bentuk swing low / high 15M yang jelas sebelum sweep
            step = -1.6 if direction == "BULLISH" else 1.6
            o = price
            c = o + step
            h = max(o, c) + 0.6
            l = min(o, c) - 0.6
            price = c
        elif idx < sweep_bar_idx - 3:
            # Memantul menjauh dari swing ekstrem sehingga fractal (2,2) terkonfirmasi
            step = 1.5 if direction == "BULLISH" else -1.5
            o = price
            c = o + step
            h = max(o, c) + 0.5
            l = min(o, c) - 0.5
            price = c
        elif idx < sweep_bar_idx:
            # Kembali mendekati level swing sebelumnya tanpa memecahkannya lebih awal
            step = -1.1 if direction == "BULLISH" else 1.1
            o = price
            c = o + step
            h = max(o, c) + 0.4
            l = min(o, c) - 0.4
            price = c
        elif idx == sweep_bar_idx:
            # Bar Sweep SSL (atau BSL): menusuk di bawah swing sebelumnya lalu langsung reclaim
            anchor_swing = rows_15m[sweep_bar_idx - 8]
            o = price
            if direction == "BULLISH":
                target_lvl = min(r["low"] for r in rows_15m[sweep_bar_idx - 12:sweep_bar_idx])
                l = min(o - 3.5, target_lvl - 2.8)
                c = max(target_lvl + 0.8, anchor_swing["low"] + 0.6)
                h = max(o, c) + 0.5
            else:
                target_lvl = max(r["high"] for r in rows_15m[sweep_bar_idx - 12:sweep_bar_idx])
                h = max(o + 3.5, target_lvl + 2.8)
                c = min(target_lvl - 0.8, anchor_swing["high"] - 0.6)
                l = min(o, c) - 0.5
            price = c
        elif idx == sweep_bar_idx + 1:
            # c1
            o = price
            if direction == "BULLISH":
                c = o + (0.8 if not deep_discount_fvg else 0.4)
                h = max(o, c) + 0.3
                l = min(o, c) - 0.4
            else:
                c = o - 0.8
                h = max(o, c) + 0.4
                l = min(o, c) - 0.3
            price = c
        elif idx == sweep_bar_idx + 2:
            # c2: Displacement candle melewati CISD & MSS
            o = price
            if direction == "BULLISH":
                body = 16.5 if news_spike else 6.8
                c = o + body
                h = c + 0.4
                l = o - 0.3
            else:
                body = 16.5 if news_spike else 6.8
                c = o - body
                h = o + 0.3
                l = c - 0.4
            price = c
        elif idx == sweep_bar_idx + 3:
            # c3: bertahan di luar FVG
            o = price
            if direction == "BULLISH":
                c = o + (2.5 if not deep_discount_fvg else 11.5)
                h = c + 0.8
                l = o - (0.3 if not deep_discount_fvg else -2.5)
            else:
                c = o - 2.5
                h = o + 0.3
                l = c - 0.8
            price = c
        else:
            # Konsolidasi ringan di atas/bawah FVG tanpa membatalkan FVG atau kena TP1
            o = price
            step = -0.35 if direction == "BULLISH" else 0.35
            c = o + step
            h = max(o, c) + 0.4
            l = min(o, c) - 0.4
            price = c

        rows_15m.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})

    df_15m = market_data.add_indicators(pd.DataFrame(rows_15m))
    return df_15m, pd.DataFrame()


class TestHTFAndSetupEngine(unittest.TestCase):
    def test_confirmed_swings_and_dealing_range_no_catch22_on_1h_bos(self):
        start = datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)
        rows = []
        price = 2600.0
        # 40 bar 1H: swing low ~ 2595, swing high ~ 2612, lalu BOS kuat naik ke 2628 dan pullback tipis ke 2622
        closes = [
            2601, 2604, 2608, 2612, 2609, 2605, 2601, 2597, 2595, 2598,
            2602, 2606, 2610, 2608, 2604, 2600, 2598, 2601, 2605, 2609,
            2611, 2607, 2603, 2601, 2605, 2610, 2615, 2620, 2624, 2628,
            2626, 2624,
        ]
        for idx, c in enumerate(closes):
            o = price
            h = max(o, c) + 1.0
            l = min(o, c) - 1.0
            rows.append({"datetime": start + timedelta(hours=idx), "open": o, "high": h, "low": l, "close": float(c)})
            price = float(c)
        df_1h = market_data.add_indicators(pd.DataFrame(rows))
        sh, sl, swings = htf_engine.extract_confirmed_swings(df_1h, min_leg_atr=1.1)
        self.assertGreaterEqual(len(sh), 1)
        self.assertGreaterEqual(len(sl), 1)
        # Alternasi ketat H-L-H-L
        for k in range(1, len(swings)):
            self.assertNotEqual(swings[k][2], swings[k - 1][2])

        dr = htf_engine.extract_dealing_range(df_1h, float(df_1h.iloc[-1]["atr"]))
        self.assertEqual(dr["last_bos_dir"], "BULLISH")
        self.assertGreater(dr["sh"], 2625.0)
        # Origin range anchored ke low impulse (~2599-2601), bukan nilai acak
        self.assertLess(dr["sl"], 2605.0)

    def test_consolidation_without_ema50_fallback(self):
        # Dataset chop sempit harus menghasilkan CONSOLIDATION (bukan dipaksa EMA50)
        start = datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)
        rows = []
        for idx in range(200):
            ts = start + timedelta(minutes=15 * idx)
            c = 2620.0 + (0.6 if idx % 2 == 0 else -0.6)
            o = 2620.0 + (-0.5 if idx % 2 == 0 else 0.5)
            rows.append({"datetime": ts, "open": o, "high": max(o, c) + 0.5, "low": min(o, c) - 0.5, "close": c})
        df_15m = market_data.add_indicators(pd.DataFrame(rows))
        now_utc = start + timedelta(minutes=15 * 200)
        htf = htf_engine.analyze_htf_narrative(df_15m, now_utc=now_utc)
        self.assertEqual(htf["bias"], "CONSOLIDATION")

    def test_liquidity_pools_ny17_pdh_pdl_and_asia(self):
        # Trading day 17 Nov: mulai 16 Nov 22:00 UTC (17:00 NY EST)
        start = datetime(2026, 11, 15, 23, 0, tzinfo=timezone.utc)
        rows = []
        for idx in range(180):
            ts = start + timedelta(minutes=15 * idx)
            base = 2610.0
            # Trading day 16 Nov (15 Nov 22:00 - 16 Nov 21:45 UTC): high 2640, low 2590
            if datetime(2026, 11, 15, 22, 0, tzinfo=timezone.utc) <= ts < datetime(2026, 11, 16, 22, 0, tzinfo=timezone.utc):
                h = 2640.0 if ts.hour == 14 else 2615.0
                l = 2590.0 if ts.hour == 8 else 2605.0
            # Asia 17 Nov (19:00-23:59 NY = 00:00-04:45 UTC Nov 17): high 2622, low 2608
            elif datetime(2026, 11, 17, 0, 0, tzinfo=timezone.utc) <= ts < datetime(2026, 11, 17, 5, 0, tzinfo=timezone.utc):
                h = 2622.0 if ts.hour == 2 else 2618.0
                l = 2608.0 if ts.hour == 3 else 2611.0
            else:
                h, l = 2616.0, 2610.0
            rows.append({"datetime": ts, "open": 2613.0, "high": h, "low": l, "close": 2614.0})

        df_15m = market_data.add_indicators(pd.DataFrame(rows))
        now_utc = datetime(2026, 11, 17, 13, 0, tzinfo=timezone.utc)  # 08:00 NY 17 Nov
        liq = htf_engine.extract_liquidity_pools(df_15m, now_utc=now_utc)
        by_name = liq["by_name"]
        self.assertAlmostEqual(by_name["PDH"]["price"], 2640.0)
        self.assertAlmostEqual(by_name["PDL"]["price"], 2590.0)
        self.assertAlmostEqual(by_name["ASIA_HIGH"]["price"], 2622.0)
        self.assertAlmostEqual(by_name["ASIA_LOW"]["price"], 2608.0)

    def test_stage1_bullish_and_bearish_vanishing_sweep_fix_and_news_spike_rejection(self):
        cfg = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
        now_kz = datetime(2026, 11, 18, 15, 15, tzinfo=timezone.utc)  # 10:15 NY (Silver Bullet)

        # 1. Bullish sweep terjadi 3 jam lalu (12 bar lalu — di luar window 8 bar lama, sekarang tetap terdeteksi!)
        df_15m, _ = _build_multi_session_df(now_kz, direction="BULLISH", sweep_age_hours=3.0)
        htf_ctx = htf_engine.analyze_htf_narrative(df_15m, now_utc=now_kz)
        htf_ctx["bias"] = "BULLISH"
        htf_ctx["dol_above"] = [{"name": "PDH", "price": float(df_15m["high"].max()) + 18.0}]

        setup = setup_engine.scan_15m_poi("XAU/USD", df_15m, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)
        self.assertTrue(setup["has_setup"], f"Expected Stage 1 Bullish POI across 3h window, got: {setup}")
        self.assertTrue(setup["in_silver_bullet"])
        self.assertIn("Silver Bullet", setup["grade"])

        # 2. Bearish simetris
        df_bear, _ = _build_multi_session_df(now_kz, direction="BEARISH", sweep_age_hours=2.0)
        htf_bear = htf_engine.analyze_htf_narrative(df_bear, now_utc=now_kz)
        htf_bear["bias"] = "BEARISH"
        htf_bear["dol_below"] = [{"name": "PDL", "price": float(df_bear["low"].min()) - 18.0}]
        setup_bear = setup_engine.scan_15m_poi("XAU/USD", df_bear, htf_bear, cfg, now_utc=now_kz, require_killzone=True)
        self.assertTrue(setup_bear["has_setup"], f"Expected Stage 1 Bearish POI, got: {setup_bear}")
        self.assertEqual(setup_bear["raw_direction"], "BEARISH")

        # 3. News spike (> 3.2 ATR) harus ditolak!
        df_spike, _ = _build_multi_session_df(now_kz, direction="BULLISH", sweep_age_hours=1.0, news_spike=True)
        htf_spike = htf_engine.analyze_htf_narrative(df_spike, now_utc=now_kz)
        htf_spike["bias"] = "BULLISH"
        htf_spike["dol_above"] = [{"name": "PDH", "price": float(df_spike["high"].max()) + 18.0}]
        setup_spike = setup_engine.scan_15m_poi("XAU/USD", df_spike, htf_spike, cfg, now_utc=now_kz, require_killzone=True)
        self.assertFalse(setup_spike["has_setup"])

    def test_fib_extreme_0786_0886_and_bos_cont_targets_next_dol(self):
        # 1. Extreme FVG (0.786-0.886) harus bernilai has_golden=True dan tidak salah label (0.50-0.618)
        fib = setup_engine.compute_fib_levels(2600.0, 2640.0, "BULLISH")
        # 0.786 = 2608.56, 0.886 = 2604.56
        ev = setup_engine._evaluate_fvg_fib_zone(2605.0, 2608.0, fib, "BULLISH")
        self.assertIsNotNone(ev)
        self.assertTrue(ev["has_golden"])
        self.assertIn("0.786-0.886", ev["fib_tag"])
        self.assertNotIn("0.50-0.618", ev["fib_tag"])

        # 2. bos_cont TP1 harus membidik next DOL di atas close/c3, bukan swing lama yang sudah ditembus
        htf_ctx = {"dol_above": [{"name": "15M_OLD", "price": 2635.0}, {"name": "PDH", "price": 2665.0}]}
        targets = setup_engine._select_targets(
            direction="BULLISH",
            entry_price=2628.0,
            risk=6.0,
            min_rr=1.4,
            is_bos_cont=True,
            last_closed_close=2642.0,
            c3_extreme=2644.0,
            struct_opp_level=2635.0,
            fib=fib,
            htf_ctx=htf_ctx,
        )
        self.assertIsNotNone(targets)
        tp1, tp1_lbl, _, _ = targets
        self.assertGreater(tp1, 2644.0)
        self.assertEqual(tp1_lbl, "PDH")

    def test_m5_confirmation_respects_c3_close_and_triggers_after_tap(self):
        cfg = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
        c3_start = datetime(2026, 11, 18, 13, 15, tzinfo=timezone.utc)
        poi = {
            "poi_id": "XAU/USD_POI_BULL_20261118_1300",
            "direction": "BULLISH",
            "zone_low": 2610.0,
            "zone_high": 2616.0,
            "sl": 2603.0,
            "tp1": 2632.0,
            "tp2": 2642.0,
            "c3_ts": c3_start.isoformat(),
            "kz_id": "NY_20261118",
            "htf_info": "BULLISH (DISCOUNT • 1H SSL Sweep)",
        }

        # Buat bar 5M dari 12:00 hingga 14:00 (24 bar)
        rows = []
        start_5m = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
        for k in range(25):
            ts = start_5m + timedelta(minutes=5 * k)
            # Sebelum c3 tutup (13:30)
            if ts < datetime(2026, 11, 18, 13, 30, tzinfo=timezone.utc):
                o, h, l, c = 2617.0, 2618.5, 2616.0, 2617.5
            elif ts == datetime(2026, 11, 18, 13, 30, tzinfo=timezone.utc):
                # Tap turun ke dalam POI [2610..2616]
                o, h, l, c = 2617.5, 2617.8, 2612.0, 2612.5
            elif ts == datetime(2026, 11, 18, 13, 35, tzinfo=timezone.utc):
                # c1: masih rendah
                o, h, l, c = 2612.5, 2613.8, 2611.5, 2613.5
            elif ts == datetime(2026, 11, 18, 13, 40, tzinfo=timezone.utc):
                # c2: strong 5M displacement menembus CISD (13:30 open = 2617.5)
                o, h, l, c = 2613.5, 2619.0, 2613.3, 2618.8
            elif ts == datetime(2026, 11, 18, 13, 45, tzinfo=timezone.utc):
                # c3: bertahan di atas meninggalkan M5 FVG [2613.8..2618.0]
                o, h, l, c = 2618.8, 2620.0, 2618.0, 2619.6
            else:
                o, h, l, c = 2619.6, 2620.2, 2618.5, 2619.2
            rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})

        df_5m = market_data.add_indicators(pd.DataFrame(rows))

        # Cek pada 13:29 UTC (saat c3 15M belum tutup!) -> wajib None
        early = setup_engine.scan_m5_confirmation("XAU/USD", poi, df_5m, cfg, now_utc=datetime(2026, 11, 18, 13, 29, tzinfo=timezone.utc))
        self.assertIsNone(early)

        # Cek pada 13:52 UTC (setelah c3 5M di 13:45 tutup pada 13:50) -> Sniper M5 valid!
        m5_sig = setup_engine.scan_m5_confirmation("XAU/USD", poi, df_5m, cfg, now_utc=datetime(2026, 11, 18, 13, 52, tzinfo=timezone.utc))
        self.assertIsNotNone(m5_sig)
        self.assertEqual(m5_sig["setup_type"], "M5_SNIPER")
        self.assertAlmostEqual(m5_sig["entry_price"], (2613.8 + 2618.0) / 2.0)


if __name__ == "__main__":
    unittest.main()
