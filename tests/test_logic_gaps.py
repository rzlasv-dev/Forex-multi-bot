import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

import backtest
import bot
import htf_engine
import ict_time
import lifecycle
import market_data
import notifier
import risk_config
import setup_engine
import trade_sim
from tests.test_htf_and_setup import _build_multi_session_df


class TestLogicGapRegressions(unittest.TestCase):
    # --- C1: Bar menyentuh Entry dan SL sekaligus saat PENDING harus LOSS, bukan CANCEL ---
    def test_c1_pending_bar_hits_entry_and_sl_is_loss(self):
        t0 = datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc)
        win = ict_time.get_ict_window_info(t0 + timedelta(minutes=10))
        state = lifecycle.default_bot_state()
        lifecycle.register_m5_signal(
            state,
            {
                "signal_id": "SIG_C1",
                "poi_id": "POI_C1",
                "raw_direction": "BULLISH",
                "entry_price": 2610.0,
                "sl_price": 2605.0,
                "tp1_price": 2625.0,
                "tp2_price": 2635.0,
                "kz_id": win["kz_id"],
                "created_at": t0.isoformat(),
            },
            "XAU/USD",
            now_utc=t0 + timedelta(minutes=5),
        )
        df5 = market_data.add_indicators(
            pd.DataFrame([
                {"datetime": t0 + timedelta(minutes=5), "open": 2612.0, "high": 2613.0, "low": 2603.0, "close": 2604.0},
            ])
        )
        events = lifecycle.evaluate_lifecycle(
            state, "XAU/USD", None, df5, win, now_utc=t0 + timedelta(minutes=10)
        )
        self.assertEqual([e["event"] for e in events], ["ENTRY_FILLED", "SL_HIT"])
        sig = state["active_signals"]["SIG_C1"]
        self.assertEqual(sig["status"], "SL_HIT")
        self.assertLessEqual(sig["pnl_r"], -1.0)

    # --- C2: Anti phantom fill sebelum alert benar-benar dikirim (sent_at) ---
    def test_c2_no_phantom_fill_before_sent_at(self):
        c3_start = datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc)
        send_time = c3_start + timedelta(minutes=20)
        win = ict_time.get_ict_window_info(send_time + timedelta(minutes=5))
        state = lifecycle.default_bot_state()
        lifecycle.register_m5_signal(
            state,
            {
                "signal_id": "SIG_C2",
                "poi_id": "POI_C2",
                "raw_direction": "BULLISH",
                "entry_price": 2610.0,
                "sl_price": 2605.0,
                "tp1_price": 2625.0,
                "tp2_price": 2635.0,
                "kz_id": win["kz_id"],
                "created_at": c3_start.isoformat(),
            },
            "XAU/USD",
            now_utc=send_time,
        )
        # Bar 14:05 menyentuh 2609.0 (sebelum alert dikirim di 14:20) -> WAJIB diabaikan!
        # Bar 14:20 belum menyentuh entry -> tetap PENDING
        df5 = market_data.add_indicators(
            pd.DataFrame([
                {"datetime": c3_start + timedelta(minutes=5), "open": 2613.0, "high": 2614.0, "low": 2609.0, "close": 2613.0},
                {"datetime": c3_start + timedelta(minutes=10), "open": 2613.0, "high": 2616.0, "low": 2612.0, "close": 2615.0},
                {"datetime": c3_start + timedelta(minutes=15), "open": 2615.0, "high": 2617.0, "low": 2614.0, "close": 2616.0},
                {"datetime": c3_start + timedelta(minutes=20), "open": 2616.0, "high": 2617.0, "low": 2613.0, "close": 2615.0},
            ])
        )
        evs1 = lifecycle.evaluate_lifecycle(
            state, "XAU/USD", None, df5, win, now_utc=send_time + timedelta(minutes=5)
        )
        self.assertEqual(evs1, [])
        self.assertEqual(state["active_signals"]["SIG_C2"]["status"], "PENDING")

        # Bar 14:25 (setelah sent_at) menyentuh entry (low=2609.5, ask=2609.75 <= 2610.0) -> BARU FILLED!
        df5_next = market_data.add_indicators(
            pd.concat(
                [
                    df5,
                    pd.DataFrame([
                        {"datetime": c3_start + timedelta(minutes=25), "open": 2615.0, "high": 2615.5, "low": 2609.5, "close": 2614.0}
                    ]),
                ],
                ignore_index=True,
            )
        )
        evs2 = lifecycle.evaluate_lifecycle(
            state, "XAU/USD", None, df5_next, win, now_utc=send_time + timedelta(minutes=10)
        )
        self.assertEqual([e["event"] for e in evs2], ["ENTRY_FILLED"])

    # --- C2 / Q4: Skip setup M5 bila harga sudah menyentuh entry sebelum alert ---
    def test_c2_q4_m5_confirmation_skips_when_entry_already_touched(self):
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
            "htf_info": "BULLISH",
        }
        rows = []
        start_5m = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
        for k in range(26):
            ts = start_5m + timedelta(minutes=5 * k)
            if ts < datetime(2026, 11, 18, 13, 30, tzinfo=timezone.utc):
                o, h, l, c = 2617.0, 2618.5, 2616.0, 2617.5
            elif ts == datetime(2026, 11, 18, 13, 30, tzinfo=timezone.utc):
                o, h, l, c = 2617.5, 2617.8, 2612.0, 2612.5
            elif ts == datetime(2026, 11, 18, 13, 35, tzinfo=timezone.utc):
                o, h, l, c = 2612.5, 2613.8, 2611.5, 2613.5
            elif ts == datetime(2026, 11, 18, 13, 40, tzinfo=timezone.utc):
                o, h, l, c = 2613.5, 2619.0, 2613.3, 2618.8
            elif ts == datetime(2026, 11, 18, 13, 45, tzinfo=timezone.utc):
                # FVG [2613.8 .. 2618.0], CE = 2615.9
                o, h, l, c = 2618.8, 2620.0, 2618.0, 2619.6
            elif ts == datetime(2026, 11, 18, 13, 50, tzinfo=timezone.utc):
                # Bar 13:50 SUDAH menyentuh CE 2615.9 (low=2615.2) tanpa memantul keras
                o, h, l, c = 2619.6, 2619.8, 2615.2, 2616.2
            else:
                o, h, l, c = 2616.2, 2617.0, 2615.8, 2616.5
            rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})

        df_5m = market_data.add_indicators(pd.DataFrame(rows))
        # Dipindai di 13:57 UTC (sesudah bar 13:50 tutup) -> harus None karena entry sudah tersentuh
        sig = setup_engine.scan_m5_confirmation(
            "XAU/USD", poi, df_5m, cfg, now_utc=datetime(2026, 11, 18, 13, 57, tzinfo=timezone.utc)
        )
        self.assertIsNone(sig)

    # --- C3: Dealing range tidak membuang wick puncak impuls ---
    def test_c3_dealing_range_preserves_impulse_peak_wick(self):
        rows, p = [], 2600.0
        base = datetime(2026, 11, 10, 0, 0, tzinfo=timezone.utc)
        path = [+3, +3, -4, -4, +2, +5, -6, -3, +2, +2, +6, +6, +8, +10, +6, -5, -5, -4, -3, +1, -2, +1, -1, +1, -1, +1]
        for i, d in enumerate(path):
            o, c = p, p + d
            rows.append(
                {"datetime": base + timedelta(hours=i), "open": o, "high": max(o, c) + 0.5, "low": min(o, c) - 0.5, "close": c}
            )
            p = c
        rows[14]["high"] += 6.0  # wick puncak impuls = 2642.50
        df = market_data.add_indicators(pd.DataFrame(rows))
        dr = htf_engine.extract_dealing_range(df, float(df.iloc[-1]["atr"]), lookback_bars=72)
        self.assertEqual(dr["last_bos_dir"], "BULLISH")
        self.assertAlmostEqual(dr["sh"], float(df["high"].max()))
        self.assertEqual(dr["last_bos_idx"], 10)

    # --- C4: Telegram gagal -> sinyal tidak tercatat; pemotongan HTML aman & fallback 400 ---
    def test_c4_telegram_failure_does_not_register_and_html_truncation_safe(self):
        long_msg = "<b>HEADER</b>\n<pre>" + ("LINE 1234567890\n" * 400) + "</pre>"
        trimmed = notifier.truncate_telegram_html(long_msg, limit=500)
        self.assertLessEqual(len(trimmed), 500)
        self.assertEqual(trimmed.count("<pre>"), trimmed.count("</pre>"))
        self.assertEqual(trimmed.count("<b>"), trimmed.count("</b>"))

        # send_telegram fallback plain text saat HTTP 400
        mock_sess = MagicMock()
        r400 = MagicMock(status_code=400, text="Bad Request: can't parse entities")
        r200 = MagicMock(status_code=200, text="ok")
        mock_sess.post.side_effect = [r400, r200]
        with patch.object(bot, "HTTP_SESSION", mock_sess), \
             patch.object(bot, "TELEGRAM_TOKEN", "tok"), \
             patch.object(bot, "TELEGRAM_CHAT_ID", "cid"):
            ok = bot.send_telegram("<b>broken <tag>")
        self.assertTrue(ok)
        self.assertEqual(mock_sess.post.call_count, 2)
        self.assertNotIn("parse_mode", mock_sess.post.call_args_list[1].kwargs["json"])

        # Jika send_telegram False, POI tidak boleh masuk triggered_setups / active_pois
        now_dt = datetime(2026, 11, 16, 8, 5, tzinfo=timezone.utc)
        bot.STOP_EVENT.clear()

        class _FakeDT(datetime):
            @classmethod
            def now(cls, tz=None):
                return now_dt if tz else now_dt.replace(tzinfo=None)

        df15 = market_data.add_indicators(
            pd.DataFrame([
                {"datetime": now_dt - timedelta(minutes=15 * k), "open": 2610.0, "high": 2612.0, "low": 2608.0, "close": 2611.0}
                for k in range(200, 0, -1)
            ])
        )
        fake_setup = {
            "has_setup": True,
            "setup_type": "POI_15M",
            "raw_direction": "BULLISH",
            "direction": "BUY POI / LIMIT 🟢",
            "grade": "A+ London KZ",
            "order": "BUY POI 🟢",
            "entry_val": "2605.00",
            "entry_price": 2605.0,
            "limit_low": 2605.0,
            "limit_high": 2606.0,
            "limit_zone": "2605.00 - 2606.00",
            "fvg_bot": 2604.0,
            "fvg_top": 2607.0,
            "fvg_zone": "2604.00 - 2607.00",
            "fib_tag": "OTE 0.705",
            "sl_price": 2598.0,
            "sl": "2598.00 (-70 Pips)",
            "tp1_price": 2625.0,
            "tp1": "2625.00",
            "tp2_price": 2635.0,
            "tp2": "2635.00",
            "range_15m": "2600-2620",
            "setup_id": "XAU/USD_POI_BULL_FAILSEND",
            "c3_ts": (now_dt - timedelta(minutes=15)).isoformat(),
            "kz_id": "LDN_20261116",
            "is_fresh": True,
            "htf_info": "BULLISH",
            "note": "Test",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "triggered_setups.json")
            with patch.object(bot, "STATE_FILE", state_path), \
                 patch.object(bot, "datetime", _FakeDT), \
                 patch.object(bot, "fetch_twelve_data", return_value=df15), \
                 patch.object(bot, "analyze_htf_narrative", return_value={"bias": "BULLISH", "zone": "DISCOUNT", "model": "1H BOS", "liquidity": {"pools": [], "by_name": {}}}), \
                 patch.object(bot, "generate_trade_setup", return_value=fake_setup), \
                 patch.object(bot, "send_telegram", return_value=False), \
                 patch.object(bot.STOP_EVENT, "wait", side_effect=lambda timeout=None: bot.STOP_EVENT.set() or True):
                bot.main()
            saved = lifecycle.load_bot_state(state_path)
            self.assertNotIn("XAU/USD_POI_BULL_FAILSEND", saved["triggered_setups"])
            self.assertNotIn("XAU/USD_POI_BULL_FAILSEND", saved["active_pois"])

    # --- H1 & H2: Spread Exness pada SELL SL + Bid/Ask fill & RR tepi zona ---
    def test_h1_h2_exness_spread_and_worst_edge_rr(self):
        cfg = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
        now_kz = datetime(2026, 11, 18, 15, 15, tzinfo=timezone.utc)
        df_bear, _ = _build_multi_session_df(now_kz, direction="BEARISH", sweep_age_hours=1.5)
        htf_bear = htf_engine.analyze_htf_narrative(df_bear, now_utc=now_kz)
        htf_bear["bias"] = "BEARISH"
        htf_bear["dol_below"] = [{"name": "PDL", "price": float(df_bear["low"].min()) - 25.0}]
        setup = setup_engine.scan_15m_poi("XAU/USD", df_bear, htf_bear, cfg, now_utc=now_kz, require_killzone=True)
        self.assertTrue(setup["has_setup"])
        # Verifikasi RR pada fill_edge (terburuk) minimal >= MIN_RR_TP1_15M
        edge_risk = abs(setup["sl_price"] - setup["fill_edge"])
        edge_rr = abs(setup["fill_edge"] - setup["tp1_price"]) / edge_risk
        self.assertGreaterEqual(edge_rr, setup_engine.MIN_RR_TP1_15M - 1e-6)
        self.assertIn("RR Tepi", notifier.build_poi_alert("XAU/USD", setup, now_kz))

        # Verifikasi Bid/Ask di trade_sim: BUY limit 2610.0 tidak terisi bila low=2609.85 (ask=2610.10 > 2610.0)
        cost = trade_sim.CostModel(spread=0.25, slippage=0.05)
        tr_buy = {"direction": "BULLISH", "entry": 2610.0, "sl": 2605.0, "tp1": 2620.0, "tp2": 2630.0, "status": "PENDING"}
        self.assertEqual(trade_sim.step_trade_bar(tr_buy, bar_low=2609.85, bar_high=2612.0, bar_ts="t1", cost=cost), [])
        # Terisi saat low=2609.75 (ask=2610.00 <= 2610.0)
        self.assertEqual(trade_sim.step_trade_bar(tr_buy, bar_low=2609.75, bar_high=2612.0, bar_ts="t2", cost=cost), ["ENTRY_FILLED"])

        # SELL SL 2620.00 tersentuh saat BID high=2619.80 (ASK=2620.05 >= 2620.00)
        tr_sell = {"direction": "BEARISH", "entry": 2615.0, "sl": 2620.0, "tp1": 2605.0, "tp2": 2595.0, "status": "FILLED"}
        self.assertEqual(trade_sim.step_trade_bar(tr_sell, bar_low=2614.0, bar_high=2619.80, bar_ts="t3", cost=cost), ["SL_HIT"])
        self.assertAlmostEqual(tr_sell["pnl_r"], -1.01, places=4)

    # --- H4: Sweep tidak boleh memakai pool sesi yang baru terbentuk SETELAH bar origin ---
    def test_h4_sweep_ignores_pool_formed_after_origin(self):
        cfg = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
        now_kz = datetime(2026, 11, 18, 15, 15, tzinfo=timezone.utc)
        df_15m, _ = _build_multi_session_df(now_kz, direction="BULLISH", sweep_age_hours=2.0)
        htf_ctx = htf_engine.analyze_htf_narrative(df_15m, now_utc=now_kz)
        htf_ctx["bias"] = "BULLISH"
        htf_ctx["dol_above"] = [{"name": "PDH", "price": float(df_15m["high"].max()) + 20.0}]

        # Level tepat di atas sweep low (2647.91) agar pasti tersapu & direclaim
        origin_low = float(df_15m.iloc[-12:]["low"].min())
        pool_price = origin_low + 0.8

        # Kasus 1: Pool terbentuk SEBELUM origin -> sah diakui sebagai sweep LONDON_LOW
        htf_ctx["liquidity"] = {
            "pools": [
                {
                    "name": "LONDON_LOW",
                    "side": "SSL",
                    "price": pool_price,
                    "swept": False,
                    "formed_at": pd.Timestamp(now_kz - timedelta(hours=10)),
                }
            ],
            "by_name": {},
        }
        setup_past = setup_engine.scan_15m_poi("XAU/USD", df_15m, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)
        self.assertTrue(setup_past["has_setup"])
        self.assertIn("LONDON_LOW", setup_past["note"])

        # Kasus 2: Pool terbentuk SETELAH origin -> wajib diabaikan
        htf_ctx["liquidity"]["pools"][0]["formed_at"] = pd.Timestamp(now_kz + timedelta(hours=2))
        setup_future = setup_engine.scan_15m_poi("XAU/USD", df_15m, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)
        self.assertTrue(setup_future["has_setup"])
        self.assertNotIn("LONDON_LOW", setup_future["note"])

    # --- Q4 Stage 1: Skip 15M POI bila harga sudah menyentuh tepi Limit Zone sebelum alert ---
    def test_q4_stage1_15m_poi_skips_when_limit_edge_already_touched(self):
        cfg = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
        now_kz = datetime(2026, 11, 18, 15, 15, tzinfo=timezone.utc)
        df_15m, _ = _build_multi_session_df(now_kz, direction="BULLISH", sweep_age_hours=2.0)
        htf_ctx = htf_engine.analyze_htf_narrative(df_15m, now_utc=now_kz)
        htf_ctx["bias"] = "BULLISH"
        htf_ctx["dol_above"] = [{"name": "PDH", "price": float(df_15m["high"].max()) + 20.0}]

        setup_ok = setup_engine.scan_15m_poi("XAU/USD", df_15m, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)
        self.assertTrue(setup_ok["has_setup"])

        # Simulasikan bar terakhir sudah turun menyentuh fill_edge (tanpa menembus fvg_bot / SL)
        df_touched = df_15m.copy()
        df_touched.loc[df_touched.index[-1], "low"] = setup_ok["fill_edge"] - 0.10
        setup_late = setup_engine.scan_15m_poi("XAU/USD", df_touched, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)
        self.assertFalse(setup_late["has_setup"])

    # --- M3: FVG 15M yang terlalu jauh dari bar origin sweep harus diabaikan ---
    def test_m3_fvg_proximity_limit_from_origin(self):
        cfg = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
        now_kz = datetime(2026, 11, 18, 15, 15, tzinfo=timezone.utc)
        df_15m, _ = _build_multi_session_df(now_kz, direction="BULLISH", sweep_age_hours=2.0)
        htf_ctx = htf_engine.analyze_htf_narrative(df_15m, now_utc=now_kz)
        htf_ctx["bias"] = "BULLISH"
        htf_ctx["dol_above"] = [{"name": "PDH", "price": float(df_15m["high"].max()) + 20.0}]

        # Dengan default (6 bar) valid; bila batas diperketat menjadi 1 bar (jarak c2-origin = 2) harus ditolak
        self.assertTrue(
            setup_engine.scan_15m_poi("XAU/USD", df_15m, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)["has_setup"]
        )
        with patch.object(setup_engine, "MAX_FVG_FROM_ORIGIN_BARS_15M", 1):
            setup_far = setup_engine.scan_15m_poi("XAU/USD", df_15m, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)
        self.assertFalse(setup_far["has_setup"])

    # --- H5: Candle Daily hari Minggu (open minggu baru) tidak masuk PWH/PWL minggu lalu ---
    def test_h5_pwh_excludes_sunday_open_bar(self):
        d1_rows = [
            {"datetime": day, "open": 2620.0, "high": 2650.0, "low": 2600.0, "close": 2620.0}
            for day in pd.date_range("2026-11-09", "2026-11-13", freq="D", tz="UTC")
        ]
        # Minggu 15 Nov (sesi pembukaan minggu baru) spike ke 2700 -> jangan dianggap PWH minggu lalu!
        d1_rows.append(
            {"datetime": pd.Timestamp("2026-11-15", tz="UTC"), "open": 2620.0, "high": 2700.0, "low": 2615.0, "close": 2690.0}
        )
        d1 = market_data.add_indicators(pd.DataFrame(d1_rows))
        now = datetime(2026, 11, 16, 15, 0, tzinfo=timezone.utc)  # Senin
        m15 = market_data.add_indicators(
            pd.DataFrame([
                {"datetime": now - timedelta(minutes=15 * k), "open": 2690.0, "high": 2691.0, "low": 2689.0, "close": 2690.0}
                for k in range(40, 0, -1)
            ])
        )
        liq = htf_engine.extract_liquidity_pools(m15, df_1d=d1, now_utc=now)
        self.assertAlmostEqual(liq["by_name"]["PWH"]["price"], 2650.0)
        self.assertAlmostEqual(liq["by_name"]["PWL"]["price"], 2600.0)

    # --- Q5: Setup Counter-HTF 4H masuk Grade B + HIGH RISK di Stage 1 POI & Stage 2 M5 ---
    def test_q5_counter_htf_4h_grade_b_high_risk(self):
        cfg = {"symbol": "XAU/USD", "pip": 0.1, "digits": 2, "name": "GOLD"}
        now_kz = datetime(2026, 11, 18, 15, 15, tzinfo=timezone.utc)
        df_15m, _ = _build_multi_session_df(now_kz, direction="BULLISH", sweep_age_hours=3.0)
        htf_ctx = htf_engine.analyze_htf_narrative(df_15m, now_utc=now_kz)
        htf_ctx["bias"] = "BULLISH"
        htf_ctx["bias_4h"] = "BEARISH"  # Melawan 4H!
        htf_ctx["dol_above"] = [{"name": "PDH", "price": float(df_15m["high"].max()) + 20.0}]

        setup = setup_engine.scan_15m_poi("XAU/USD", df_15m, htf_ctx, cfg, now_utc=now_kz, require_killzone=True)
        self.assertTrue(setup["has_setup"])
        self.assertTrue(setup["counter_htf"])
        self.assertEqual(setup["grade_key"], "B")
        self.assertIn("HIGH RISK", setup["grade"])

        poi_alert = notifier.build_poi_alert("XAU/USD", setup, now_kz)
        self.assertIn("HIGH RISK", poi_alert)

        # Stage 2 M5: pastikan flag counter_htf diteruskan dari POI induk ke sinyal M5 Sniper
        c3_start = datetime(2026, 11, 18, 13, 15, tzinfo=timezone.utc)
        poi_counter = {
            "poi_id": "XAU/USD_POI_BULL_COUNTER",
            "direction": "BULLISH",
            "zone_low": 2610.0,
            "zone_high": 2616.0,
            "sl": 2603.0,
            "tp1": 2632.0,
            "tp2": 2642.0,
            "c3_ts": c3_start.isoformat(),
            "kz_id": "NY_20261118",
            "htf_info": "BULLISH (DISCOUNT)",
            "counter_htf": True,
        }
        rows = []
        start_5m = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
        for k in range(23):
            ts = start_5m + timedelta(minutes=5 * k)
            if ts < datetime(2026, 11, 18, 13, 30, tzinfo=timezone.utc):
                o, h, l, c = 2617.0, 2618.5, 2616.0, 2617.5
            elif ts == datetime(2026, 11, 18, 13, 30, tzinfo=timezone.utc):
                o, h, l, c = 2617.5, 2617.8, 2612.0, 2612.5
            elif ts == datetime(2026, 11, 18, 13, 35, tzinfo=timezone.utc):
                o, h, l, c = 2612.5, 2613.8, 2611.5, 2613.5
            elif ts == datetime(2026, 11, 18, 13, 40, tzinfo=timezone.utc):
                o, h, l, c = 2613.5, 2619.0, 2613.3, 2618.8
            elif ts == datetime(2026, 11, 18, 13, 45, tzinfo=timezone.utc):
                o, h, l, c = 2618.8, 2620.0, 2618.0, 2619.6
            else:
                # Belum menyentuh CE 2615.9
                o, h, l, c = 2619.6, 2620.2, 2618.5, 2619.2
            rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        df_5m = market_data.add_indicators(pd.DataFrame(rows))
        m5_sig = setup_engine.scan_m5_confirmation(
            "XAU/USD", poi_counter, df_5m, cfg, now_utc=datetime(2026, 11, 18, 13, 52, tzinfo=timezone.utc)
        )
        self.assertIsNotNone(m5_sig)
        self.assertTrue(m5_sig["counter_htf"])
        self.assertEqual(m5_sig["grade_key"], "B")
        self.assertIn("HIGH RISK", m5_sig["grade"])
        m5_alert = notifier.build_m5_execution_alert("XAU/USD", m5_sig, datetime(2026, 11, 18, 13, 52, tzinfo=timezone.utc))
        self.assertIn("HIGH RISK", m5_alert)

    # --- M4: POI WATCHING_M5 batal bila bias HTF berbalik arah ---
    def test_m4_watching_poi_cancelled_on_htf_bias_flip(self):
        base_t = datetime(2026, 11, 18, 13, 15, tzinfo=timezone.utc)
        win_ny = ict_time.get_ict_window_info(datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc))
        state = lifecycle.default_bot_state()
        state["active_pois"]["POI_FLIP"] = {
            "poi_id": "POI_FLIP",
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
            "trading_day": "2026-11-18",
            "status": "WATCHING_M5",
        }
        df = pd.DataFrame([
            {"datetime": base_t, "open": 2615.0, "high": 2620.0, "low": 2615.0, "close": 2619.0},
            {"datetime": base_t + timedelta(minutes=15), "open": 2619.0, "high": 2621.0, "low": 2616.0, "close": 2618.0},
        ])
        evs = lifecycle.evaluate_lifecycle(
            state, "XAU/USD", df, None, win_ny, now_utc=base_t + timedelta(minutes=30), htf_bias="BEARISH"
        )
        self.assertEqual([e["event"] for e in evs], ["CANCELLED_BIAS_FLIP"])
        self.assertEqual(state["active_pois"]["POI_FLIP"]["status"], "CANCELLED_BIAS_FLIP")

    # --- M5: Lifecycle live dan backtester memakai state machine yang sama -> hasil identik ---
    def test_m5_lifecycle_and_backtest_identical_outcome(self):
        t0 = datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc)
        win = ict_time.get_ict_window_info(t0 + timedelta(minutes=5))
        bars = [
            {"datetime": t0 + timedelta(minutes=5), "open": 2614.0, "high": 2615.0, "low": 2609.5, "close": 2612.0},   # fill
            {"datetime": t0 + timedelta(minutes=10), "open": 2612.0, "high": 2621.0, "low": 2611.5, "close": 2620.5},  # TP1
            {"datetime": t0 + timedelta(minutes=15), "open": 2620.5, "high": 2622.0, "low": 2609.8, "close": 2611.0},  # BE
        ]
        # Backtest path
        tr_bt = {
            "direction": "BULLISH",
            "entry": 2610.0,
            "sl": 2605.0,
            "tp1": 2620.0,
            "tp2": 2630.0,
            "kz_id": win["kz_id"],
            "status": "PENDING",
            "pnl_r": 0.0,
        }
        for b in bars:
            backtest._step_trade_bar(tr_bt, pd.Series(b), win)

        # Live lifecycle path
        st = lifecycle.default_bot_state()
        lifecycle.register_m5_signal(
            st,
            {
                "signal_id": "SIG_PARITY",
                "poi_id": "POI_PARITY",
                "raw_direction": "BULLISH",
                "entry_price": 2610.0,
                "sl_price": 2605.0,
                "tp1_price": 2620.0,
                "tp2_price": 2630.0,
                "kz_id": win["kz_id"],
                "created_at": t0.isoformat(),
            },
            "XAU/USD",
            now_utc=t0 + timedelta(minutes=5),
        )
        df5 = market_data.add_indicators(pd.DataFrame(bars))
        lifecycle.evaluate_lifecycle(st, "XAU/USD", None, df5, win, now_utc=t0 + timedelta(minutes=25))
        tr_live = st["active_signals"]["SIG_PARITY"]

        self.assertEqual(tr_live["status"], tr_bt["status"])
        self.assertEqual(tr_live["status"], "CLOSED_BE")
        self.assertAlmostEqual(tr_live["pnl_r"], tr_bt["pnl_r"], places=4)

    # --- Q6: Rekap harian saat istirahat market ~05:00 WIB (17:00 NY), 1x per hari, tidak di Minggu ---
    def test_q6_daily_recap_at_rollover_break_once_per_day_and_not_sunday(self):
        # Selasa 17 Nov 2026: 1 sinyal valid TP2, 1 sinyal High Risk kena SL
        tue_kz = datetime(2026, 11, 17, 14, 0, tzinfo=timezone.utc)
        state = lifecycle.default_bot_state()
        lifecycle.register_m5_signal(
            state,
            {
                "signal_id": "S_WIN",
                "poi_id": "P_WIN",
                "raw_direction": "BULLISH",
                "entry_price": 2610.0,
                "sl_price": 2605.0,
                "tp1_price": 2620.0,
                "tp2_price": 2630.0,
                "kz_id": "NY_20261117",
                "created_at": tue_kz.isoformat(),
                "counter_htf": False,
                "grade_key": "A+",
            },
            "XAU/USD",
            now_utc=tue_kz + timedelta(minutes=5),
        )
        lifecycle.register_m5_signal(
            state,
            {
                "signal_id": "S_HR_SL",
                "poi_id": "P_HR",
                "raw_direction": "BEARISH",
                "entry_price": 2615.0,
                "sl_price": 2620.0,
                "tp1_price": 2605.0,
                "tp2_price": 2595.0,
                "kz_id": "NY_20261117",
                "created_at": tue_kz.isoformat(),
                "counter_htf": True,
                "grade_key": "B",
            },
            "XAU/USD",
            now_utc=tue_kz + timedelta(minutes=5),
        )
        # S_WIN -> TP2 (+3.0R), S_HR_SL -> SL (-1.01R)
        state["active_signals"]["S_WIN"]["status"] = "TP2_HIT"
        state["active_signals"]["S_WIN"]["pnl_r"] = 3.0
        lifecycle._sync_signal_journal(state, state["active_signals"]["S_WIN"])
        state["active_signals"]["S_HR_SL"]["status"] = "SL_HIT"
        state["active_signals"]["S_HR_SL"]["pnl_r"] = -1.01
        lifecycle._sync_signal_journal(state, state["active_signals"]["S_HR_SL"])

        # Istirahat market Selasa 17:05 NY (= Rabu 05:05 WIB, 22:05 UTC Nov EST)
        break_tue = datetime(2026, 11, 17, 22, 5, tzinfo=timezone.utc)
        self.assertEqual(ict_time.get_finished_trading_day_for_recap(break_tue), "2026-11-17")
        # Minggu 17:30 NY pre-open -> None (jangan kirim rekap)
        sun_break = datetime(2026, 11, 22, 22, 30, tzinfo=timezone.utc)
        self.assertIsNone(ict_time.get_finished_trading_day_for_recap(sun_break))

        sent = []
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "triggered_setups.json")
            with patch.object(bot, "STATE_FILE", state_path), \
                 patch.object(bot, "send_telegram", side_effect=lambda m: sent.append(m) or True):
                ok1 = bot._maybe_send_daily_recap(state, break_tue)
                ok2 = bot._maybe_send_daily_recap(state, break_tue + timedelta(minutes=15))
        self.assertTrue(ok1)
        self.assertFalse(ok2)  # Tidak boleh duplikat di siklus rollover berikutnya
        self.assertEqual(len(sent), 1)
        self.assertIn("REKAP HARIAN XAU/USD", sent[0])
        self.assertIn("2026-11-17", sent[0])
        self.assertIn("Valid   : 1", sent[0])
        self.assertIn("Kena SL : 1", sent[0])
        self.assertIn("High Risk : 1 (Valid:0 • SL:1)", sent[0])

    def test_q6_friday_close_daily_recap(self):
        # Jumat 20 Nov 2026 17:05 NY (= Sabtu 05:05 WIB, 22:05 UTC EST) -> pasar tutup & kirim rekap Jumat
        fri_close = datetime(2026, 11, 20, 22, 5, tzinfo=timezone.utc)
        self.assertTrue(ict_time.is_forex_market_closed(fri_close))
        self.assertEqual(ict_time.get_finished_trading_day_for_recap(fri_close), "2026-11-20")

        state = lifecycle.default_bot_state()
        sent = []
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "triggered_setups.json")
            with patch.object(bot, "STATE_FILE", state_path), \
                 patch.object(bot, "send_telegram", side_effect=lambda m: sent.append(m) or True):
                ok1 = bot._maybe_send_daily_recap(state, fri_close)
                ok2 = bot._maybe_send_daily_recap(state, fri_close + timedelta(hours=1))
        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertEqual(len(sent), 1)
        self.assertEqual(state["last_recap_day"], "2026-11-20")
        self.assertIn("2026-11-20", sent[0])


if __name__ == "__main__":
    unittest.main()

