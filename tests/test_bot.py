import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

import bot
import ict_time
import market_data
import notifier


def make_candles(
    start_utc: datetime,
    bars: int,
    tf_minutes: int = 15,
    base_price: float = 2620.0,
    drift: float = 0.0,
    spread: float = 2.0,
) -> pd.DataFrame:
    rows = []
    price = base_price
    for idx in range(bars):
        ts = start_utc + timedelta(minutes=tf_minutes * idx)
        o = price
        c = price + drift + (0.4 if idx % 2 == 0 else -0.2)
        h = max(o, c) + spread * 0.5
        l = min(o, c) - spread * 0.5
        rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
        price = c
    return pd.DataFrame(rows)


class TestTimeMarketAndMainLoop(unittest.TestCase):
    def test_killzone_silver_bullet_pre_news_and_dst(self):
        # 12:30 UTC Nov (EST) = 07:30 NY -> NY Pre-News & WIB active (19:30 WIB)
        nov_pre = datetime(2026, 11, 16, 12, 30, tzinfo=timezone.utc)
        info_pre = ict_time.get_ict_window_info(nov_pre)
        self.assertTrue(info_pre["in_kz"])
        self.assertTrue(info_pre["in_ny_pre_news"])
        self.assertFalse(info_pre["in_silver_bullet"])
        self.assertEqual(info_pre["kz_id"], "NY_20261116")
        self.assertTrue(ict_time.is_in_wib_active_window(nov_pre))

        # 15:15 UTC Nov (EST) = 10:15 NY -> NY Silver Bullet!
        nov_sb = datetime(2026, 11, 16, 15, 15, tzinfo=timezone.utc)
        info_sb = ict_time.get_ict_window_info(nov_sb)
        self.assertTrue(info_sb["in_kz"])
        self.assertTrue(info_sb["in_silver_bullet"])
        self.assertIn("Silver Bullet", info_sb["kz_label"])

        # 08:15 UTC Nov (EST) = 03:15 NY -> London Silver Bullet!
        ldn_sb = datetime(2026, 11, 16, 8, 15, tzinfo=timezone.utc)
        info_ldn = ict_time.get_ict_window_info(ldn_sb)
        self.assertTrue(info_ldn["in_london_kz"])
        self.assertTrue(info_ldn["in_silver_bullet"])
        self.assertEqual(info_ldn["kz_id"], "LDN_20261116")

        # Musim panas (EDT): 11:15 UTC Jul = 07:15 NY (18:15 WIB -> luar WIB window)
        jul_ny = datetime(2026, 7, 15, 11, 15, tzinfo=timezone.utc)
        self.assertTrue(ict_time.is_in_ict_killzone(jul_ny)[0])
        self.assertFalse(ict_time.is_in_wib_active_window(jul_ny))

    def test_market_closed_and_sunday_spot_gold_rollover_fix(self):
        # Jumat 16:59 NY (21:59 UTC Nov) masih buka, 17:00 NY tutup
        self.assertFalse(ict_time.is_forex_market_closed(datetime(2026, 11, 20, 21, 59, tzinfo=timezone.utc)))
        self.assertTrue(ict_time.is_forex_market_closed(datetime(2026, 11, 20, 22, 0, tzinfo=timezone.utc)))

        # Minggu 17:30 NY (22:30 UTC Nov): FX buka tetapi XAU/USD wajib masuk rollover/pre-open break sampai 18:00 NY
        sun_1730_ny = datetime(2026, 11, 22, 22, 30, tzinfo=timezone.utc)
        self.assertFalse(ict_time.is_forex_market_closed(sun_1730_ny))
        self.assertTrue(ict_time.is_xau_rollover_break(sun_1730_ny))

        # Minggu 18:00 NY (23:00 UTC Nov): XAU/USD resmi buka!
        sun_1800_ny = datetime(2026, 11, 22, 23, 0, tzinfo=timezone.utc)
        self.assertFalse(ict_time.is_xau_rollover_break(sun_1800_ny))

        # Senin 17:15 NY (22:15 UTC Nov): rollover harian
        self.assertTrue(ict_time.is_xau_rollover_break(datetime(2026, 11, 16, 22, 15, tzinfo=timezone.utc)))

    def test_split_closed_and_live_and_ttl_cache(self):
        start = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
        df = make_candles(start, 4, tf_minutes=15)
        closed_df, live, has_live = market_data.split_closed_and_live(
            df, 15, datetime(2026, 11, 16, 12, 50, tzinfo=timezone.utc)
        )
        self.assertTrue(has_live)
        self.assertEqual(len(closed_df), 3)
        self.assertEqual(live["datetime"], start + timedelta(minutes=45))

        # TwelveDataClient TTL cache mencegah panggilan HTTP berulang
        fake_session = MagicMock()
        rows = []
        for idx in range(40):
            ts = (start - timedelta(hours=4 * (40 - idx))).strftime("%Y-%m-%d %H:%M:%S")
            rows.append({"datetime": ts, "open": "2610", "high": "2615", "low": "2608", "close": "2612"})
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {"values": list(reversed(rows))}
        fake_session.get.return_value = fake_resp

        client = market_data.TwelveDataClient(api_key="dummy-key", session=fake_session, min_api_gap_seconds=0.0)
        d1 = client.fetch_series("XAU/USD", "4h", 40, min_bars=20, cache_ttl=3600, now_monotonic=100.0)
        d2 = client.fetch_series("XAU/USD", "4h", 40, min_bars=20, cache_ttl=3600, now_monotonic=200.0)
        self.assertIsNotNone(d1)
        self.assertIsNotNone(d2)
        self.assertEqual(client.api_calls_count, 1)

    def test_notifier_html_escaping_and_templates(self):
        now_kz = datetime(2026, 11, 16, 15, 10, tzinfo=timezone.utc)  # 10:10 NY Silver Bullet
        setup = {
            "direction": "BUY POI / LIMIT 🟢",
            "grade": "A+ NY Killzone 🔥 • 🎯 Silver Bullet",
            "htf_info": "BULLISH (DISCOUNT • 1H SSL Sweep & BOS)",
            "entry_val": "2603.49",
            "limit_zone": "2603.49 - 2604.75",
            "fvg_zone": "2602.50 - 2607.00",
            "fib_tag": "OTE 0.705 (0.618-0.786)",
            "fib_ext": "2624.98 (-0.272)",
            "sl": "2596.00 (-75 Pips)",
            "tp1": "2626.00 (+225 Pips • 1:3.0R • PDH)",
            "tp2": "2635.00 (+315 Pips • 1:4.2R • PWH)",
            "in_silver_bullet": True,
            "in_ny_pre_news": False,
            "note": "Sweep (ASIA_LOW) @ 2597.00 + CISD/MSS (<20%)",
        }
        poi_msg = notifier.build_poi_alert("XAU/USD", setup, now_kz)
        self.assertIn("TAHAP 1", poi_msg)
        self.assertIn("SILVER BULLET", poi_msg)
        self.assertIn("&amp; BOS", poi_msg)
        self.assertIn("&lt;20%", poi_msg)

        m5_sig = {
            "direction": "BUY LIMIT M5 SNIPER 🟢",
            "grade": "A+ M5 Confirmation",
            "htf_info": "BULLISH (DISCOUNT)",
            "entry_val": "2604.10",
            "poi_zone": "2602.50 - 2607.00",
            "fvg_zone": "2603.60 - 2604.60",
            "sl": "2599.20 (-49 Pips)",
            "tp1": "2626.00 (+219 Pips • 1:4.5R)",
            "tp2": "2635.00 (+309 Pips • 1:6.3R)",
            "in_silver_bullet": True,
            "in_ny_pre_news": False,
            "note": "Tap POI 15M -> M5 CISD/MSS + FVG",
        }
        m5_msg = notifier.build_m5_execution_alert("XAU/USD", m5_sig, now_kz)
        self.assertIn("TAHAP 2 • SNIPER M5", m5_msg)
        self.assertIn("<code>2604.10</code>", m5_msg)

        lc_msg = notifier.build_lifecycle_alert(
            {
                "event": "CANCELLED_FRONTRUN",
                "kind": "POI",
                "id": "XAU/USD_POI_BULL_1",
                "pair": "XAU/USD",
                "direction": "BULLISH",
                "entry": 2603.5,
                "sl": 2596.0,
                "tp1": 2626.0,
                "reason": "TP1 tersentuh <entry>",
            },
            digits=2,
            now_utc=now_kz,
        )
        self.assertIn("CANCEL SETUP (FRONT-RUN TP1)", lc_msg)
        self.assertIn("&lt;entry&gt;", lc_msg)

    def test_main_loop_sunday_rollover_gate_and_hybrid_alerts(self):
        sent_messages = []

        def _fake_send(msg):
            sent_messages.append(msg)
            return True

        def _run_one_cycle(now_dt, initial_status="OPEN", event_name="workflow_dispatch", emit_poi=True, emit_m5=False):
            sent_messages.clear()
            bot.STOP_EVENT.clear()
            df_15m = market_data.add_indicators(make_candles(now_dt - timedelta(hours=60), 240, tf_minutes=15))
            df_5m = market_data.add_indicators(make_candles(now_dt - timedelta(hours=10), 120, tf_minutes=5))

            def _fake_fetch(symbol, interval="15min", outputsize=500, cache_ttl=0):
                if interval == "5min":
                    return df_5m
                return df_15m

            def _fake_htf(df15, df_4h=None, df_1d=None, now_utc=None):
                return {
                    "bias": "BULLISH",
                    "model": "1H SSL Sweep",
                    "zone": "DISCOUNT",
                    "sh": 2630.0,
                    "sl": 2600.0,
                    "eq": 2615.0,
                    "bull_retracement": 0.7,
                    "bear_retracement": 0.3,
                    "liquidity": {"pools": [], "by_name": {"PDH": {"price": 2635.0, "swept": False}}},
                    "dol_above": [{"name": "PDH", "price": 2635.0}],
                    "dol_below": [],
                    "htf_pd_arrays": [],
                    "in_htf_bull_pd": True,
                    "in_htf_bear_pd": False,
                }

            def _fake_setup(pair, df15, cfg, now_utc=None, htf_ctx=None):
                win = ict_time.get_ict_window_info(now_utc)
                if emit_poi and win["in_kz"]:
                    return {
                        "has_setup": True,
                        "setup_type": "POI_15M",
                        "raw_direction": "BULLISH",
                        "direction": "BUY POI / LIMIT 🟢",
                        "grade": f"A+ {win['kz_label']}",
                        "order": f"BUY POI 🟢 [A+ {win['kz_label']}]",
                        "entry_val": "2603.50",
                        "entry_price": 2603.50,
                        "limit_low": 2603.50,
                        "limit_high": 2604.75,
                        "limit_zone": "2603.50 - 2604.75",
                        "fvg_bot": 2602.50,
                        "fvg_top": 2607.00,
                        "fvg_zone": "2602.50 - 2607.00",
                        "fib_tag": "OTE 0.705 (0.618-0.786)",
                        "fib_ext": "2625.00 (-0.272)",
                        "sl_price": 2596.00,
                        "sl": "2596.00 (-75 Pips)",
                        "tp1_price": 2626.00,
                        "tp1": "2626.00 (+225 Pips • 1:3.0R)",
                        "tp2_price": 2635.00,
                        "tp2": "2635.00 (+315 Pips • 1:4.2R)",
                        "range_15m": "2600.00 - 2625.00",
                        "setup_id": "XAU/USD_POI_BULL_20261116_0800",
                        "c3_ts": (now_dt - timedelta(minutes=30)).isoformat(),
                        "kz_id": win["kz_id"],
                        "in_silver_bullet": win["in_silver_bullet"],
                        "in_ny_pre_news": win["in_ny_pre_news"],
                        "is_fresh": True,
                        "htf_info": "BULLISH (DISCOUNT • 1H SSL Sweep)",
                        "note": "Sweep (PDL) + CISD/MSS",
                    }
                return {
                    "has_setup": False,
                    "order": "WAIT / NO SETUP ⚪",
                    "range_15m": "2600.00 - 2625.00",
                    "setup_id": None,
                    "is_fresh": False,
                    "htf_info": "BULLISH (DISCOUNT)",
                    "note": "Menunggu konfluensi.",
                }

            def _fake_m5(pair, poi, df5, cfg, now_utc=None):
                if not emit_m5:
                    return None
                return {
                    "has_setup": True,
                    "setup_type": "M5_SNIPER",
                    "poi_id": poi["poi_id"],
                    "signal_id": "XAU/USD_M5_BULL_20261116_0835",
                    "raw_direction": "BULLISH",
                    "direction": "BUY LIMIT M5 SNIPER 🟢",
                    "grade": "A+ M5 Confirmation",
                    "entry_price": 2604.20,
                    "entry_val": "2604.20",
                    "fvg_bot": 2603.70,
                    "fvg_top": 2604.70,
                    "fvg_zone": "2603.70 - 2604.70",
                    "poi_zone": "2602.50 - 2607.00",
                    "sl_price": 2600.00,
                    "sl": "2600.00 (-42 Pips)",
                    "tp1_price": 2626.00,
                    "tp1": "2626.00 (+218 Pips • 1:5.2R)",
                    "tp2_price": 2635.00,
                    "tp2": "2635.00 (+308 Pips • 1:7.3R)",
                    "kz_id": poi["kz_id"],
                    "in_silver_bullet": False,
                    "in_ny_pre_news": False,
                    "created_at": now_dt.isoformat(),
                    "htf_info": poi["htf_info"],
                    "note": "Tap POI 15M -> M5 CISD + FVG",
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
                    json.dump({"schema_version": 2, "market_status": initial_status, "triggered_setups": [], "active_pois": {}, "active_signals": {}}, f)

                with patch.object(bot, "STATE_FILE", state_path), \
                     patch.object(bot, "GITHUB_EVENT_NAME", event_name), \
                     patch.object(bot, "datetime", _FakeDatetime), \
                     patch.object(bot, "fetch_twelve_data", side_effect=_fake_fetch), \
                     patch.object(bot, "analyze_htf_narrative", side_effect=_fake_htf), \
                     patch.object(bot, "generate_trade_setup", side_effect=_fake_setup), \
                     patch.object(bot, "scan_m5_confirmation", side_effect=_fake_m5), \
                     patch.object(bot, "send_telegram", side_effect=_fake_send), \
                     patch.object(bot.STOP_EVENT, "wait", side_effect=_stop_after_wait):
                    bot.main()
                with open(state_path, "r", encoding="utf-8") as f:
                    saved_state = json.load(f)
                return list(sent_messages), saved_state

        # 1. Minggu 17:30 NY (22:30 UTC Nov) dengan state CLOSED -> JANGAN kirim MARKET OPEN!
        msgs, state = _run_one_cycle(datetime(2026, 11, 22, 22, 30, tzinfo=timezone.utc), "CLOSED", "repository_dispatch")
        self.assertEqual(len(msgs), 0)
        self.assertEqual(state["market_status"], "CLOSED")

        # 2. Minggu 18:00 NY (23:00 UTC Nov) -> baru kirim 1x MARKET OPEN!
        msgs, state = _run_one_cycle(datetime(2026, 11, 22, 23, 0, tzinfo=timezone.utc), "CLOSED", "repository_dispatch")
        self.assertEqual(len(msgs), 1)
        self.assertIn("MARKET OPEN", msgs[0])
        self.assertEqual(state["market_status"], "OPEN")

        # 3. London Killzone -> kirim Tahap 1 POI + Tahap 2 Sniper M5 dan simpan state v2
        msgs, state = _run_one_cycle(
            datetime(2026, 11, 16, 8, 5, tzinfo=timezone.utc),
            "OPEN",
            "workflow_dispatch",
            emit_poi=True,
            emit_m5=True,
        )
        self.assertEqual(len(msgs), 2)
        self.assertIn("TAHAP 1", msgs[0])
        self.assertIn("TAHAP 2 • SNIPER M5", msgs[1])
        self.assertIn("XAU/USD_POI_BULL_20261116_0800", state["triggered_setups"])
        self.assertIn("XAU/USD_M5_BULL_20261116_0835", state["triggered_setups"])
        self.assertEqual(state["active_pois"]["XAU/USD_POI_BULL_20261116_0800"]["status"], "CONFIRMED_M5")


if __name__ == "__main__":
    unittest.main()
