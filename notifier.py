from __future__ import annotations

import html
import re
from datetime import datetime

from ict_time import WIB_TZ, ensure_utc, get_current_session, is_in_ict_killzone

_HTML_TAG_RE = re.compile(r"<(/?)(b|i|u|s|code|pre)\b[^>]*>", re.IGNORECASE)


def truncate_telegram_html(message: str, limit: int = 4090) -> str:
    """
    Memotong pesan HTML Telegram secara aman tanpa membelah tag (<pre>, <b>, dll.)
    atau HTML entity agar Telegram tidak membalas HTTP 400.
    """
    if len(message) <= limit:
        return message

    suffix = "\n…"
    lines = message.splitlines(keepends=True)
    kept: list[str] = []
    open_stack: list[str] = []
    cur_len = 0

    for line in lines:
        closing_reserve = sum(len(t) + 3 for t in open_stack) + len(suffix) + 20
        if cur_len + len(line) + closing_reserve > limit:
            break
        kept.append(line)
        cur_len += len(line)
        for m in _HTML_TAG_RE.finditer(line):
            is_close = bool(m.group(1))
            tag = m.group(2).lower()
            if not is_close:
                open_stack.append(tag)
            elif open_stack and open_stack[-1] == tag:
                open_stack.pop()

    if not kept:
        # Fallback baris tunggal super panjang: strip tag agar tidak pernah invalid HTML
        plain = re.sub(r"<[^>]+>", "", message)
        return plain[: max(0, limit - len(suffix))] + suffix

    body = "".join(kept).rstrip() + suffix
    for tag in reversed(open_stack):
        body += f"</{tag}>"
    return body[:limit]


def build_poi_alert(pair: str, setup: dict, now_utc: datetime | None = None) -> str:
    """Alert Tahap 1: Zona POI 15M + Opsi Limit Zone + Pantauan M5 Sniper Aktif."""
    now_wib = ensure_utc(now_utc).astimezone(WIB_TZ)
    fib_tag = setup.get("fib_tag") or setup.get("fib_info", "-")
    fib_ext = setup.get("fib_ext")
    limit_zone = setup.get("limit_zone") or setup.get("entry_val", "-")
    rr_edge = setup.get("rr_edge")

    plan_lines = [
        f"POI FVG : {setup['fvg_zone']}",
        f"Limit   : {limit_zone} (Opt: {setup['entry_val']})",
        f"Fib     : {fib_tag}",
    ]
    if fib_ext:
        plan_lines.append(f"Ext     : {fib_ext}")
    plan_lines.extend([
        f"SL      : {setup['sl']}",
        f"TP 1    : {setup['tp1']}",
        f"TP 2    : {setup['tp2']}",
    ])
    if rr_edge:
        plan_lines.append(f"RR Tepi : {rr_edge}")
    plan_block = html.escape("\n".join(plan_lines))

    badges = []
    if setup.get("counter_htf"):
        badges.append("⚠️ HIGH RISK (COUNTER-HTF 4H)")
    if setup.get("in_silver_bullet"):
        badges.append("🎯 SILVER BULLET")
    if setup.get("in_ny_pre_news"):
        badges.append("⚠️ PRE-NEWS 08:30 NY")
    badge_line = f"🏷️ <b>Tag:</b> {html.escape(' • '.join(badges))}\n" if badges else ""

    return (
        f"🚨 <b>[TAHAP 1 • ZONA POI 15M] {html.escape(setup['direction'])} · {html.escape(pair)}</b>\n"
        f"🏅 <b>Grade:</b> {html.escape(setup['grade'])}\n"
        f"{badge_line}"
        f"🕒 <code>{now_wib.strftime('%H:%M')} WIB</code> · <b>HTF:</b> {html.escape(setup['htf_info'])}\n"
        f"─────────────────\n"
        f"🎯 <b>Opsi Limit Zone:</b> <code>{html.escape(limit_zone)}</code>\n"
        f"<pre>{plan_block}</pre>\n"
        f"💡 <b>Konfluensi:</b> <i>{html.escape(setup['note'])}</i>\n"
        f"🔎 <i>Bot memantau konfirmasi entry tajam di M5 saat harga menyentuh zona POI.</i>"
    )


def build_m5_execution_alert(pair: str, m5_sig: dict, now_utc: datetime | None = None) -> str:
    """Alert Tahap 2: Sinyal Eksekusi Sniper M5 di dalam Zona POI 15M."""
    now_wib = ensure_utc(now_utc).astimezone(WIB_TZ)
    plan_lines = [
        f"POI 15M : {m5_sig['poi_zone']}",
        f"M5 FVG  : {m5_sig['fvg_zone']}",
        f"SL      : {m5_sig['sl']}",
        f"TP 1    : {m5_sig['tp1']}",
        f"TP 2    : {m5_sig['tp2']}",
    ]
    plan_block = html.escape("\n".join(plan_lines))

    badges = []
    if m5_sig.get("counter_htf"):
        badges.append("⚠️ HIGH RISK (COUNTER-HTF 4H)")
    if m5_sig.get("in_silver_bullet"):
        badges.append("🎯 SILVER BULLET")
    if m5_sig.get("in_ny_pre_news"):
        badges.append("⚠️ PRE-NEWS 08:30 NY")
    badge_line = f"🏷️ <b>Tag:</b> {html.escape(' • '.join(badges))}\n" if badges else ""

    return (
        f"⚡ <b>[TAHAP 2 • SNIPER M5] {html.escape(m5_sig['direction'])} · {html.escape(pair)}</b>\n"
        f"🏅 <b>Grade:</b> {html.escape(m5_sig['grade'])}\n"
        f"{badge_line}"
        f"🕒 <code>{now_wib.strftime('%H:%M')} WIB</code> · <b>HTF:</b> {html.escape(m5_sig['htf_info'])}\n"
        f"─────────────────\n"
        f"🎯 <b>Entry M5:</b> <code>{html.escape(m5_sig['entry_val'])}</code>\n"
        f"<pre>{plan_block}</pre>\n"
        f"💡 <b>Konfluensi:</b> <i>{html.escape(m5_sig['note'])}</i>\n"
        f"⚠️ <i>Risiko maks 0.5%–1% ekuitas · Bot mengirim pembatalan otomatis jika invalid/front-run.</i>"
    )


def build_lifecycle_alert(ev: dict, digits: int = 2, now_utc: datetime | None = None) -> str:
    now_wib = ensure_utc(now_utc).astimezone(WIB_TZ)
    event_type = ev["event"]
    icon_map = {
        "ENTRY_FILLED": "✅ <b>ENTRY TRIGGERED</b>",
        "TP1_HIT": "💰 <b>TP 1 HIT (PARTIAL &amp; GESER SL KE BE)</b>",
        "TP2_HIT": "🏆 <b>TP 2 HIT (TARGET TUNTAS)</b>",
        "SL_HIT": "🛑 <b>STOP LOSS HIT</b>",
        "CLOSED_BE": "🛡️ <b>CLOSED BREAKEVEN</b>",
        "CANCELLED_FRONTRUN": "❌ <b>CANCEL SETUP (FRONT-RUN TP1)</b>",
        "CANCELLED_INVALIDATED": "❌ <b>CANCEL SETUP (INVALIDATED)</b>",
        "CANCELLED_BIAS_FLIP": "🔄 <b>CANCEL SETUP (BIAS HTF BERBALIK)</b>",
        "EXPIRED_KZ": "⏰ <b>SETUP EXPIRED (KILLZONE BERAKHIR)</b>",
    }
    header = icon_map.get(event_type, f"ℹ️ <b>{html.escape(event_type)}</b>")
    kind_lbl = "POI 15M" if ev.get("kind") == "POI" else "Sinyal M5"

    detail_lines = [
        f"ID    : {ev['id']}",
        f"Arah  : {ev['direction']}",
        f"Entry : {float(ev['entry']):.{digits}f}",
        f"SL    : {float(ev['sl']):.{digits}f}",
        f"TP 1  : {float(ev['tp1']):.{digits}f}",
    ]
    if event_type in ("TP1_HIT", "TP2_HIT", "SL_HIT", "CLOSED_BE") and ev.get("pnl_r") is not None:
        detail_lines.append(f"PnL   : {float(ev['pnl_r']):+.2f}R")
    details = "\n".join(detail_lines)

    return (
        f"{header} · <b>{html.escape(ev['pair'])}</b> ({kind_lbl})\n"
        f"🕒 <code>{now_wib.strftime('%H:%M')} WIB</code>\n"
        f"<pre>{html.escape(details)}</pre>\n"
        f"📝 <i>{html.escape(str(ev.get('reason', '-')))}</i>"
    )


def build_daily_recap(stats: dict, now_utc: datetime | None = None) -> str:
    """Rekap harian saat istirahat market (~05:00 WIB / 17:00 NY)."""
    now_wib = ensure_utc(now_utc).astimezone(WIB_TZ)
    day_lbl = str(stats.get("trading_day", "-"))

    lines = [
        f"Sinyal M5 : {stats['sig_total']} total",
        f"  Valid   : {stats['sig_valid']} (TP2:{stats['sig_tp2']} • TP1:{stats['sig_tp1']} • BE:{stats['sig_be']})",
        f"  Kena SL : {stats['sig_sl']}",
        f"  Running : {stats['sig_running']}",
        f"  Unfilled: {stats['sig_unfilled']} (FR:{stats['sig_frontrun']} • Inv:{stats['sig_invalid']} • Exp:{stats['sig_expired']})",
        f"Winrate   : {stats['winrate_pct']:.1f}% | Net R: {stats['net_r']:+.2f}R",
    ]
    if stats.get("high_risk_total", 0) > 0:
        lines.append(
            f"High Risk : {stats['high_risk_total']} (Valid:{stats['high_risk_valid']} • SL:{stats['high_risk_sl']})"
        )
    lines.append(
        f"POI 15M   : {stats['poi_total']} total "
        f"(M5:{stats['poi_confirmed']} • Inv:{stats['poi_invalid']} • FR:{stats['poi_frontrun']} • Exp:{stats['poi_expired']})"
    )
    summary_block = html.escape("\n".join(lines))

    if stats["sig_total"] == 0 and stats["poi_total"] == 0:
        footer = "Pasar tidak membentuk konfluensi valid pada sesi hari ini."
    else:
        footer = "Angka PnL sudah memperhitungkan spread & slippage Exness (Bid/Ask)."

    return (
        f"📊 <b>REKAP HARIAN XAU/USD · ISTIRAHAT MARKET</b>\n"
        f"📅 Trading Day <code>{html.escape(day_lbl)}</code> · 🕒 <code>{now_wib.strftime('%H:%M')} WIB</code>\n"
        f"─────────────────\n"
        f"<pre>{summary_block}</pre>\n"
        f"📝 <i>{html.escape(footer)}</i>"
    )


def _format_liquidity_map(htf_ctx: dict, digits: int) -> str:
    by_name = htf_ctx.get("liquidity", {}).get("by_name", {})
    parts = []
    for key in ("PDH", "PDL", "ASIA_HIGH", "ASIA_LOW", "LONDON_HIGH", "LONDON_LOW"):
        if key in by_name:
            item = by_name[key]
            mark = "✓" if item["swept"] else "•"
            short = key.replace("ASIA_", "AS ").replace("LONDON_", "LDN ").replace("_", "")
            parts.append(f"{short}:{item['price']:.{digits}f}{mark}")
    return " | ".join(parts) if parts else "Menunggu data sesi"


def build_actionable_dashboard(
    data_dict: dict,
    setups_cache: dict,
    portfolio: dict,
    htf_cache: dict | None = None,
    state: dict | None = None,
    header_title: str | None = None,
    now_utc: datetime | None = None,
) -> str | None:
    valid_pairs = {k: v for k, v in data_dict.items() if v is not None}
    if not valid_pairs:
        return None

    now_utc = ensure_utc(now_utc)
    now_wib = now_utc.astimezone(WIB_TZ)
    session = get_current_session(now_utc)
    _, kz_label = is_in_ict_killzone(now_utc)

    title = header_title or "⚡ <b>OUTLOOK XAU/USD (UPDATE 3 JAM)</b>"
    msg = (
        f"{title}\n"
        f"🕒 <code>{now_wib.strftime('%H:%M')} WIB</code> · <b>{html.escape(session)}</b> ({html.escape(kz_label)})\n"
        f"─────────────────\n"
    )

    sections = []
    for pair, df in valid_pairs.items():
        cfg = portfolio[pair]
        curr = df.iloc[-1]
        setup = setups_cache.get(pair) or {
            "has_setup": False,
            "order": "WAIT / NO SETUP ⚪",
            "range_15m": "-",
            "htf_info": "-",
            "note": "Menunggu konfluensi.",
        }
        digits = cfg["digits"]
        htf_ctx = (htf_cache or {}).get(pair, {})
        liq_line = _format_liquidity_map(htf_ctx, digits) if htf_ctx else "-"

        watching_count = sum(
            1
            for p in (state or {}).get("active_pois", {}).values()
            if p.get("pair") == pair and p.get("status") == "WATCHING_M5"
        )
        open_sig_count = sum(
            1
            for s in (state or {}).get("active_signals", {}).values()
            if s.get("pair") == pair and s.get("status") in ("PENDING", "FILLED", "TP1_HIT")
        )

        block = (
            f"🏆 <b>{html.escape(pair)}</b> · Live <code>{curr['close']:.{digits}f}</code> "
            f"<i>(ATR {curr['atr']:.{digits}f})</i>\n"
        )

        if setup.get("has_setup"):
            fib_tag = setup.get("fib_tag") or setup.get("fib_info", "-")
            info_lines = [
                f"Bias HTF: {setup['htf_info']}",
                f"15M Rng : {setup['range_15m']}",
                f"Liq Map : {liq_line}",
                f"POI FVG : {setup['fvg_zone']}",
                f"Limit   : {setup.get('limit_zone', setup['entry_val'])}",
                f"Fib     : {fib_tag}",
                f"SL      : {setup['sl']}",
                f"TP 1    : {setup['tp1']}",
            ]
            block += (
                f"🎯 <b>{html.escape(setup['order'])}</b> · Opt "
                f"<code>{html.escape(setup['entry_val'])}</code>\n"
            )
        else:
            info_lines = [
                f"Status  : {setup['order']}",
                f"Bias HTF: {setup['htf_info']}",
                f"15M Rng : {setup['range_15m']}",
                f"Liq Map : {liq_line}",
                f"Pantauan: {watching_count} POI M5 • {open_sig_count} Sinyal Aktif",
            ]

        block += f"<pre>{html.escape(chr(10).join(info_lines))}</pre>\n"
        block += f"📝 <i>{html.escape(str(setup['note']))}</i>"
        sections.append(block)

    return msg + "\n\n".join(sections)


def build_single_shot_alert(pair: str, setup: dict, now_utc: datetime) -> str:
    """Wrapper kompatibel menuju build_poi_alert."""
    return build_poi_alert(pair, setup, now_utc)
