from __future__ import annotations

import os


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# Biaya eksekusi broker (default: Exness Standard XAUUSD, rata-rata spread 24 jam ~0.25 USD/oz).
# Harga Twelve Data diperlakukan sebagai harga BID (chart MT4/MT5).
#  - BUY  : entry terisi di ASK, SL/TP tertutup di BID
#  - SELL : entry terisi di BID, SL/TP tertutup di ASK (= BID + spread)
SPREAD_USD = _env_float("SPREAD_USD", 0.25)
SLIPPAGE_USD = _env_float("SLIPPAGE_USD", 0.05)  # slippage rata-rata saat stop order tereksekusi

# Batas jarak (bar) antara origin sweep/BOS dan candle displacement (c2) FVG
MAX_FVG_FROM_ORIGIN_BARS_15M = 6

# Jumlah hari jurnal harian yang disimpan untuk rekap
JOURNAL_RETENTION_DAYS = 14
