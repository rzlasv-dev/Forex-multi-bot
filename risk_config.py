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

# Masa hidup POI 15M (WATCHING_M5) sejak candle c3 tutup. Sebelumnya POI mati begitu Killzone berganti
# (POI 04:40 NY mati 20 menit kemudian). Sekarang berbasis waktu + batas rollover 17:00 NY.
POI_TTL_MINUTES = int(_env_float("POI_TTL_MINUTES", 240))
# Masa hidup Limit M5 yang belum terisi (PENDING) sejak sinyal terbentuk
SIGNAL_PENDING_TTL_MINUTES = int(_env_float("SIGNAL_PENDING_TTL_MINUTES", 120))
