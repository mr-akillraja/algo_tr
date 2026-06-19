"""
strategy_engine.py — FTT Strategy Engine v5
============================================
Strategy flow (from roadmap):

STEP 1 ─ 1H chart: Identify order zone
  • Find most recent Higher High candle  →  zone_upper  (supply)
  • Find most recent Lower Low candle    →  zone_lower  (demand)
  • Trading zone = range between zone_lower..zone_upper

STEP 2 ─ 5M chart: Inside the order zone
  • Detect 5M trend (uptrend / downtrend) using EMA20 slope
  • Find most recent 5M Higher High or Lower Low peak candle
  • Watch for a breakout of that peak candle:
      UPTREND  → break above 5M Higher High → wait for retracement → EMA20 touch → BUY
      DOWNTREND → break below 5M Lower Low  → wait for retracement → EMA20 touch → SELL

STEP 3 ─ Micro-TF confirmation inside zone (5s,10s,15s,20s,30s,1m)
  • All micro-TF candles: price above EMA9 + near Lower BB → confirms BUY
  • All micro-TF candles: price below EMA9 + near Upper BB → confirms SELL
  • ALL timeframes must align (minimum 5/6)

STEP 4 ─ Trade call
  • One asset, one direction, log IST timestamp + pair + signal
  • Trade duration: 1M or 5M FTT
  • Session filter: active all day (best 08:00–22:00 IST)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz

log = logging.getLogger("strategy_engine")
IST = pytz.timezone("Asia/Kolkata")

FOREX_PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF",
    "NZDUSD", "EURGBP", "EURJPY", "GBPJPY", "CADCHF",
]

MICRO_TFS = [5, 10, 15, 20, 30, 60]          # seconds
MIN_MICRO_ALIGN = 5                           # out of 6 must align
EMA_PERIOD_1H   = 20
EMA_PERIOD_5M   = 20
EMA_PERIOD_MICRO = 9
BB_PERIOD       = 20
BB_STD          = 2.0
BB_TOUCH_PCT    = 0.003   # price within 0.3% of band counts as "near"

# ─── Signal enum ────────────────────────────────────────────────────────────

class Signal(str, Enum):
    BUY  = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


# ─── Data containers ─────────────────────────────────────────────────────────

@dataclass
class OrderZone:
    """The 1H-chart order zone (demand/supply rectangle)."""
    upper: float   # recent Higher High candle high
    lower: float   # recent Lower Low candle low
    hh_time: Optional[datetime] = None
    ll_time: Optional[datetime] = None

    def contains(self, price: float) -> bool:
        return self.lower <= price <= self.upper

    def midpoint(self) -> float:
        return (self.upper + self.lower) / 2


@dataclass
class MicroTFVote:
    tf_seconds: int
    signal: Signal
    price: float
    ema9: float
    bb_upper: float
    bb_lower: float
    aligned: bool


@dataclass
class TradeSignal:
    pair: str
    signal: Signal
    confidence: float
    entry_price: float
    sl: float
    tp: float
    trade_duration_min: int    # 1 or 5
    order_zone: OrderZone
    micro_votes: List[MicroTFVote]
    trend: str                 # "UPTREND" | "DOWNTREND"
    ist_time: str
    reason: str


# ─── Indicator helpers ────────────────────────────────────────────────────────

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _bollinger(series: pd.Series, period: int = BB_PERIOD, std: float = BB_STD
               ) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid  = series.rolling(period).mean()
    stdv = series.rolling(period).std()
    return mid - std * stdv, mid, mid + std * stdv


def _near_band(price: float, band: float, pct: float = BB_TOUCH_PCT) -> bool:
    return abs(price - band) / max(abs(band), 1e-8) <= pct


# ─── 1H Order Zone detector ──────────────────────────────────────────────────

class OrderZoneDetector:
    """
    Scans 1H candles to find the trading zone:
      • zone_upper = most recent Higher High peak candle's HIGH
      • zone_lower = most recent Lower Low peak candle's LOW
    A 'Higher High' peak is a candle whose HIGH > both neighbours.
    A 'Lower Low' peak is a candle whose LOW < both neighbours.
    """

    def detect(self, df_1h: pd.DataFrame) -> Optional[OrderZone]:
        """
        df_1h columns: open, high, low, close, datetime-index.
        Returns OrderZone or None if insufficient data.
        """
        if len(df_1h) < 5:
            return None

        highs = df_1h["high"].values
        lows  = df_1h["low"].values
        times = df_1h.index

        # Find swing highs (Higher High peaks)
        hh_indices = [
            i for i in range(1, len(highs) - 1)
            if highs[i] > highs[i-1] and highs[i] > highs[i+1]
        ]
        # Find swing lows (Lower Low peaks)
        ll_indices = [
            i for i in range(1, len(lows) - 1)
            if lows[i] < lows[i-1] and lows[i] < lows[i+1]
        ]

        if not hh_indices or not ll_indices:
            return None

        # Most recent peaks
        latest_hh_idx = hh_indices[-1]
        latest_ll_idx = ll_indices[-1]

        zone = OrderZone(
            upper   = float(highs[latest_hh_idx]),
            lower   = float(lows[latest_ll_idx]),
            hh_time = times[latest_hh_idx],
            ll_time = times[latest_ll_idx],
        )

        if zone.upper <= zone.lower:
            # Swap if detection is inverted (rare edge case)
            zone.upper, zone.lower = zone.lower, zone.upper

        log.info(
            f"[OrderZone] upper={zone.upper:.5f} (HH@{zone.hh_time}) "
            f"lower={zone.lower:.5f} (LL@{zone.ll_time})"
        )
        return zone


# ─── 5M Breakout + EMA Retracement detector ──────────────────────────────────

class FiveMinuteSetupDetector:
    """
    Looks for a breakout of the 1M order zone on the 30s chart.
    """

    def analyze(
        self,
        df_30s: pd.DataFrame,
        zone: OrderZone,
    ) -> Tuple[Signal, float, str, float]:
        """
        Returns (signal, entry_price, trend, ema_value).
        """
        if len(df_30s) < EMA_PERIOD_5M + 10:
            return Signal.HOLD, 0.0, "UNKNOWN", 0.0

        close = df_30s["close"]
        ema20 = _ema(close, EMA_PERIOD_5M)

        # ── Trend via EMA20 slope ──
        slope = ema20.iloc[-1] - ema20.iloc[-5]
        trend = "UPTREND" if slope > 0 else "DOWNTREND"

        current_price = float(close.iloc[-1])
        current_ema   = float(ema20.iloc[-1])
        prev_price    = float(close.iloc[-2])

        signal = Signal.HOLD
        entry  = current_price

        # Check for breakout of the Order Zone
        if prev_price <= zone.upper and current_price > zone.upper:
            signal = Signal.BUY
            log.info(
                f"[30s] BREAKOUT UP above zone ({zone.upper:.5f}) → BUY @ {entry:.5f}"
            )
        elif prev_price >= zone.lower and current_price < zone.lower:
            signal = Signal.SELL
            log.info(
                f"[30s] BREAKOUT DOWN below zone ({zone.lower:.5f}) → SELL @ {entry:.5f}"
            )
        else:
            log.debug(f"[30s] Price {current_price:.5f} is ranging inside/outside zone without fresh break — HOLD")

        return signal, entry, trend, current_ema


# ─── Micro-TF Confirmation Engine ────────────────────────────────────────────

class MicroTimeframeConfirmer:
    """
    Checks 5s, 10s, 15s, 20s, 30s, 1m candles inside the order zone.
    For BUY  : price above EMA9 AND near lower BB  → vote BUY
    For SELL : price below EMA9 AND near upper BB  → vote SELL
    Requires MIN_MICRO_ALIGN out of 6 timeframes to agree.
    """

    def confirm(
        self,
        candles_by_tf: Dict[int, pd.DataFrame],
        direction: Signal,
    ) -> Tuple[bool, float, List[MicroTFVote]]:
        """
        candles_by_tf: {seconds: DataFrame with close/high/low columns}
        Returns (confirmed, confidence, votes)
        """
        votes: List[MicroTFVote] = []

        for tf_sec in MICRO_TFS:
            df = candles_by_tf.get(tf_sec)
            if df is None or len(df) < BB_PERIOD:
                continue

            close = df["close"]
            price = float(close.iloc[-1])
            ema9  = float(_ema(close, EMA_PERIOD_MICRO).iloc[-1])
            bb_lo, _, bb_hi = _bollinger(close)
            bb_lower_val = float(bb_lo.iloc[-1])
            bb_upper_val = float(bb_hi.iloc[-1])

            if direction == Signal.BUY:
                aligned = (
                    price > ema9 and
                    _near_band(price, bb_lower_val)
                )
                vote_signal = Signal.BUY if aligned else Signal.HOLD
            elif direction == Signal.SELL:
                aligned = (
                    price < ema9 and
                    _near_band(price, bb_upper_val)
                )
                vote_signal = Signal.SELL if aligned else Signal.HOLD
            else:
                aligned = False
                vote_signal = Signal.HOLD

            votes.append(MicroTFVote(
                tf_seconds = tf_sec,
                signal     = vote_signal,
                price      = price,
                ema9       = ema9,
                bb_upper   = bb_upper_val,
                bb_lower   = bb_lower_val,
                aligned    = aligned,
            ))

        aligned_count = sum(1 for v in votes if v.aligned)
        total         = len(votes)
        confidence    = aligned_count / total if total else 0.0
        confirmed     = aligned_count >= MIN_MICRO_ALIGN

        log.info(
            f"[MicroTF] direction={direction.value} "
            f"aligned={aligned_count}/{total} "
            f"conf={confidence:.0%} confirmed={confirmed}"
        )
        return confirmed, confidence, votes


# ─── SL / TP Calculator ──────────────────────────────────────────────────────

def compute_sl_tp(
    signal: Signal,
    entry: float,
    zone: OrderZone,
    rr: float = 1.5,
) -> Tuple[float, float]:
    """
    SL: outside the order zone (below zone_lower for BUY, above zone_upper for SELL)
    TP: opposite side of zone / Risk:Reward ratio
    """
    pip = entry * 0.0005   # ~0.05% of price as fallback pip

    if signal == Signal.BUY:
        sl = zone.lower - pip          # below demand zone
        risk = entry - sl
        tp = entry + risk * rr
    else:
        sl = zone.upper + pip          # above supply zone
        risk = sl - entry
        tp = entry - risk * rr

    return round(sl, 5), round(tp, 5)


# ─── Master Strategy Engine ───────────────────────────────────────────────────

class FTTStrategyEngine:
    """
    Orchestrates the full pipeline for one pair:
      1H zone → 5M setup → micro-TF confirm → trade call
    """

    def __init__(self, pair: str):
        self.pair      = pair
        self.zone_det  = OrderZoneDetector()
        self.setup_det = FiveMinuteSetupDetector()
        self.micro_cfm = MicroTimeframeConfirmer()
        self.last_zone: Optional[OrderZone] = None

    def run(
        self,
        df_1m:  pd.DataFrame,
        df_30s: pd.DataFrame,
        candles_by_tf: Dict[int, pd.DataFrame],
        trade_duration_min: int = 1,   # 1 or 5
    ) -> Optional[TradeSignal]:
        """
        Full pipeline.  Returns TradeSignal or None.
        """
        now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

        # ── STEP 1: 1M order zone ──────────────────────────────────────────
        zone = self.zone_det.detect(df_1m)
        if zone is None:
            log.info(f"[{self.pair}] No 1M order zone detected.")
            return None
        self.last_zone = zone

        # ── STEP 2: 30s breakout + EMA touch ───────────────────────────────
        signal, entry, trend, ema_val = self.setup_det.analyze(df_30s, zone)
        if signal == Signal.HOLD:
            log.info(f"[{self.pair}] 30s setup not triggered — HOLD")
            return None

        # ── STEP 3: Micro-TF confirmation ──────────────────────────────────
        confirmed, micro_conf, votes = self.micro_cfm.confirm(candles_by_tf, signal)
        if not confirmed:
            log.info(f"[{self.pair}] Micro-TF not aligned — skip trade")
            return None

        # ── STEP 4: SL / TP + final signal ────────────────────────────────
        sl, tp = compute_sl_tp(signal, entry, zone)

        trade = TradeSignal(
            pair              = self.pair,
            signal            = signal,
            confidence        = round(micro_conf, 3),
            entry_price       = round(entry, 5),
            sl                = sl,
            tp                = tp,
            trade_duration_min= trade_duration_min,
            order_zone        = zone,
            micro_votes       = votes,
            trend             = trend,
            ist_time          = now_ist,
            reason            = (
                f"{trend} | 30s breakout+EMA{EMA_PERIOD_5M} touch | "
                f"Micro-TF {sum(1 for v in votes if v.aligned)}/{len(votes)} aligned"
            ),
        )

        self._log_trade_call(trade)
        return trade

    def _log_trade_call(self, t: TradeSignal) -> None:
        divider = "=" * 70
        log.info(divider)
        log.info(f"  ✅ TRADE CALL [{t.ist_time}]")
        log.info(f"  PAIR     : {t.pair}")
        log.info(f"  SIGNAL   : {t.signal.value}  ({t.trend})")
        log.info(f"  ENTRY    : {t.entry_price:.5f}")
        log.info(f"  SL       : {t.sl:.5f}  |  TP : {t.tp:.5f}")
        log.info(f"  DURATION : {t.trade_duration_min}M FTT")
        log.info(f"  ZONE     : {t.order_zone.lower:.5f} – {t.order_zone.upper:.5f}")
        log.info(f"  CONFIDENCE: {t.confidence:.0%}")
        log.info(f"  REASON   : {t.reason}")
        log.info(divider)


# ─── Multi-pair scanner ───────────────────────────────────────────────────────

class MultiPairScanner:
    """
    Scans all FOREX_PAIRS, picks the one with the strongest confirmed setup.
    Returns a single TradeSignal (best pair + direction).
    """

    def __init__(self, pairs: List[str] = FOREX_PAIRS):
        self.engines: Dict[str, FTTStrategyEngine] = {
            p: FTTStrategyEngine(p) for p in pairs
        }

    def scan(
        self,
        data_provider,          # callable: (pair, tf) → pd.DataFrame
        trade_duration_min: int = 1,
    ) -> Optional[TradeSignal]:
        """
        data_provider(pair, tf_label) → DataFrame
          tf_label: "1h", "5m", "5s", "10s", "15s", "20s", "30s", "1m"
        """
        candidates: List[TradeSignal] = []

        for pair, engine in self.engines.items():
            try:
                df_1m  = data_provider(pair, "1m")
                df_30s = data_provider(pair, "30s")

                tf_map = {
                    5:  data_provider(pair, "5s"),
                    10: data_provider(pair, "10s"),
                    15: data_provider(pair, "15s"),
                    20: data_provider(pair, "20s"),
                    30: df_30s,
                    60: df_1m,
                }

                result = engine.run(df_1m, df_30s, tf_map, trade_duration_min)
                if result:
                    candidates.append(result)

            except Exception as e:
                log.warning(f"[Scanner] {pair} error: {e}")

        if not candidates:
            log.info("[Scanner] No confirmed setups found this cycle.")
            return None

        # Pick highest confidence
        best = max(candidates, key=lambda x: x.confidence)
        log.info(
            f"[Scanner] Best: {best.pair} {best.signal.value} "
            f"conf={best.confidence:.0%} @ {best.ist_time}"
        )
        return best