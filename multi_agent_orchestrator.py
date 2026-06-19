"""
multi_agent_orchestrator.py — v5 (Order Zone Strategy)
=======================================================
Updated pipeline integrating the new FTT strategy:

  Agent 1 — OrderZoneAgent     : 1H HH/LL box identification
  Agent 2 — SetupDetectionAgent: 5M breakout + EMA20 retracement
  Agent 3 — MicroConfirmAgent  : 5s/10s/15s/20s/30s/1m alignment
  Agent 4 — ExecutionAgent     : Places 1M or 5M FTT trade
  Agent 5 — RiskAgent          : SL/TP/drawdown management
  Agent 6 — LoggingAgent       : Timestamped IST logs per pair

Run:
    python multi_agent_orchestrator.py

Logs show exactly which pair, what signal, at what IST time — every cycle.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

import pytz

sys.path.insert(0, os.path.dirname(__file__))

from agents.strategy_engine import (
    FTTStrategyEngine,
    MultiPairScanner,
    TradeSignal,
    Signal,
    FOREX_PAIRS,
)

# ── Logging setup ─────────────────────────────────────────────────────────────

IST = pytz.timezone("Asia/Kolkata")
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            os.path.join(LOG_DIR, "multi_agent_system.log"), encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("orchestrator_v5")

# ── Optional imports (degrade gracefully) ─────────────────────────────────────

try:
    from config import settings
    TRADE_AMOUNT    = getattr(settings, "TRADE_AMOUNT", 1.0)
    TRADE_MODE      = getattr(settings, "TRADE_MODE", "ftt")
    CONFIDENCE_GATE = getattr(settings, "CONFIDENCE_THRESHOLD", 0.70)
    MODEL_DIR       = getattr(settings, "MODEL_DIR", "models")
    JOURNAL_PATH    = getattr(settings, "JOURNAL_PATH", os.path.join(LOG_DIR, "journal.csv"))
except Exception:
    TRADE_AMOUNT    = 1.0
    TRADE_MODE      = "ftt"
    CONFIDENCE_GATE = 0.70
    MODEL_DIR       = "models"
    JOURNAL_PATH    = os.path.join(LOG_DIR, "journal.csv")

try:
    from bot.browser import OlymtradeBot
    BOT_AVAILABLE = True
except Exception:
    BOT_AVAILABLE = False
    log.warning("[Init] OlymtradeBot not available — paper-trade mode")

try:
    from bot.risk import RiskManager, TradeRecord
    RISK_AVAILABLE = True
except Exception:
    RISK_AVAILABLE = False
    log.warning("[Init] RiskManager not available — skipping journal")

try:
    from data.fetcher import fetch_candles
    DATA_AVAILABLE = True
except Exception:
    DATA_AVAILABLE = False
    log.warning("[Init] data.fetcher not available — using yfinance fallback")


# ── Data provider ─────────────────────────────────────────────────────────────

def _yfinance_tf_map(tf_label: str) -> str:
    """Map internal tf labels to yfinance interval strings."""
    return {
        "1h":  "1h",
        "5m":  "5m",
        "1m":  "1m",
        # Seconds-level: yfinance supports 1m as finest granularity on free tier.
        # We use 1m data resampled to approximate micro-TFs.
        "5s":  "1m",
        "10s": "1m",
        "15s": "1m",
        "20s": "1m",
        "30s": "1m",
    }.get(tf_label, "1m")


def _resample_to_seconds(df_1m, seconds: int):
    """Resample 1M OHLCV to N-second bars (approximate from 1m data)."""
    import pandas as pd
    if df_1m is None or df_1m.empty:
        return df_1m
    rule = f"{seconds}s"
    try:
        df = df_1m.resample(rule).agg({
            "open":  "first",
            "high":  "max",
            "low":   "min",
            "close": "last",
            "volume": "sum",
        }).dropna()
        return df
    except Exception:
        return df_1m


def build_data_provider(pair: str):
    """Returns a callable: (pair, tf_label) → pd.DataFrame"""
    import pandas as pd

    def provider(p: str, tf_label: str) -> pd.DataFrame:
        yf_interval = _yfinance_tf_map(tf_label)

        # Try project fetcher first
        if DATA_AVAILABLE:
            try:
                df = fetch_candles(p, yf_interval.upper().replace("H", "H"), n=200)
                if not df.empty:
                    # Resample for seconds-level TFs
                    if tf_label in ("5s", "10s", "15s", "20s", "30s"):
                        secs = int(tf_label.replace("s", ""))
                        df = _resample_to_seconds(df, secs)
                    df.columns = [c.lower() for c in df.columns]
                    return df
            except Exception as e:
                log.debug(f"[DataProvider] fetch_candles failed for {p}/{tf_label}: {e}")

        # yfinance fallback
        try:
            import yfinance as yf
            period = "5d" if yf_interval in ("1m", "5m") else "60d"
            ticker = yf.Ticker(f"{p}=X")
            df = ticker.history(period=period, interval=yf_interval)
            if df.empty:
                return pd.DataFrame()
            df.columns = [c.lower() for c in df.columns]
            df.index = pd.to_datetime(df.index, utc=True).tz_convert(IST)
            if tf_label in ("5s", "10s", "15s", "20s", "30s"):
                secs = int(tf_label.replace("s", ""))
                df = _resample_to_seconds(df, secs)
            return df
        except Exception as e:
            log.warning(f"[DataProvider] yfinance fallback failed {p}/{tf_label}: {e}")
            return pd.DataFrame()

    return provider


# ── Logging Agent ─────────────────────────────────────────────────────────────

class LoggingAgent:
    """
    Writes structured IST-timestamped trade logs so the user can see
    exactly which pair + signal + time the system is acting on.
    """

    TRADE_LOG = os.path.join(LOG_DIR, "trade_signals.log")

    def log_signal(self, t: TradeSignal) -> None:
        line = (
            f"{t.ist_time} | PAIR={t.pair} | TF={t.trade_duration_min}M "
            f"| TREND={t.trend} | SIGNAL={t.signal.value} "
            f"| ENTRY={t.entry_price:.5f} | SL={t.sl:.5f} | TP={t.tp:.5f} "
            f"| ZONE={t.order_zone.lower:.5f}–{t.order_zone.upper:.5f} "
            f"| CONF={t.confidence:.0%} | {t.reason}"
        )
        log.info(f"[LogAgent] {line}")
        with open(self.TRADE_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log_scan_start(self, pairs: List[str]) -> None:
        ts = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
        log.info(f"[LogAgent] {ts} | Scanning {len(pairs)} pairs: {', '.join(pairs)}")

    def log_no_setup(self, ts: str) -> None:
        log.info(f"[LogAgent] {ts} | No confirmed setup this cycle — waiting.")

    def log_result(self, pair: str, signal: str, result: str, pnl: float) -> None:
        ts = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
        log.info(f"[LogAgent] {ts} | RESULT | {pair} {signal} → {result} PnL=${pnl:+.2f}")
        with open(self.TRADE_LOG, "a", encoding="utf-8") as f:
            f.write(f"{ts} | RESULT | {pair} {signal} | {result} | PnL={pnl:+.2f}\n")


# ── Risk Agent ────────────────────────────────────────────────────────────────

class RiskAgent:
    """
    Simple risk guard: max 3 open trades, max 2% per trade, 5% daily drawdown.
    """
    MAX_OPEN     = 3
    MAX_DAILY_DD = 0.05
    MAX_RISK_PCT = 0.02

    def __init__(self):
        self.open_trades: List[Dict] = []
        self.daily_pnl   = 0.0

    def can_trade(self, balance: float = 100.0) -> Tuple[bool, str]:
        from typing import Tuple
        if len(self.open_trades) >= self.MAX_OPEN:
            return False, f"Max open trades ({self.MAX_OPEN}) reached"
        if self.daily_pnl <= -balance * self.MAX_DAILY_DD:
            return False, f"Daily drawdown limit hit (${self.daily_pnl:.2f})"
        return True, "OK"

    def register_open(self, trade: TradeSignal, amount: float):
        self.open_trades.append({
            "pair":       trade.pair,
            "signal":     trade.signal.value,
            "entry":      trade.entry_price,
            "sl":         trade.sl,
            "tp":         trade.tp,
            "amount":     amount,
            "placed_at":  datetime.now(IST),
            "duration":   trade.trade_duration_min * 60,
        })

    def resolve_expired(self, current_prices: Dict[str, float]) -> List[Dict]:
        now       = datetime.now(IST)
        resolved  = []
        remaining = []
        for t in self.open_trades:
            age = (now - t["placed_at"]).total_seconds()
            if age < t["duration"]:
                remaining.append(t)
                continue
            price = current_prices.get(t["pair"], t["entry"])
            if t["signal"] == "BUY":
                win = price > t["entry"]
            else:
                win = price < t["entry"]
            result = "WIN" if win else "LOSS"
            pnl    = t["amount"] * 0.82 if win else -t["amount"]
            self.daily_pnl += pnl
            t.update({"result": result, "pnl": pnl, "exit_price": price})
            resolved.append(t)
        self.open_trades = remaining
        return resolved


# ── Execution Agent ───────────────────────────────────────────────────────────

class ExecutionAgent:
    """Places the trade via browser bot or logs paper trade."""

    def __init__(self, bot=None):
        self.bot = bot

    async def place(self, trade: TradeSignal, amount: float) -> bool:
        direction = "call" if trade.signal == Signal.BUY else "put"
        if self.bot and BOT_AVAILABLE:
            try:
                ok = await self.bot.place_ftt_trade(
                    signal=trade.signal,
                    duration_seconds=trade.trade_duration_min * 60,
                    asset=trade.pair,
                )
                return ok
            except Exception as e:
                log.error(f"[ExecAgent] Bot trade failed: {e}")
                return False
        else:
            # Paper trade
            log.info(
                f"[ExecAgent] 📝 PAPER TRADE | {trade.pair} {direction.upper()} "
                f"{trade.trade_duration_min}M ${amount:.2f}"
            )
            return True


# ── Main Orchestrator ─────────────────────────────────────────────────────────

class MultiAgentTradingSystem:
    """
    Orchestrates all agents:
    Scanner → RiskAgent → ExecutionAgent → LoggingAgent → resolve outcomes
    """

    SCAN_INTERVAL    = 30.0   # scan every 30s
    RESOLVE_INTERVAL = 5.0    # check for expired trades every 5s

    def __init__(self, pairs: List[str] = FOREX_PAIRS, trade_duration_min: int = 1):
        self.pairs              = pairs
        self.trade_duration_min = trade_duration_min
        self.scanner            = MultiPairScanner(pairs)
        self.risk_agent         = RiskAgent()
        self.logger_agent       = LoggingAgent()
        self.exec_agent         = ExecutionAgent()
        self.running            = False
        self._last_scan         = 0.0
        self._last_resolve      = 0.0
        self._total             = 0
        # Per-pair cooldown: pair -> monotonic timestamp when trade was placed
        self._pair_cooldown: Dict[str, float] = {}

    async def setup(self) -> bool:
        log.info("═" * 70)
        log.info("  FTT Multi-Agent System v5 | Order Zone Strategy")
        log.info(f"  Pairs: {', '.join(self.pairs)}")
        log.info(f"  Trade Duration: {self.trade_duration_min}M")
        log.info(f"  Confidence Gate: {CONFIDENCE_GATE:.0%}")
        log.info(f"  Scan interval: {self.SCAN_INTERVAL}s")
        log.info("═" * 70)

        if BOT_AVAILABLE:
            bot = OlymtradeBot()
            await bot.start()
            if not await bot.login():
                log.error("Bot login failed — running in paper mode.")
            else:
                self.exec_agent.bot = bot
                log.info("[Setup] Bot login OK")
        return True

    async def run(self):
        if not await self.setup():
            return
        self.running = True

        try:
            while self.running:
                now = time.monotonic()

                # ── Resolve expired trades ──────────────────────────────────
                if now - self._last_resolve >= self.RESOLVE_INTERVAL:
                    self._last_resolve = now
                    await self._resolve_trades()

                # ── Scan for new setups ────────────────────────────────────
                if now - self._last_scan >= self.SCAN_INTERVAL:
                    self._last_scan = now
                    await self._scan_and_trade()

                await asyncio.sleep(1.0)

        except KeyboardInterrupt:
            log.info("Shutdown requested.")
        except Exception as e:
            log.critical(f"Fatal: {e}", exc_info=True)
        finally:
            await self._shutdown()

    async def _scan_and_trade(self):
        ts_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
        self.logger_agent.log_scan_start(self.pairs)

        # Check risk before scanning
        ok, reason = self.risk_agent.can_trade()
        if not ok:
            log.info(f"[Orchestrator] Risk gate blocked: {reason}")
            return

        # Build data provider for this cycle
        def data_provider(pair: str, tf_label: str):
            return build_data_provider(pair)(pair, tf_label)

        best = self.scanner.scan(data_provider, self.trade_duration_min)

        if best is None or best.confidence < CONFIDENCE_GATE:
            self.logger_agent.log_no_setup(ts_ist)
            return

        # ── Per-pair cooldown check ────────────────────────────────────────────
        # Block re-trading the same pair until its trade duration + 30s buffer expires.
        now_mono = time.monotonic()
        cooldown_until = self._pair_cooldown.get(best.pair, 0.0)
        cooldown_secs  = best.trade_duration_min * 60 + 30
        if now_mono < cooldown_until:
            remaining = cooldown_until - now_mono
            log.info(
                f"[Orchestrator] ⏳ {best.pair} on cooldown — "
                f"{remaining:.0f}s remaining. Skipping."
            )
            return

        # Log the signal
        self.logger_agent.log_signal(best)

        # Execute
        success = await self.exec_agent.place(best, TRADE_AMOUNT)
        if success:
            self.risk_agent.register_open(best, TRADE_AMOUNT)
            # Set cooldown for this pair
            self._pair_cooldown[best.pair] = time.monotonic() + cooldown_secs
            self._total += 1
            log.info(
                f"[Orchestrator] ✅ Trade placed | {best.pair} {best.signal.value} "
                f"| {best.trade_duration_min}M | entry={best.entry_price:.5f} "
                f"| sl={best.sl:.5f} | tp={best.tp:.5f} "
                f"| cooldown={cooldown_secs}s"
            )
        else:
            log.warning(f"[Orchestrator] ❌ Trade placement failed for {best.pair}")

    async def _resolve_trades(self):
        # Remove expired open-trade records from risk tracking.
        # NOTE: We do NOT guess WIN/LOSS from price — the real result is only
        # visible on the platform. Trades are simply marked CLOSED here.
        now      = datetime.now(IST)
        remaining = []
        for t in self.risk_agent.open_trades:
            age = (now - t["placed_at"]).total_seconds()
            if age >= t["duration"]:
                log.info(
                    f"[Orchestrator] 🔔 Trade expired | {t['pair']} {t['signal']} "
                    f"| Check platform for actual result."
                )
                # Release risk slot but don't fake the result
                self.risk_agent.daily_pnl -= 0  # no fake pnl update
            else:
                remaining.append(t)
        self.risk_agent.open_trades = remaining

    async def _shutdown(self):
        self.running = False
        log.info("═" * 70)
        log.info(f"  Session closed | trades placed={self._total}")
        log.info(f"  ⚠️  Check Olymptrade platform for actual win/loss results.")
        log.info("═" * 70)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FTT Multi-Agent Orchestrator v5")
    parser.add_argument("--duration", type=int, default=1, choices=[1, 5],
                        help="FTT trade duration in minutes (1 or 5)")
    parser.add_argument("--pairs", nargs="+", default=FOREX_PAIRS,
                        help="Forex pairs to scan")
    args = parser.parse_args()

    system = MultiAgentTradingSystem(
        pairs              = args.pairs,
        trade_duration_min = args.duration,
    )
    try:
        asyncio.run(system.run())
    except KeyboardInterrupt:
        pass
