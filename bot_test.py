from __future__ import annotations

import csv
import datetime as dt
import logging
import math
import os
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class Config:
    asset: str = os.getenv("ASSET", "EUR/USD")
    api_key: str = "e0f7d371d8de4e38a120dda5e3cc01f2"

    trade_duration_mins: int = int(os.getenv("TRADE_DURATION_MINS", "2"))
    trade_interval_seconds: int = int(os.getenv("TRADE_INTERVAL_SECONDS", "120"))

    open_browser_on_start: bool = env_bool("OPEN_BROWSER_ON_START", True)
    wait_for_login: bool = env_bool("WAIT_FOR_LOGIN", True)

    # Default is paper-safe. At startup type LIVE to enable real clicks.
    live_trading: bool = env_bool("LIVE_TRADING", False)
    ask_live_confirmation: bool = env_bool("ASK_LIVE_CONFIRMATION", True)

    # Stricter scoring to avoid equal win/loss churn.
    min_score: float = float(os.getenv("MIN_SCORE", "82"))
    min_score_gap: float = float(os.getenv("MIN_SCORE_GAP", "22"))
    min_confirmations: int = int(os.getenv("MIN_CONFIRMATIONS", "5"))

    data_ready_delay_seconds: float = float(os.getenv("DATA_READY_DELAY_SECONDS", "0.50"))
    max_fresh_candle_wait_seconds: float = float(os.getenv("MAX_FRESH_CANDLE_WAIT_SECONDS", "6.0"))
    outcome_settle_seconds: float = float(os.getenv("OUTCOME_SETTLE_SECONDS", "2.0"))

    outputsize: int = int(os.getenv("OUTPUTSIZE", "250"))
    request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "6"))
    max_request_attempts: int = int(os.getenv("MAX_REQUEST_ATTEMPTS", "3"))

    max_consecutive_losses: int = int(os.getenv("MAX_CONSECUTIVE_LOSSES", "2"))
    rolling_window: int = int(os.getenv("ROLLING_WINDOW", "5"))
    min_wins_in_window: int = int(os.getenv("MIN_WINS_IN_WINDOW", "3"))
    stop_if_last_window_fails: bool = env_bool("STOP_IF_LAST_WINDOW_FAILS", True)

    journal_path: Path = Path(os.getenv("JOURNAL_PATH", "trade_journal.csv"))


@dataclass
class Signal:
    direction: Optional[str]
    score: float
    buy_score: float
    sell_score: float
    candle_time: Optional[pd.Timestamp]
    reason: str


@dataclass
class Trade:
    trade_id: str
    direction: str
    score: float
    buy_score: float
    sell_score: float
    entry_price: float
    entry_time: dt.datetime
    expiry_time: dt.datetime
    reason: str


class TwelveDataClient:
    def __init__(self, config: Config):
        self.config = config
        self.session = requests.Session()

    def _get_json(self, endpoint: str, params: dict) -> dict:
        url = f"https://api.twelvedata.com/{endpoint}"
        last_error = None

        for attempt in range(1, self.config.max_request_attempts + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.config.request_timeout)
                response.raise_for_status()
                data = response.json()

                if data.get("status") == "error":
                    raise RuntimeError(data.get("message", "Twelve Data error"))

                return data
            except Exception as exc:
                last_error = exc
                logging.warning("Data request failed attempt %s: %s", attempt, exc)
                time.sleep(0.7 * attempt)

        raise RuntimeError(f"Data request failed: {last_error}")

    def fetch_closed_1m_candles(self) -> pd.DataFrame:
        data = self._get_json(
            "time_series",
            {
                "symbol": self.config.asset,
                "interval": "1min",
                "outputsize": self.config.outputsize,
                "timezone": "UTC",
                "apikey": self.config.api_key,
            },
        )

        values = data.get("values")
        if not values:
            raise RuntimeError("No candle values returned by Twelve Data")

        df = pd.DataFrame(values)
        df = df.rename(
            columns={
                "datetime": "Datetime",
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
            }
        )

        df = df[["Datetime", "Open", "High", "Low", "Close"]].copy()
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
        df = df.set_index("Datetime").sort_index()
        df = df.astype(float)
        df = df[~df.index.duplicated(keep="last")]

        current_minute = pd.Timestamp.now(tz="UTC").floor("min")
        df = df[df.index < current_minute]

        return df.dropna()

    def fetch_price(self) -> float:
        data = self._get_json(
            "price",
            {"symbol": self.config.asset, "apikey": self.config.api_key},
        )

        if "price" not in data:
            raise RuntimeError(f"Price missing from response: {data}")

        return float(data["price"])


class IndicatorEngine:
    @staticmethod
    def wma(series: pd.Series, length: int) -> pd.Series:
        weights = np.arange(1, length + 1, dtype=float)
        return series.rolling(length).apply(
            lambda values: float(np.dot(values, weights) / weights.sum()),
            raw=True,
        )

    @staticmethod
    def rsi(close: pd.Series, length: int = 7) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
        prev_close = df["Close"].shift(1)
        tr = pd.concat(
            [
                df["High"] - df["Low"],
                (df["High"] - prev_close).abs(),
                (df["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        return tr.rolling(length).mean()

    @staticmethod
    def stoch(df: pd.DataFrame, length: int = 14, smooth_k: int = 3, d: int = 3):
        lowest = df["Low"].rolling(length).min()
        highest = df["High"].rolling(length).max()
        raw_k = 100 * (df["Close"] - lowest) / (highest - lowest)
        k = raw_k.rolling(smooth_k).mean()
        d_line = k.rolling(d).mean()
        return k, d_line

    @staticmethod
    def macd(close: pd.Series, fast: int = 8, slow: int = 17, signal: int = 9):
        fast_ema = close.ewm(span=fast, adjust=False).mean()
        slow_ema = close.ewm(span=slow, adjust=False).mean()
        macd_line = fast_ema - slow_ema
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        hist = macd_line - signal_line
        return macd_line, signal_line, hist

    @staticmethod
    def donchian(df: pd.DataFrame, length: int):
        upper = df["High"].rolling(length).max()
        lower = df["Low"].rolling(length).min()
        mid = (upper + lower) / 2
        return upper, lower, mid

    def add(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out["SMA_10"] = out["Close"].rolling(10).mean()
        out["SMA_30"] = out["Close"].rolling(30).mean()
        out["EMA_14"] = out["Close"].ewm(span=14, adjust=False).mean()
        out["WMA_30"] = self.wma(out["Close"], 30)

        out["RSI_7"] = self.rsi(out["Close"], 7)
        out["ATR_14"] = self.atr(out, 14)
        out["STOCH_K"], out["STOCH_D"] = self.stoch(out, 14, 3, 3)
        out["MACD_8_17"], out["MACD_SIGNAL"], out["MACD_HIST"] = self.macd(out["Close"], 8, 17, 9)

        out["DC20_U"], out["DC20_L"], out["DC20_M"] = self.donchian(out, 20)
        out["DC30_U"], out["DC30_L"], out["DC30_M"] = self.donchian(out, 30)

        return out


class Strategy:
    def __init__(self, config: Config):
        self.config = config
        self.indicators = IndicatorEngine()

    @staticmethod
    def _finite(*values: float) -> bool:
        return all(pd.notna(value) and math.isfinite(float(value)) for value in values)

    def decide(self, candles: pd.DataFrame) -> Signal:
        if len(candles) < 100:
            return Signal(None, 0, 0, 0, None, "Need at least 100 closed candles")

        df = self.indicators.add(candles)
        curr = df.iloc[-1]
        prev = df.iloc[-2]

        needed = [
            curr["Close"], curr["SMA_10"], curr["SMA_30"], curr["RSI_7"],
            curr["STOCH_K"], curr["STOCH_D"], curr["MACD_8_17"],
            curr["MACD_SIGNAL"], curr["MACD_HIST"], curr["DC20_M"],
            curr["DC30_M"], curr["ATR_14"], prev["Close"], prev["SMA_10"],
            prev["SMA_30"], prev["RSI_7"], prev["STOCH_K"],
            prev["MACD_HIST"], prev["DC20_M"], prev["DC30_M"],
        ]

        if not self._finite(*needed):
            return Signal(None, 0, 0, 0, df.index[-1], "Indicators initializing")

        close = float(curr["Close"])
        prev_close = float(prev["Close"])

        sma10 = float(curr["SMA_10"])
        sma30 = float(curr["SMA_30"])
        prev_sma10 = float(prev["SMA_10"])
        prev_sma30 = float(prev["SMA_30"])

        rsi7 = float(curr["RSI_7"])
        prev_rsi7 = float(prev["RSI_7"])

        k = float(curr["STOCH_K"])
        d = float(curr["STOCH_D"])
        prev_k = float(prev["STOCH_K"])

        macd = float(curr["MACD_8_17"])
        macd_signal = float(curr["MACD_SIGNAL"])
        macd_hist = float(curr["MACD_HIST"])
        prev_macd_hist = float(prev["MACD_HIST"])

        dc20_mid = float(curr["DC20_M"])
        dc30_mid = float(curr["DC30_M"])
        prev_dc20_mid = float(prev["DC20_M"])
        prev_dc30_mid = float(prev["DC30_M"])

        atr = float(curr["ATR_14"])
        atr_pct = atr / close if close else 0

        buy_score = 0
        sell_score = 0
        buy_reasons = []
        sell_reasons = []
        buy_families = set()
        sell_families = set()

        def buy(points: int, family: str, reason: str):
            nonlocal buy_score
            buy_score += points
            buy_families.add(family)
            buy_reasons.append(reason)

        def sell(points: int, family: str, reason: str):
            nonlocal sell_score
            sell_score += points
            sell_families.add(family)
            sell_reasons.append(reason)

        if sma10 > sma30 and prev_sma10 >= prev_sma30 and close > sma10:
            buy(20, "sma", "SMA10 above SMA30")
        elif sma10 < sma30 and prev_sma10 <= prev_sma30 and close < sma10:
            sell(20, "sma", "SMA10 below SMA30")

        if close > dc20_mid and close > dc30_mid and dc20_mid >= prev_dc20_mid and dc30_mid >= prev_dc30_mid:
            buy(24, "donchian", "Donchian 20/30 UP")
        elif close < dc20_mid and close < dc30_mid and dc20_mid <= prev_dc20_mid and dc30_mid <= prev_dc30_mid:
            sell(24, "donchian", "Donchian 20/30 DOWN")

        if 52 <= rsi7 <= 72 and rsi7 >= prev_rsi7:
            buy(14, "rsi", f"RSI7 UP {rsi7:.1f}")
        elif 28 <= rsi7 <= 48 and rsi7 <= prev_rsi7:
            sell(14, "rsi", f"RSI7 DOWN {rsi7:.1f}")

        if k > d and k > prev_k and 25 < k < 82:
            buy(14, "stoch", f"Stoch UP {k:.1f}")
        elif k < d and k < prev_k and 18 < k < 75:
            sell(14, "stoch", f"Stoch DOWN {k:.1f}")

        if macd > macd_signal and macd_hist > prev_macd_hist:
            buy(16, "macd", "MACD 8/17 UP")
        elif macd < macd_signal and macd_hist < prev_macd_hist:
            sell(16, "macd", "MACD 8/17 DOWN")

        if close > prev_close:
            buy(4, "candle", "last candle UP")
        elif close < prev_close:
            sell(4, "candle", "last candle DOWN")

        if 0.000025 <= atr_pct <= 0.0018:
            buy(8, "volatility", "volatility OK")
            sell(8, "volatility", "volatility OK")
        else:
            return Signal(None, 0, buy_score, sell_score, df.index[-1], "Volatility not good")

        buy_score = min(buy_score, 100)
        sell_score = min(sell_score, 100)

        if abs(buy_score - sell_score) < self.config.min_score_gap:
            return Signal(
                None,
                max(buy_score, sell_score),
                buy_score,
                sell_score,
                df.index[-1],
                f"Market mixed: BUY {buy_score}, SELL {sell_score}",
            )

        direction = "BUY" if buy_score > sell_score else "SELL"
        score = buy_score if direction == "BUY" else sell_score
        families = buy_families if direction == "BUY" else sell_families
        reasons = buy_reasons if direction == "BUY" else sell_reasons

        if score < self.config.min_score:
            return Signal(
                None,
                score,
                buy_score,
                sell_score,
                df.index[-1],
                f"Setup weak: {direction} score {score}, need {self.config.min_score}",
            )

        if not {"sma", "donchian"}.issubset(families):
            return Signal(
                None,
                score,
                buy_score,
                sell_score,
                df.index[-1],
                "Trend confirmation missing",
            )

        if not ({"macd", "stoch"} & families):
            return Signal(
                None,
                score,
                buy_score,
                sell_score,
                df.index[-1],
                "Momentum confirmation missing",
            )

        if len(families) < self.config.min_confirmations:
            return Signal(
                None,
                score,
                buy_score,
                sell_score,
                df.index[-1],
                f"Not enough confirmations: {', '.join(reasons)}",
            )

        return Signal(
            direction,
            score,
            buy_score,
            sell_score,
            df.index[-1],
            "STRICT: " + ", ".join(reasons),
        )


class OlympTradeExecutor:
    BUY_SELECTORS = [
        "[data-test='deal-button-up']",
        "button[class*='up']",
        "button[class*='buy']",
        "button.up",
        ".btn-up",
        ".deal-button-up",
        "[class*='button'][class*='up']",
    ]

    SELL_SELECTORS = [
        "[data-test='deal-button-down']",
        "button[class*='down']",
        "button[class*='sell']",
        "button.down",
        ".btn-down",
        ".deal-button-down",
        "[class*='button'][class*='down']",
    ]

    def __init__(self, config: Config):
        self.config = config
        self.driver: Optional[webdriver.Chrome] = None

        if self.config.open_browser_on_start:
            self._init_browser()

    def _init_browser(self) -> None:
        opts = Options()
        opts.add_experimental_option("detach", True)
        opts.add_argument("--log-level=3")
        opts.add_argument("--disable-infobars")
        opts.add_argument("--disable-notifications")

        self.driver = webdriver.Chrome(options=opts)
        self.driver.set_window_size(1280, 800)
        self.driver.get("https://olymptrade.com")

        print("=" * 72)
        print("OLYMP STRICT TREND BOT")
        print("=" * 72)
        print(f"Asset    : {self.config.asset}")
        print(f"Duration : {self.config.trade_duration_mins} minutes")
        print("Chrome opened. Log in and set asset/duration manually.")

        if self.config.wait_for_login:
            if self.config.live_trading:
                input("After setup, press ENTER to start LIVE trading...")
            elif self.config.ask_live_confirmation:
                answer = input("Type LIVE for real clicks, or just ENTER for paper mode...")
                if answer.strip().upper() == "LIVE":
                    self.config.live_trading = True
                    print("LIVE clicking enabled.")
                else:
                    print("PAPER mode enabled. No real clicks.")
            else:
                input("After setup, press ENTER to start...")

    def execute(self, direction: str) -> bool:
        if not self.config.live_trading:
            logging.info("PAPER ORDER: %s", direction)
            return True

        if self.driver is None:
            raise RuntimeError("Browser is not initialized")

        selectors = self.BUY_SELECTORS if direction == "BUY" else self.SELL_SELECTORS

        for selector in selectors:
            try:
                element = WebDriverWait(self.driver, 0.8).until(
                    EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                )
                self.driver.execute_script("arguments[0].click();", element)
                logging.info("LIVE ORDER CLICKED: %s via %s", direction, selector)
                return True
            except Exception:
                continue

        logging.error("Could not find clickable %s button", direction)
        return False


class Journal:
    FIELDS = [
        "event_time", "event", "trade_id", "asset", "direction",
        "score", "buy_score", "sell_score", "entry_time", "expiry_time",
        "entry_price", "exit_price", "result", "pips", "reason",
    ]

    def __init__(self, config: Config):
        self.config = config
        self.path = config.journal_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.FIELDS).writeheader()

    def append(self, row: dict) -> None:
        normalized = {field: row.get(field, "") for field in self.FIELDS}
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.FIELDS).writerow(normalized)


class PerformanceGuard:
    def __init__(self, config: Config):
        self.config = config
        self.results: deque[str] = deque(maxlen=config.rolling_window)
        self.consecutive_losses = 0
        self.stopped_reason: Optional[str] = None

    def can_trade(self) -> bool:
        return self.stopped_reason is None

    def record(self, result: str) -> None:
        if result == "LOSS":
            self.consecutive_losses += 1
        elif result == "WIN":
            self.consecutive_losses = 0

        if result in {"WIN", "LOSS"}:
            self.results.append(result)

        if self.consecutive_losses >= self.config.max_consecutive_losses:
            self.stopped_reason = f"Stopped after {self.consecutive_losses} consecutive losses"
            return

        if (
            self.config.stop_if_last_window_fails
            and len(self.results) == self.config.rolling_window
            and sum(1 for item in self.results if item == "WIN") < self.config.min_wins_in_window
        ):
            wins = sum(1 for item in self.results if item == "WIN")
            self.stopped_reason = (
                f"Stopped because last {self.config.rolling_window} trades had "
                f"{wins} wins, below required {self.config.min_wins_in_window}"
            )


class BlueprintBot:
    def __init__(self, config: Config):
        self.config = config
        self.data = TwelveDataClient(config)
        self.strategy = Strategy(config)
        self.executor = OlympTradeExecutor(config)
        self.journal = Journal(config)
        self.guard = PerformanceGuard(config)
        self.pending: list[Trade] = []
        self.last_slot: Optional[int] = None

    @staticmethod
    def _wait_until(epoch_seconds: float) -> None:
        while True:
            remaining = epoch_seconds - time.time()
            if remaining <= 0:
                return
            time.sleep(min(max(remaining / 2, 0.005), 0.5))

    def _next_slot_start(self) -> float:
        now = time.time()
        interval = self.config.trade_interval_seconds
        return (math.floor(now / interval) + 1) * interval

    def _fetch_fresh_candles(self, slot_start: float) -> pd.DataFrame:
        target = pd.Timestamp.fromtimestamp(slot_start, tz="UTC").floor("min") - pd.Timedelta(minutes=1)
        deadline = time.time() + self.config.max_fresh_candle_wait_seconds
        last_df = pd.DataFrame()

        while True:
            df = self.data.fetch_closed_1m_candles()
            last_df = df

            if len(df) and df.index[-1] >= target:
                return df

            if time.time() >= deadline:
                if len(last_df):
                    logging.warning(
                        "Fresh candle not available. Latest: %s, wanted: %s",
                        last_df.index[-1],
                        target,
                    )
                return last_df

            time.sleep(0.5)

    def _log_open(self, trade: Trade) -> None:
        self.journal.append(
            {
                "event_time": dt.datetime.now().isoformat(timespec="seconds"),
                "event": "OPEN",
                "trade_id": trade.trade_id,
                "asset": self.config.asset,
                "direction": trade.direction,
                "score": f"{trade.score:.1f}",
                "buy_score": f"{trade.buy_score:.1f}",
                "sell_score": f"{trade.sell_score:.1f}",
                "entry_time": trade.entry_time.isoformat(timespec="seconds"),
                "expiry_time": trade.expiry_time.isoformat(timespec="seconds"),
                "entry_price": f"{trade.entry_price:.6f}",
                "reason": trade.reason,
            }
        )

    def _log_close(self, trade: Trade, exit_price: float, result: str, pips: float) -> None:
        self.journal.append(
            {
                "event_time": dt.datetime.now().isoformat(timespec="seconds"),
                "event": "CLOSE",
                "trade_id": trade.trade_id,
                "asset": self.config.asset,
                "direction": trade.direction,
                "score": f"{trade.score:.1f}",
                "buy_score": f"{trade.buy_score:.1f}",
                "sell_score": f"{trade.sell_score:.1f}",
                "entry_time": trade.entry_time.isoformat(timespec="seconds"),
                "expiry_time": trade.expiry_time.isoformat(timespec="seconds"),
                "entry_price": f"{trade.entry_price:.6f}",
                "exit_price": f"{exit_price:.6f}",
                "result": result,
                "pips": f"{pips:.2f}",
                "reason": trade.reason,
            }
        )

    def _check_pending_trades(self) -> None:
        if not self.pending:
            return

        now = dt.datetime.now()
        still_pending = []

        for trade in self.pending:
            if now < trade.expiry_time + dt.timedelta(seconds=self.config.outcome_settle_seconds):
                still_pending.append(trade)
                continue

            try:
                exit_price = self.data.fetch_price()
            except Exception as exc:
                logging.warning("Could not settle %s yet: %s", trade.trade_id, exc)
                still_pending.append(trade)
                continue

            raw_move = exit_price - trade.entry_price
            signed_move = raw_move if trade.direction == "BUY" else -raw_move
            pips = signed_move * 10000

            if abs(pips) < 0.05:
                result = "TIE"
            else:
                result = "WIN" if signed_move > 0 else "LOSS"

            self.guard.record(result)
            self._log_close(trade, exit_price, result, pips)

            logging.info(
                "SETTLED %s | %s | entry %.6f exit %.6f | %s %.2f pips",
                trade.trade_id,
                trade.direction,
                trade.entry_price,
                exit_price,
                result,
                pips,
            )

        self.pending = still_pending

    def _place_trade(self, signal: Signal) -> None:
        if signal.direction is None:
            logging.info("NO TRADE | %s", signal.reason)
            return

        if not self.guard.can_trade():
            logging.error("TRADING HALTED | %s", self.guard.stopped_reason)
            return

        entry_price = self.data.fetch_price()
        entry_time = dt.datetime.now()
        expiry_time = entry_time + dt.timedelta(minutes=self.config.trade_duration_mins)
        trade_id = entry_time.strftime("%Y%m%d-%H%M%S")

        if not self.executor.execute(signal.direction):
            logging.error("Order execution failed for %s", signal.direction)
            return

        trade = Trade(
            trade_id=trade_id,
            direction=signal.direction,
            score=signal.score,
            buy_score=signal.buy_score,
            sell_score=signal.sell_score,
            entry_price=entry_price,
            entry_time=entry_time,
            expiry_time=expiry_time,
            reason=signal.reason,
        )

        self.pending.append(trade)
        self._log_open(trade)

        logging.info(
            "OPENED %s | %s | score %.0f | price %.6f | %s",
            trade.trade_id,
            trade.direction,
            trade.score,
            trade.entry_price,
            trade.reason,
        )

    def run(self) -> None:
        mode = "LIVE" if self.config.live_trading else "PAPER"

        print("=" * 72)
        print("OLYMP STRICT TREND BOT - 2 MIN")
        print("=" * 72)
        print(f"Asset      : {self.config.asset}")
        print(f"Mode       : {mode}")
        print(f"Interval   : {self.config.trade_interval_seconds}s")
        print(f"Duration   : {self.config.trade_duration_mins} min")
        print(f"Min score  : {self.config.min_score}")
        print(f"Journal    : {self.config.journal_path.resolve()}")
        print("=" * 72)

        while True:
            try:
                self._check_pending_trades()

                slot_start = self._next_slot_start()
                slot_id = int(slot_start // self.config.trade_interval_seconds)

                if self.last_slot == slot_id:
                    time.sleep(0.25)
                    continue

                self._wait_until(slot_start + self.config.data_ready_delay_seconds)
                self._check_pending_trades()

                candles = self._fetch_fresh_candles(slot_start)
                signal = self.strategy.decide(candles)

                candle_label = signal.candle_time.isoformat() if signal.candle_time is not None else "n/a"
                logging.info(
                    "SIGNAL | candle %s | BUY %.0f SELL %.0f | %s | %s",
                    candle_label,
                    signal.buy_score,
                    signal.sell_score,
                    signal.direction or "WAIT",
                    signal.reason,
                )

                self._place_trade(signal)
                self.last_slot = slot_id

            except KeyboardInterrupt:
                print("\nStopped by user.")
                return
            except Exception as exc:
                logging.exception("Loop error: %s", exc)
                time.sleep(2)


if __name__ == "__main__":
    try:
        BlueprintBot(Config()).run()
    except Exception as exc:
        logging.error("Fatal startup error: %s", exc)
        sys.exit(1)
