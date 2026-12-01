"""Read-only Hyperliquid public market data.

Hyperliquid's public API is a POST ``/info`` endpoint and a subscription based
websocket.  This adapter deliberately does not contain any trading methods or
credentials.  It maps the public data into the existing :class:`MarketStore`
shape so it can be used by the engine and historical labeler.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp

from .store import MAX_BARS, TIMEFRAMES, Bar, MarketStore, SymbolState

REST_URL = "https://api.hyperliquid.xyz/info"
WS_URL = "wss://api.hyperliquid.xyz/ws"
TIMEFRAME_INTERVALS = {"1": "1m", "5": "5m", "15": "15m", "60": "1h", "240": "4h"}
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
LARGE_TRADE_USD = {"BTCUSDT": 250_000, "ETHUSDT": 150_000}
DEFAULT_LARGE_TRADE_USD = 50_000
MAX_SUBSCRIPTIONS = 100

BarCloseCallback = Callable[[str, str], Awaitable[None]]


def normalize_symbol(symbol: str) -> tuple[str, str]:
    """Return ``(internal_store_symbol, Hyperliquid coin)``."""
    raw = symbol.strip().upper()
    coin = raw[:-4] if raw.endswith("USDT") else raw
    if not coin or not coin.isalnum():
        raise ValueError(f"invalid Hyperliquid symbol: {symbol!r}")
    return (f"{coin}USDT", coin)


def normalize_timeframe(timeframe: str | int) -> tuple[str, str]:
    key = str(timeframe).strip()
    if key in TIMEFRAME_INTERVALS:
        return key, TIMEFRAME_INTERVALS[key]
    aliases = {v: k for k, v in TIMEFRAME_INTERVALS.items()}
    if key.lower() in aliases:
        internal = aliases[key.lower()]
        return internal, TIMEFRAME_INTERVALS[internal]
    raise ValueError(f"unsupported Hyperliquid timeframe: {timeframe!r}")


def _bar(row: dict[str, Any], interval: str, now_ms: int | None = None) -> Bar:
    # candleSnapshot fields are t, T, s, i, o, c, h, l, v, n.
    start = int(row["t"])
    end = start + INTERVAL_MS[interval]
    return Bar(start, float(row["o"]), float(row["h"]), float(row["l"]), float(row["c"]),
               float(row["v"]), 0.0, closed=end <= (now_ms or int(time.time() * 1000)))


async def load_history(session: aiohttp.ClientSession, symbol: str, timeframe: str | int,
                       *, lookback_bars: int = MAX_BARS, end_time_ms: int | None = None,
                       rest_url: str = REST_URL, native_coin: str | None = None) -> list[Bar]:
    """Load completed and current candles using Hyperliquid ``candleSnapshot``."""
    _, coin = normalize_symbol(symbol)
    _, interval = normalize_timeframe(timeframe)
    if lookback_bars < 1:
        return []
    end = end_time_ms or int(time.time() * 1000)
    start = end - INTERVAL_MS[interval] * lookback_bars
    payload = {"type": "candleSnapshot", "req": {"coin": native_coin or coin, "interval": interval,
                                                   "startTime": start, "endTime": end}}
    async with session.post(rest_url, json=payload, timeout=aiohttp.ClientTimeout(total=20)) as response:
        if response.status >= 400:
            raise RuntimeError(f"Hyperliquid candleSnapshot HTTP {response.status}")
        rows = await response.json(content_type=None)
    if not isinstance(rows, list):
        raise RuntimeError("Hyperliquid candleSnapshot returned a non-list response")
    return [_bar(row, interval, end) for row in sorted(rows, key=lambda x: int(x["t"]))]


async def load_universe(session: aiohttp.ClientSession, *, rest_url: str = REST_URL) -> list[dict[str, Any]]:
    """Return the currently listed perpetual universe and public context fields."""
    async with session.post(rest_url, json={"type": "metaAndAssetCtxs"},
                            timeout=aiohttp.ClientTimeout(total=20)) as response:
        if response.status >= 400:
            raise RuntimeError(f"Hyperliquid metaAndAssetCtxs HTTP {response.status}")
        result = await response.json(content_type=None)
    meta, contexts = result[0], result[1]
    rows = [HyperliquidPublicFeed._universe_row(item, contexts[i] if i < len(contexts) else {})
            for i, item in enumerate(meta.get("universe", [])) if not item.get("isDelisted")]
    return sorted(rows, key=lambda row: row.get("turnover24h") or 0, reverse=True)


async def fetch_1m(session: aiohttp.ClientSession, symbol: str, start_ms: int,
                   end_ms: int, *, rest_url: str = REST_URL,
                   native_coin: str | None = None) -> list[tuple[int, float, float, float, float]]:
    """Fetch 1-minute OHLC tuples in the format consumed by ``evaluation.labeler``."""
    if end_ms <= start_ms:
        return []
    rows = await load_history(session, symbol, "1m", lookback_bars=max(1, (end_ms - start_ms) // 60_000 + 1),
                              end_time_ms=end_ms, rest_url=rest_url, native_coin=native_coin)
    return [(bar.t, bar.o, bar.h, bar.l, bar.c) for bar in rows if start_ms <= bar.t < end_ms and bar.closed]


class HyperliquidPublicFeed:
    """Public-only feed with REST warmup/polling and reconnecting websocket."""

    def __init__(self, store: MarketStore, session: aiohttp.ClientSession,
                 rest_url: str = REST_URL, ws_url: str = WS_URL):
        self.store, self.session = store, session
        self.rest_url, self.ws_url = rest_url, ws_url
        self.on_bar_close: list[BarCloseCallback] = []
        self._stop = asyncio.Event()
        self._connected: set[int] = set()
        self._native_coins: dict[str, str] = {}

    def _coin(self, symbol: str) -> str:
        internal, coin = normalize_symbol(symbol)
        return self._native_coins.get(internal, coin)

    async def _info(self, payload: dict[str, Any]) -> Any:
        async with self.session.post(self.rest_url, json=payload,
                                     timeout=aiohttp.ClientTimeout(total=20)) as response:
            if response.status >= 400:
                raise RuntimeError(f"Hyperliquid info HTTP {response.status}")
            return await response.json(content_type=None)

    async def load_history(self, symbol: str, timeframe: str | int, *, lookback_bars: int = MAX_BARS,
                           end_time_ms: int | None = None) -> list[Bar]:
        return await load_history(self.session, symbol, timeframe, lookback_bars=lookback_bars,
                                  end_time_ms=end_time_ms, rest_url=self.rest_url, native_coin=self._coin(symbol))

    async def fetch_1m(self, symbol: str, start_ms: int, end_ms: int) -> list[tuple[int, float, float, float, float]]:
        return await fetch_1m(self.session, symbol, start_ms, end_ms, rest_url=self.rest_url, native_coin=self._coin(symbol))

    async def warmup(self) -> None:
        await self.poll_context()
        sem = asyncio.Semaphore(5)

        async def one(symbol: str) -> None:
            async with sem:
                st = self.store[symbol]
                for tf in TIMEFRAMES:
                    try:
                        st.bars[tf] = await self.load_history(symbol, tf)
                    except Exception as exc:  # noqa: BLE001
                        self.store.record_error(f"hyperliquid:candle:{symbol}:{tf}", str(exc))
                closed = st.closed_bars("1")
                if closed:
                    st.ticker.setdefault("lastPrice", closed[-1].c)
        await asyncio.gather(*(one(s) for s in self.store.symbols))

    async def poll_context(self) -> None:
        """Refresh metadata, asset contexts and the read-only universe."""
        try:
            result = await self._info({"type": "metaAndAssetCtxs"})
            meta, contexts = result[0], result[1]
            universe = meta.get("universe", [])
            self._native_coins = {normalize_symbol(item["name"])[0]: item["name"] for item in universe}
            by_coin = {u.get("name"): (u, contexts[i] if i < len(contexts) else {})
                       for i, u in enumerate(universe)}
            for symbol in self.store.symbols:
                pair = by_coin.get(self._coin(symbol))
                if not pair:
                    continue
                instrument, ctx = pair
                st = self.store[symbol]
                mark = ctx.get("markPx")
                mid = ctx.get("midPx")
                st.instrument = dict(instrument)
                previous = st.ticker.get("lastPrice")
                oi = float(ctx["openInterest"]) if ctx.get("openInterest") is not None else None
                st.ticker.update({k: v for k, v in {"markPrice": mark, "midPrice": mid,
                                                    "indexPrice": ctx.get("oraclePx"),
                                                    "fundingRate": ctx.get("funding"),
                                                    "openInterest": ctx.get("openInterest"),
                                                    "openInterestValue": oi * float(mark) if oi is not None and mark is not None else None,
                                                    "turnover24h": ctx.get("dayNtlVlm"),
                                                    "price24hPcnt": (float(mark) / float(ctx["prevDayPx"]) - 1
                                                                     if mark is not None and ctx.get("prevDayPx") else None)}.items()
                                  if v is not None})
                # Mark/mid are not trades. Keep the last trade, then a completed candle, as lastPrice.
                if previous is None:
                    closed = st.closed_bars("1")
                    if closed:
                        st.ticker["lastPrice"] = closed[-1].c
                if oi is not None:
                    now_ms = int(time.time() * 1000)
                    bucket = now_ms - now_ms % 300_000
                    if st.oi_history and st.oi_history[-1][0] == bucket:
                        st.oi_history[-1] = (bucket, oi)
                    else:
                        st.oi_history.append((bucket, oi))
                        del st.oi_history[:-288]
            rows = [self._universe_row(u, contexts[i] if i < len(contexts) else {})
                    for i, u in enumerate(universe) if not u.get("isDelisted")]
            rows.sort(key=lambda row: row.get("turnover24h") or 0, reverse=True)
            self.store.context["universe"] = rows[:40]
            self.store.context["universe_map"] = rows
            self.store.context["universe_ts"] = time.time()
        except Exception as exc:  # noqa: BLE001
            self.store.record_error("hyperliquid:context", str(exc))

    @staticmethod
    def _universe_row(meta: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mark = float(ctx["markPx"]) if ctx.get("markPx") is not None else None
        oi = float(ctx["openInterest"]) if ctx.get("openInterest") is not None else None
        out: dict[str, Any] = {"symbol": normalize_symbol(meta["name"])[0], "last": mark,
                               "funding": float(ctx["funding"]) if ctx.get("funding") is not None else None,
                               # Hyperliquid reports OI in base-asset contracts; expose USD like Bybit.
                               "oi_value": oi * mark if oi is not None and mark is not None else None,
                               "turnover24h": float(ctx["dayNtlVlm"]) if ctx.get("dayNtlVlm") is not None else None,
                               "pct24h": None}
        if ctx.get("prevDayPx") and ctx.get("markPx"):
            out["pct24h"] = 100 * (float(ctx["markPx"]) / float(ctx["prevDayPx"]) - 1)
        return out

    async def poll_loop(self) -> None:
        while not self._stop.is_set():
            await self.poll_context()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=30)
            except asyncio.TimeoutError:
                pass

    async def ws_loop(self) -> None:
        # 5 candle + l2Book + trades subscriptions per symbol; shard below the
        # documented per-connection subscription ceiling.
        size = max(1, MAX_SUBSCRIPTIONS // (len(TIMEFRAMES) + 2))
        shards = [self.store.symbols[i:i + size] for i in range(0, len(self.store.symbols), size)]
        await asyncio.gather(*(self._ws_shard(index, symbols, len(shards)) for index, symbols in enumerate(shards)))

    async def _ws_shard(self, index: int, symbols: list[str], total: int) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                async with self.session.ws_connect(self.ws_url, heartbeat=None,
                                                   timeout=aiohttp.ClientWSTimeout(ws_receive=65, ws_close=10)) as ws:
                    for symbol in symbols:
                        self.store[symbol].stream_since_ms = int(time.time() * 1000)
                        self.store[symbol].flow.clear()
                    for symbol in symbols:
                        coin = self._coin(symbol)
                        for tf in TIMEFRAMES:
                            await ws.send_json({"method": "subscribe", "subscription":
                                                {"type": "candle", "coin": coin,
                                                 "interval": TIMEFRAME_INTERVALS[tf]}})
                        for typ in ("l2Book", "trades"):
                            await ws.send_json({"method": "subscribe", "subscription": {"type": typ, "coin": coin}})
                    self._connected.add(index)
                    self.store.ws_connected = len(self._connected) == total
                    backoff = 1.0
                    ping = asyncio.create_task(self._ping(ws))
                    try:
                        async for message in ws:
                            if message.type == aiohttp.WSMsgType.TEXT:
                                await self._handle(json.loads(message.data))
                            elif message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
                    finally:
                        ping.cancel()
            except Exception as exc:  # noqa: BLE001
                self.store.record_error("hyperliquid:ws", repr(exc))
            finally:
                self._connected.discard(index)
                self.store.ws_connected = False
            if not self._stop.is_set():
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)
                await self._resync(symbols)

    async def _resync(self, symbols: list[str]) -> None:
        for symbol in symbols:
            for tf in TIMEFRAMES:
                try:
                    self.store[symbol].bars[tf] = await self.load_history(symbol, tf)
                except Exception as exc:  # noqa: BLE001
                    self.store.record_error(f"hyperliquid:resync:{symbol}:{tf}", str(exc))

    async def _ping(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            await asyncio.sleep(30)
            await ws.send_json({"method": "ping"})

    async def _handle(self, msg: dict[str, Any]) -> None:
        channel, data = msg.get("channel"), msg.get("data")
        if not channel:
            return
        self.store.ws_messages += 1
        self.store.ws_last_msg = time.time()
        if channel == "candle" and isinstance(data, dict):
            coin = data.get("s") or data.get("coin")
            st, tf = self._state_for_coin(coin, data.get("i"))
            if st and tf:
                internal, _ = normalize_timeframe(tf)
                interval = TIMEFRAME_INTERVALS[internal]
                incoming = _bar(data, interval)
                # WS candles have no confirmation flag; closure is inferred only
                # when the first update for a newer candle arrives.
                incoming.closed = False
                series = st.bars[internal]
                previous = series[-1] if series else None
                closed = False
                if previous is not None:
                    if incoming.t > previous.t and not previous.closed:
                        previous.closed = True
                        closed = incoming.t == previous.t + INTERVAL_MS[interval]
                    elif incoming.t <= previous.t:
                        incoming.closed = incoming.t < previous.t or previous.closed
                st.upsert_bar(internal, incoming)
                st.last_update = time.time()
                if closed:
                    for cb in self.on_bar_close:
                        asyncio.create_task(cb(st.symbol, internal))
        elif channel == "l2Book" and isinstance(data, dict):
            st, _ = self._state_for_coin(data.get("coin"))
            if st:
                levels = data.get("levels", [[], []])
                st.bids = [(float(x["px"]), float(x["sz"])) for x in levels[0]][:50]
                st.asks = [(float(x["px"]), float(x["sz"])) for x in levels[1]][:50]
                st.book_ts = float(data.get("time", int(time.time() * 1000))) / 1000
                st.last_update = max(st.last_update, st.book_ts)
                if st.bids and st.asks:
                    st.ticker.update({"bid1Price": st.bids[0][0], "bid1Size": st.bids[0][1],
                                      "ask1Price": st.asks[0][0], "ask1Size": st.asks[0][1]})
                    st.queue.update(st.bids[0], st.asks[0], st.book_ts)
        elif channel == "trades" and isinstance(data, list):
            for trade in data:
                st, _ = self._state_for_coin(trade.get("coin"))
                if st:
                    side = "Buy" if str(trade.get("side", "")).upper() == "B" else "Sell"
                    st.add_trade(int(trade["time"]), side, float(trade["sz"]), float(trade["px"]),
                                 LARGE_TRADE_USD.get(st.symbol, DEFAULT_LARGE_TRADE_USD))
                    ts = int(trade["time"])
                    if ts >= st.ticker.get("lastTradeTime", 0):
                        st.ticker.update({"lastPrice": float(trade["px"]), "lastTradeTime": ts})
                    st.last_update = max(st.last_update, ts / 1000)

    def _state_for_coin(self, coin: str | None, interval: str | None = None) -> tuple[SymbolState | None, str | None]:
        if not coin:
            return None, None
        internal, _ = normalize_symbol(str(coin))
        st = self.store.state.get(internal) or self.store.state.get(str(coin).upper())
        if not st:
            return None, None
        if interval is None:
            return st, None
        try:
            return st, normalize_timeframe(interval)[0]
        except ValueError:
            return st, None

    def stop(self) -> None:
        self._stop.set()
