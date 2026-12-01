import asyncio

from ctb.market.hyperliquid import (
    HyperliquidPublicFeed,
    load_history,
    load_universe,
    normalize_symbol,
    normalize_timeframe,
)
from ctb.market.store import MarketStore


class Response:
    def __init__(self, value, status=200):
        self.value, self.status = value, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def json(self, **_):
        return self.value


class Session:
    def __init__(self, values):
        self.values = list(values)
        self.payloads = []

    def post(self, url, *, json, timeout):
        self.payloads.append(json)
        return Response(self.values.pop(0))


def test_normalization_accepts_internal_aliases_and_supported_intervals():
    assert normalize_symbol("btcusdt") == ("BTCUSDT", "BTC")
    assert normalize_symbol("ETH") == ("ETHUSDT", "ETH")
    assert normalize_timeframe("1h") == ("60", "1h")
    assert normalize_timeframe(240) == ("240", "4h")


def test_history_loader_maps_snapshot_to_store_bars():
    session = Session([[{"t": 0, "T": 60_000, "o": "1", "h": "2", "l": "0.5", "c": "1.5", "v": "3"}]])
    bars = asyncio.run(load_history(session, "BTCUSDT", "1m", lookback_bars=1, end_time_ms=60_000))
    assert bars[0].t == 0
    assert bars[0].h == 2
    assert bars[0].turnover == 0
    assert bars[0].closed is True
    assert session.payloads[0]["req"]["coin"] == "BTC"
    assert session.payloads[0]["req"]["interval"] == "1m"


def test_feed_handles_candle_book_and_trade_messages():
    feed = HyperliquidPublicFeed(MarketStore(["BTCUSDT"]), Session([]))
    asyncio.run(feed._handle({"channel": "candle", "data": {"s": "BTC", "i": "1m", "t": 0,
        "T": 60_000, "o": "1", "h": "2", "l": "1", "c": "2", "v": "3"}}))
    asyncio.run(feed._handle({"channel": "l2Book", "data": {"coin": "BTC", "time": 1000,
        "levels": [[{"px": "1", "sz": "4"}], [{"px": "2", "sz": "5"}]]}}))
    asyncio.run(feed._handle({"channel": "trades", "data": [{"coin": "BTC", "side": "B",
        "px": "2", "sz": "3", "time": 60_001}]}))
    state = feed.store["BTCUSDT"]
    assert state.bars["1"][0].c == 2
    assert state.bids == [(1.0, 4.0)]
    assert state.asks == [(2.0, 5.0)]
    assert state.flow[60_000][2] == 6
    assert state.ticker["lastPrice"] == 2.0
    assert state.ticker["bid1Price"] == 1.0
    assert state.ticker["ask1Price"] == 2.0


def test_ws_candle_rollover_closes_previous_once_and_preserves_closed_state():
    feed = HyperliquidPublicFeed(MarketStore(["BTCUSDT"]), Session([]))
    calls = []
    async def callback(symbol, tf):
        calls.append((symbol, tf))
    feed.on_bar_close.append(callback)
    first = {"s": "BTC", "i": "1m", "t": 60_000, "T": 119_999, "o": "1", "h": "2", "l": "1", "c": "1.5", "v": "1"}
    newer = {**first, "t": 120_000, "T": 179_999, "c": "1.7"}
    late = {**first, "c": "1.6"}
    async def scenario():
        await feed._handle({"channel": "candle", "data": first})
        await feed._handle({"channel": "candle", "data": newer})
        await asyncio.sleep(0)
        await feed._handle({"channel": "candle", "data": late})
        await asyncio.sleep(0)
    asyncio.run(scenario())
    assert feed.store["BTCUSDT"].bars["1"][0].closed is True
    assert len(calls) == 1


def test_universe_loader_maps_public_context_without_fabrication():
    session = Session([[{"universe": [{"name": "BTC", "szDecimals": 5}]},
                        [{"markPx": "100", "prevDayPx": "90", "funding": "0.001",
                          "openInterest": "12", "dayNtlVlm": "1000"}]]])
    rows = asyncio.run(load_universe(session))
    assert rows == [{"symbol": "BTCUSDT", "last": 100.0, "funding": 0.001, "oi_value": 1200.0,
                     "turnover24h": 1000.0, "pct24h": 11.111111111111116}]


def test_native_case_is_used_for_market_history_and_labeling():
    candle = {"t": 60_000, "T": 119_999, "o": "1", "h": "2", "l": "1", "c": "1.5", "v": "1"}
    session = Session([[{"universe": [{"name": "kPEPE"}]}, [{"markPx": "1.5", "prevDayPx": "1.2"}]],
                       [candle], [candle]])
    feed = HyperliquidPublicFeed(MarketStore(["KPEPEUSDT"]), session)

    async def run():
        await feed.poll_context()
        await feed.load_history("KPEPEUSDT", "1m", end_time_ms=120_000)
        return await feed.fetch_1m("KPEPEUSDT", 60_000, 120_000)

    assert asyncio.run(run()) == [(60_000, 1, 2, 1, 1.5)]
    assert feed.store.context["universe"][0]["symbol"] == "KPEPEUSDT"
    assert feed.store["KPEPEUSDT"].ticker["price24hPcnt"] == 0.25
    assert [payload["req"]["coin"] for payload in session.payloads[1:]] == ["kPEPE", "kPEPE"]
