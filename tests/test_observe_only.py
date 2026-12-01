import asyncio

from aiohttp.test_utils import TestClient, TestServer

from ctb import engine as engine_module
from ctb.config import Settings
from ctb.server import make_app


def test_hyperliquid_uses_public_data_and_never_starts_an_executor(tmp_path, monkeypatch):
    async def idle(*args):
        pass

    async def unexpected(*args):
        raise AssertionError("Observation must not start a private exchange client")

    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setattr(engine_module.HyperliquidPublicFeed, "warmup", idle)
    monkeypatch.setattr(engine_module.HyperliquidPublicFeed, "ws_loop", idle)
    monkeypatch.setattr(engine_module.HyperliquidPublicFeed, "poll_loop", idle)
    monkeypatch.setattr(engine_module.ContextFeed, "loop", idle)
    monkeypatch.setattr(engine_module.Engine, "_start_executor", unexpected)

    def save_key(updates):
        assert updates == {"AI_GATEWAY_API_KEY": "gateway-test-key"}
        monkeypatch.setenv("AI_GATEWAY_API_KEY", updates["AI_GATEWAY_API_KEY"])

    monkeypatch.setattr(engine_module, "save_env", save_key)
    monkeypatch.setattr(engine_module.Engine, "test_model", unexpected)

    async def run():
        settings = Settings(venue="hyperliquid", model_provider="vercel", trading_enabled=True,
                            db_path=tmp_path / "hyperliquid.db")
        engine = engine_module.Engine(settings)
        engine.store.context["universe"] = [{"symbol": "BTCUSDT"}]
        async with TestClient(TestServer(make_app(engine))) as client:
            overview = await (await client.get("/api/overview")).json()
            assert overview["settings"]["observe_only"] is True
            assert overview["settings"]["trading_enabled"] is False
            assert overview["kairos"]["model_id"] == "typesafe-ai/jev"
            assert overview["account"] is None and engine.testnet_stream is None
            assert engine.labeler.history == engine.feed.fetch_1m
            universe = await (await client.get("/api/universe")).json()
            assert universe["candidates"][0]["mainnet"] is True
            assert (await client.post("/api/trading", json={"enabled": True})).status == 409
            assert (await client.post("/api/keys/bybit", json={})).status == 409
            assert (await client.post("/api/keys/vercel", json={"api_key": "a\nb"})).status == 400
            saved = await client.post("/api/keys/vercel", json={"api_key": "gateway-test-key"})
            assert await saved.json() == {"ok": True, "configured": True}
            keys = await (await client.get("/api/keys")).json()
            assert keys["vercel"]["set"] is True
            assert "gateway-test-key" not in str(keys)
            assert engine.budget.used() == 0

    asyncio.run(run())
