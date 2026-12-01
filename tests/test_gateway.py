"""Regression coverage for the Vercel AI Gateway evaluation wire protocol."""

import asyncio


def test_vercel_gateway_evaluation_protocol_and_typed_answers():
    import aiohttp
    from aiohttp import web

    from ctb.kairos.client import SystemOneClient
    from ctb.models import MODELS

    seen = []

    async def handler(request):
        seen.append((dict(request.headers), await request.json()))
        return web.json_response({
            "answers": {
                "bias": {"type": "choice", "choice": "long", "probabilities": {"long": 0.75, "short": 0.25}},
            },
            "usage": {"inputTokens": 21, "outputTokens": 7},
            "providerMetadata": {"gateway": {"generationId": "gen_test1234"}},
        })

    async def run():
        app = web.Application()
        app.router.add_post("/evaluation-model", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                client = SystemOneClient(
                    MODELS["vercel"], session,
                    base_url=f"http://127.0.0.1:{port}",
                    api_key_getter=lambda: "gateway-test-key",
                )
                result = await client.ask(
                    {"symbol": "BTCUSDT"},
                    {"bias": {"type": "choice", "criteria": {"long": "long", "short": "short"}}},
                )
        finally:
            await runner.cleanup()
        return result

    result = asyncio.run(run())
    headers, body = seen[0]
    assert headers["Authorization"] == "Bearer gateway-test-key"
    assert headers["ai-gateway-protocol-version"] == "0.0.1"
    assert headers["ai-gateway-auth-method"] == "api-key"
    assert headers["ai-evaluation-model-specification-version"] == "4"
    assert headers["ai-model-id"] == "typesafe-ai/jev"
    assert body == {
        "state": {"symbol": "BTCUSDT"},
        "questions": {"bias": {"type": "choice", "criteria": {"long": "long", "short": "short"}}},
        "providerOptions": {"gateway": {"user": "calibrain-harness", "tags": ["calibrain-harness", "research", "BTCUSDT"]}},
    }
    assert result.answers["bias"]["probabilities"]["long"] == 0.75
    assert result.usage["input_tokens"] == 21
    assert result.usage["output_tokens"] == 7
    assert result.usage["total_tokens"] == 28
    assert result.metadata["gateway"]["generationId"] == "gen_test1234"
    assert result.attempts == 1


def test_vercel_gateway_retries_rate_limit_without_changing_request():
    import aiohttp
    from aiohttp import web

    from ctb.kairos.client import SystemOneClient
    from ctb.models import MODELS

    bodies = []

    async def handler(request):
        bodies.append(await request.json())
        if len(bodies) == 1:
            return web.json_response({"error": {"message": "slow down"}}, status=429)
        return web.json_response({"answers": {"q": {"type": "choice", "choice": "yes"}}})

    async def run():
        app = web.Application()
        app.router.add_post("/evaluation-model", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                client = SystemOneClient(MODELS["vercel"], session, base_url=f"http://127.0.0.1:{port}",
                                         api_key_getter=lambda: "gateway-test-key")
                return await client.ask({}, {"q": {"type": "choice", "criteria": {"yes": "yes"}}})
        finally:
            await runner.cleanup()

    async def no_wait(_):
        return None

    from unittest.mock import patch
    with patch("ctb.kairos.client.asyncio.sleep", new=no_wait):
        result = asyncio.run(run())
    assert result.attempts == 2
    assert bodies[0] == bodies[1]


def test_vercel_gateway_full_calibrain_question_set_round_trips_through_parser():
    import aiohttp
    from aiohttp import web

    from ctb.kairos.client import SystemOneClient
    from ctb.kairos.parse import validate
    from ctb.kairos.questions import build_questions
    from ctb.models import MODELS

    questions = build_questions(60, 100, 120)
    captured = {}

    async def handler(request):
        captured["body"] = await request.json()
        answers = {}
        for qid, question in captured["body"]["questions"].items():
            if question["type"] == "boolean":
                answers[qid] = {"type": "boolean", "probability": 0.6}
            elif question["type"] == "choice":
                options = list(question["criteria"])
                probabilities = {key: 1 / len(options) for key in options}
                answers[qid] = {"type": "choice", "choice": options[0], "probabilities": probabilities}
            else:
                probabilities = {str(i): 1 / len(question["criteria"]) for i in range(len(question["criteria"]))}
                answers[qid] = {"type": "score", "score": 2, "probabilities": probabilities}
        return web.json_response({"answers": answers, "usage": {"inputTokens": 100, "outputTokens": 30}})

    async def run():
        app = web.Application()
        app.router.add_post("/evaluation-model", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                client = SystemOneClient(MODELS["vercel"], session, base_url=f"http://127.0.0.1:{port}",
                                         api_key_getter=lambda: "gateway-test-key")
                return await client.ask({"symbol": "ETHUSDT"}, questions)
        finally:
            await runner.cleanup()

    result = asyncio.run(run())
    parsed, issues = validate(result.answers, questions)
    assert not issues
    assert set(parsed) == set(questions)
    assert all(q["type"] != "noul" for q in captured["body"]["questions"].values())
    assert captured["body"]["questions"]["direction"]["type"] == "boolean"
    assert result.answers["direction"] == {"type": "noul", "noul": 0.6}
