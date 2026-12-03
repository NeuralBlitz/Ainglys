import asyncio

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from ai_hub.body_limit import RequestBodyLimit


def exercise(chunks, headers=()):
    sent = []
    delivered = []
    async def app(scope, receive, send):
        delivered.append((await receive())["body"])
        await send({"type":"http.response.start", "status":200, "headers":[]})
        await send({"type":"http.response.body", "body":b""})
    async def run():
        messages = iter(chunks)
        async def receive():
            return next(messages)
        async def send(message):
            sent.append(message)
        await RequestBodyLimit(app, max_bytes=8)(
            {"type":"http", "method":"POST", "headers":list(headers)}, receive, send)
    asyncio.run(run())
    return sent, delivered


def chunk(data, more=False):
    return {"type":"http.request", "body":data, "more_body":more}


def test_chunked_body_at_limit_is_replayed_once():
    sent, delivered = exercise([chunk(b"abcd", True), chunk(b"efgh")])
    assert sent[0]["status"] == 200 and delivered == [b"abcdefgh"]


def test_chunked_overflow_is_rejected_before_dispatch():
    sent, delivered = exercise([chunk(b"abcd", True), chunk(b"efghi")])
    assert sent[0]["status"] == 413 and not delivered


@pytest.mark.parametrize("headers,status", [
    ([(b"content-length", b"9")], 413),
    ([(b"content-length", b"abc")], 400),
    ([(b"content-length", b"3"), (b"content-length", b"3")], 400),
    ([(b"content-length", b"3")], 400),
])
def test_bad_content_length(headers, status):
    sent, delivered = exercise([chunk(b"ab")], headers)
    assert sent[0]["status"] == status and not delivered


def test_disconnected_client_does_not_dispatch():
    assert exercise([{"type":"http.disconnect"}]) == ([], [])


def test_fastapi_receives_valid_json():
    app = FastAPI()
    app.add_middleware(RequestBodyLimit, max_bytes=16)
    @app.post("/")
    async def echo(request: Request):
        return await request.json()
    assert TestClient(app).post("/", json={"x":1}).json() == {"x":1}
    assert TestClient(app).post("/", content=b"x"*17).status_code == 413
