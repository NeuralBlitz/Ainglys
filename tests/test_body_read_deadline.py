import asyncio
from ai_hub.body_limit import RequestBodyLimit

def test_stalled_body_times_out_before_app_dispatch():
    async def scenario():
        sent=[]
        async def app(*args):
            raise AssertionError("must not dispatch")
        async def receive():
            await asyncio.sleep(10)
        async def send(message):
            sent.append(message)
        await RequestBodyLimit(app, timeout_seconds=0.01)({"type":"http","method":"POST","headers":[]},receive,send)
        assert sent[0]["status"]==408
    asyncio.run(scenario())
