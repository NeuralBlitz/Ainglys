"""Bound buffered HTTP request bodies before JSON parsing by the application."""
import asyncio
import math
from starlette.responses import JSONResponse

MAX_BODY_BYTES = 4 * 1024 * 1024


class RequestBodyLimit:
    def __init__(self, app, max_bytes=MAX_BODY_BYTES, timeout_seconds=15):
        if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 120:
            raise ValueError("Invalid request body deadline")
        self.timeout_seconds = timeout_seconds
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Invalid request body limit")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        lengths = [value for name, value in scope.get("headers", [])
                   if name.lower() == b"content-length"]
        declared = None
        if lengths:
            if len(lengths) != 1 or not lengths[0].isdigit():
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
                return
            if len(lengths[0]) > 20:
                await JSONResponse({"detail": "Request body too large"}, status_code=413)(scope, receive, send)
                return
            declared = int(lengths[0])
            if declared > self.max_bytes:
                await JSONResponse({"detail": "Request body too large"}, status_code=413)(scope, receive, send)
                return
        body = bytearray()
        deadline = asyncio.get_running_loop().time() + self.timeout_seconds
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                await JSONResponse({"detail": "Request body deadline exceeded"}, status_code=408)(scope, receive, send)
                return
            try:
                message = await asyncio.wait_for(receive(), timeout=remaining)
            except TimeoutError:
                await JSONResponse({"detail": "Request body deadline exceeded"}, status_code=408)(scope, receive, send)
                return
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                await JSONResponse({"detail": "Invalid request body"}, status_code=400)(scope, receive, send)
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await JSONResponse({"detail": "Request body too large"}, status_code=413)(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        if declared is not None and declared != len(body):
            await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
            return
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
