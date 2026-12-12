"""Receive-layer request-body bound for the guests' small attested control endpoints.

``chutes-provision`` (``build_app``, in every embedding) and the owner-VM stage 0 apply it: the
whole body is received and counted before the application runs, a body above ``maximum`` bytes
(chunked or not) is answered 413 with no application call, and a client disconnect ends the
request.
"""


class RequestBodyLimit:
    def __init__(self, app, maximum=262144):
        self.app = app
        self.maximum = maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        chunks = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > self.maximum:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 413,
                        "headers": [(b"content-length", b"0")],
                    }
                )
                await send({"type": "http.response.body", "body": b""})
                return
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break

        async def bounded_receive():
            if chunks:
                body = b"".join(chunks)
                chunks.clear()
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)
