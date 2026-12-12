"""The owner image's public listeners (8443 attestation, 8444 provisioning): a deadline on every
wait on a peer and a bound on the memory each connection holds.

Without them a client could hold a TLS connection open indefinitely (uvicorn arms its keep-alive
only after a response; asyncio allows 60 s for a handshake); about 1020 such connections exhaust the
service's descriptors and the next heartbeat's EMFILE powers the VM off. Expiry aborts the
connection without waiting for close_notify:

- handshake and request head: within ``HEAD_DEADLINE_SECONDS`` of the accept (or of the previous
  response on a kept-alive connection), as a total;
- request body: within ``RECEIVE_DEADLINE_SECONDS`` of its head, as a total (a per-read bound such
  as nginx's would let a peer trickle a 256 KiB body for days);
- a response the peer does not read: ``SEND_DEADLINE_SECONDS`` until the write buffer drains;
- TLS shutdown: ``TLS_SHUTDOWN_SECONDS``.

The 5 s values match the guest's nginx attestation fronts on 8443. Each connection reads through an
``SSL_READ_BUFFER_BYTES`` buffer and buffers at most ``SSL_FLOW_CONTROL_BYTES`` per direction (about
40-70 KiB per idle connection instead of asyncio's ~305 KiB), so the memory-sized descriptor limit
(``chutes_vm_guest.service.limit_descriptors``) is reached before the OOM killer. uvicorn does not
pass these bounds to ``loop.create_server``; ``ListenerEventLoop`` supplies them to both listeners.
"""

import asyncio
from asyncio import selector_events, sslproto

import h11
from uvicorn.protocols.http.h11_impl import H11Protocol

HEAD_DEADLINE_SECONDS = 5.0
RECEIVE_DEADLINE_SECONDS = 5.0
SEND_DEADLINE_SECONDS = 5.0
TLS_SHUTDOWN_SECONDS = 5.0
KEEPALIVE_SECONDS = 5
# One TLS record's plaintext (16 KiB); asyncio's SSLProtocol.max_size is 256 KiB.
SSL_READ_BUFFER_BYTES = 16 * 1024
# asyncio's plain-socket high-water mark; its TLS defaults are 256 KiB received and 512 KiB to send.
SSL_FLOW_CONTROL_BYTES = 64 * 1024


class DeadlineH11Protocol(H11Protocol):
    """uvicorn's h11 protocol with the head, receive and send deadlines.

    asyncio builds the protocol at the accept, before the TLS handshake, so the first head's deadline
    counts from the accept. After every event one timer is re-armed: the head while the peer is
    ``IDLE``, the body while it is ``SEND_BODY``, none otherwise. A write pause (the peer is not
    reading) arms the send deadline until writing resumes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._waiting_since = self.loop.time()
        self._body_since = None
        self._deadline = None
        self._send_deadline = None

    def connection_made(self, transport):
        super().connection_made(transport)
        self._rearm()

    def data_received(self, data):
        super().data_received(data)
        self._rearm()

    def on_response_complete(self):
        # The next head on this connection is due within the head deadline of this response.
        self._waiting_since = self.loop.time()
        super().on_response_complete()
        self._rearm()

    def pause_writing(self):
        super().pause_writing()
        if self._send_deadline is None:
            self._send_deadline = self.loop.call_later(
                SEND_DEADLINE_SECONDS, self._expire
            )

    def resume_writing(self):
        self._disarm_send()
        super().resume_writing()

    def connection_lost(self, exc):
        self._disarm()
        self._disarm_send()
        super().connection_lost(exc)

    def _disarm(self):
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None

    def _disarm_send(self):
        if self._send_deadline is not None:
            self._send_deadline.cancel()
            self._send_deadline = None

    def _rearm(self):
        self._disarm()
        if self.transport is None or self.transport.is_closing():
            return
        state = self.conn.their_state
        if state is h11.IDLE:
            self._body_since = None
            due = self._waiting_since + HEAD_DEADLINE_SECONDS
        elif state is h11.SEND_BODY:
            if self._body_since is None:
                self._body_since = self.loop.time()
            due = self._body_since + RECEIVE_DEADLINE_SECONDS
        else:
            self._body_since = None
            return
        self._deadline = self.loop.call_at(due, self._expire)

    def _expire(self):
        self._disarm()
        self._disarm_send()
        if self.transport is not None:
            self.transport.abort()


class ListenerSSLProtocol(sslproto.SSLProtocol):
    """asyncio's TLS protocol reading through a ``SSL_READ_BUFFER_BYTES`` buffer, with
    ``SSL_FLOW_CONTROL_BYTES`` high-water marks for the data it buffers in each direction.
    """

    max_size = SSL_READ_BUFFER_BYTES

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._set_read_buffer_limits(high=SSL_FLOW_CONTROL_BYTES)
        self._set_write_buffer_limits(high=SSL_FLOW_CONTROL_BYTES)


class ListenerEventLoop(asyncio.SelectorEventLoop):
    """The owner guest service's event loop: every TLS server it creates bounds its TLS handshake by
    the head deadline and its TLS shutdown by ``TLS_SHUTDOWN_SECONDS``, and every TLS connection it
    accepts is a ``ListenerSSLProtocol`` (its buffers bounded)."""

    async def create_server(self, *args, **kwargs):
        if kwargs.get("ssl") is not None:
            if kwargs.get("ssl_handshake_timeout") is None:
                kwargs["ssl_handshake_timeout"] = HEAD_DEADLINE_SECONDS
            if kwargs.get("ssl_shutdown_timeout") is None:
                kwargs["ssl_shutdown_timeout"] = TLS_SHUTDOWN_SECONDS
        return await super().create_server(*args, **kwargs)

    def _make_ssl_transport(
        self,
        rawsock,
        protocol,
        sslcontext,
        waiter=None,
        *,
        server_side=False,
        server_hostname=None,
        extra=None,
        server=None,
        ssl_handshake_timeout=None,
        ssl_shutdown_timeout=None,
    ):
        # asyncio.selector_events.BaseSelectorEventLoop._make_ssl_transport (CPython 3.11 to 3.14)
        # with the listener's SSLProtocol: asyncio's allocates its 256 KiB read buffer in its
        # constructor, so it cannot be swapped afterwards without that allocation.
        self._ensure_fd_no_transport(rawsock)
        ssl_protocol = ListenerSSLProtocol(
            self,
            protocol,
            sslcontext,
            waiter,
            server_side,
            server_hostname,
            ssl_handshake_timeout=ssl_handshake_timeout,
            ssl_shutdown_timeout=ssl_shutdown_timeout,
        )
        selector_events._SelectorSocketTransport(
            self, rawsock, ssl_protocol, extra=extra, server=server
        )
        return ssl_protocol._app_transport


def config_options():
    """The uvicorn ``Config`` options both owner listeners share (besides the app, port and TLS
    identity). No websocket protocol: neither app has a websocket route, and an upgraded connection
    would leave these deadlines."""
    return {
        "http": DeadlineH11Protocol,
        "ws": "none",
        "timeout_keep_alive": KEEPALIVE_SECONDS,
    }
