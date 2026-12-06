#!/opt/vllm/bin/python
"""keepalive_relay.py -- an HTTP relay between a Cloudflare quick tunnel and a vLLM server.

Cloudflare answers 524 ("A timeout occurred") when the origin has sent no response headers within 100 s, and
cloudflared then closes its connection to the origin ("Incoming request ended abruptly: context canceled"), so vLLM
aborts the generation.  A non-streaming completion whose generation lasts over 100 s therefore never reaches the
agent: litellm raises Timeout, the agent retries the step, and the step can only succeed by a shorter sample -- a
loss that grows with the arm's time per token (measured 2026-12-06 21:16-22:05 UTC on the DeepSWE wave: 16% of the
stock FP8 server's requests cancelled, 25-39% of the looped arms').

The relay forwards every request verbatim (method, path, query, headers, body) to the server and relays every answer
that arrives within --commit-after seconds (85) as it is: status, headers and body.  If the server has not answered by
then, the relay commits a `200 application/json` chunked response and writes one space every --keepalive seconds (30)
until the server answers, then relays the body: leading whitespace is valid JSON, so the client parses the answer as
usual.  Should the late answer not be a 200 (a server failure after 85 s of generation; a 400 arrives in
milliseconds), the relay drops the connection without the terminating chunk, which the client reads as a connection
error and retries -- the only case in which the relay changes what the client sees.  Streaming answers (SSE) send
their headers at once and pass through unchanged.

  keepalive_relay.py --port 9101 --upstream http://127.0.0.1:8101 [--host 127.0.0.1] [--commit-after 85] [--keepalive 30]

Logs one line per committed request (path, seconds waited, final status) and a counter line every 60 s.
"""
import argparse
import asyncio
import logging
import sys
import time

import aiohttp
from aiohttp import web

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "host", "content-length"}
log = logging.getLogger("relay")


async def handle(request: web.Request) -> web.StreamResponse:
    app = request.app
    stats = app["stats"]
    stats["requests"] += 1
    stats["in_flight"] += 1
    body = await request.read()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    url = app["upstream"] + str(request.rel_url)
    t0 = time.monotonic()
    task = asyncio.ensure_future(app["session"].request(request.method, url, data=body, headers=headers, allow_redirects=False))
    try:
        done, _ = await asyncio.wait({task}, timeout=app["commit_after"])
        if done:
            resp = task.result()
            data = await resp.read()
            out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in HOP}
            return web.Response(status=resp.status, body=data, headers=out_headers)
        # the server is still generating: commit a 200 and keep bytes flowing
        stats["committed"] += 1
        out = web.StreamResponse(status=200, headers={"Content-Type": "application/json"})
        out.enable_chunked_encoding()
        await out.prepare(request)
        while True:
            done, _ = await asyncio.wait({task}, timeout=app["keepalive"])
            if done:
                break
            await out.write(b" ")
        resp = task.result()
        data = await resp.read()
        waited = time.monotonic() - t0
        if resp.status != 200:
            stats["late_errors"] += 1
            log.warning("late %s after %.0f s on %s: dropping the connection (the client retries)", resp.status, waited, request.rel_url)
            out.force_close()
            request.transport.abort()
            raise ConnectionResetError("late upstream error")
        log.info("committed %s: %d bytes after %.0f s", request.rel_url, len(data), waited)
        await out.write(data)
        await out.write_eof()
        return out
    except asyncio.CancelledError:
        stats["client_gone"] += 1
        raise
    finally:
        stats["in_flight"] -= 1
        if not task.done():
            task.cancel()


async def report(app: web.Application) -> None:
    while True:
        await asyncio.sleep(60)
        s = app["stats"]
        log.info("stats requests=%d committed=%d late_errors=%d client_gone=%d in_flight=%d", s["requests"], s["committed"],
                 s["late_errors"], s["client_gone"], s["in_flight"])


async def on_startup(app: web.Application) -> None:
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None),
                                           connector=aiohttp.TCPConnector(limit=0))
    app["reporter"] = asyncio.ensure_future(report(app))


async def on_cleanup(app: web.Application) -> None:
    app["reporter"].cancel()
    await app["session"].close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--upstream", required=True, help="http://127.0.0.1:<server port>")
    ap.add_argument("--commit-after", type=float, default=85.0, help="seconds without an answer before the relay commits a 200 (Cloudflare's limit is 100)")
    ap.add_argument("--keepalive", type=float, default=30.0, help="seconds between keep-alive spaces once committed")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app["upstream"] = a.upstream.rstrip("/")
    app["commit_after"] = a.commit_after
    app["keepalive"] = a.keepalive
    app["stats"] = {"requests": 0, "committed": 0, "late_errors": 0, "client_gone": 0, "in_flight": 0}
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle)
    log.info("relay %s:%d -> %s (commit after %.0f s, keep-alive every %.0f s)", a.host, a.port, app["upstream"], a.commit_after, a.keepalive)
    web.run_app(app, host=a.host, port=a.port, print=None, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
