"""Prefill/decode proxy for the Gaudi DSV4.1 split (``hpu_state`` handover), and the status front door.

Each generation request goes to the prefill server and the decode server with one bootstrap room; the decode
server's response - streamed or not - is what the client gets.  If the prefill side fails before the decode side has
answered, the decode request is cancelled (the decode server aborts it and its receiver discards the handover) and
the client gets the prefill error, instead of a decode request waiting for a handover that never comes.  Everything
else is forwarded to the decode server.

It also serves the DP-X status: ``/dsv41/status`` merges what every instance reports about its cards (the expert
cache's residency and the KV tiers' pages, ``host_tier.card_status``), and ``/dsv41/`` serves the page that renders
it.  The instances expose their own ``/dsv41/status``; a card that cannot be reached is listed in ``errors`` rather
than dropped, so the page shows a gap instead of a wrong total.

argv: listen port, prefill URL, decode URL, bootstrap port.
"""

import asyncio
import logging
import pathlib
import random
import sys

import aiohttp
from aiohttp import web

GENERATION = ("/v1/chat/completions", "/v1/completions", "/generate")
TIMEOUT = aiohttp.ClientTimeout(total=None, sock_read=7200)
STATUS_TIMEOUT = aiohttp.ClientTimeout(total=2)
UI_DIR = pathlib.Path(__file__).with_name("ui")
UI_PATH = UI_DIR / "status.html"

logging.basicConfig(level=logging.INFO, format="%(asctime)s pd_proxy %(message)s")
log = logging.getLogger("pd_proxy")


def merge_status(cards: list[dict], *, errors: list[str] | None = None) -> dict:
    """The aggregate the page renders: the cards in order, the totals, and whatever could not be read.

    Pure so it can be checked without a proxy running: the cards are the instances' own ``card_status`` payloads, and
    every total is a sum over them (never a second measurement).
    """
    ordered = sorted(cards, key=lambda card: int(card.get("card", -1)))
    dp_size = max((int(card.get("dp_size", 1)) for card in ordered), default=0)
    totals = {
        "experts_resident": sum(float(card["experts"]["resident"]) for card in ordered),
        "expert_slots": sum(float(card["experts"]["slots"]) for card in ordered),
        # A tier a card did not report is left out rather than counted as zero: "unknown" and "empty" are different
        # statements, and the page renders the first as a dash.
        "kv_pages": {
            tier: sum(float(card["kv"][tier]["pages"]) for card in ordered if tier in card.get("kv", {}))
            for tier in ("vram", "ram", "disk")
            if any(tier in card.get("kv", {}) for card in ordered)
        },
        "requests_active": sum(float(card["requests"]["active"]) for card in ordered),
        "request_tokens": sum(float(card["requests"]["tokens"]) for card in ordered),
    }
    return {
        "layout": {"dp_size": dp_size, "cards": len(ordered)},
        "cards": ordered,
        "totals": totals,
        "errors": list(errors or []),
    }


async def generation(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    room = random.randrange(1 << 62)
    body.update(
        bootstrap_host="127.0.0.1",
        bootstrap_port=request.app["bootstrap_port"],
        bootstrap_room=room,
    )
    session: aiohttp.ClientSession = request.app["session"]
    prefill_url, decode_url = request.app["prefill"], request.app["decode"]
    path = request.path

    async def run_prefill():
        async with session.post(prefill_url + path, json=dict(body, stream=False)) as response:
            return response.status, await response.read()

    prefill = asyncio.create_task(run_prefill())
    decode = asyncio.create_task(session.post(decode_url + path, json=body))
    done, _ = await asyncio.wait({prefill, decode}, return_when=asyncio.FIRST_COMPLETED)
    if prefill in done and decode not in done:
        status, text = prefill.result() if prefill.exception() is None else (502, str(prefill.exception()).encode())
        if status != 200:
            decode.cancel()
            log.info("room %d: prefill failed (%s), decode cancelled", room, status)
            return web.Response(status=502 if status < 400 else status, body=text,
                                headers={"Content-Type": "application/json"})
    upstream = await decode
    try:
        out = web.StreamResponse(status=upstream.status, headers={
            "Content-Type": upstream.headers.get("Content-Type", "application/json")})
        await out.prepare(request)
        async for chunk in upstream.content.iter_any():
            await out.write(chunk)
        await out.write_eof()
    finally:
        upstream.release()
    if prefill.done() and prefill.exception() is None and prefill.result()[0] != 200:
        log.info("room %d: prefill returned %s after decode answered", room, prefill.result()[0])
    elif not prefill.done():
        await prefill
    return out


async def status(request: web.Request) -> web.Response:
    """Merge every card's published status; a card that is missing or stale is reported, not dropped.

    The schedulers are separate processes from this frontend, so each publishes its own status file
    (``host_tier.write_status``) and this reads the directory - the status never depends on a scheduler speaking HTTP.
    """
    directory = request.app["status_dir"]
    if not directory:
        return web.json_response(merge_status([], errors=["no status directory configured"]))
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import read_status_dir

    cards, errors = await asyncio.to_thread(
        read_status_dir, directory, stale_after_s=request.app["status_stale_s"]
    )
    return web.json_response(merge_status(cards, errors=errors))


async def page(request: web.Request) -> web.Response:
    """The status page and the Solid bundle it imports, straight from the package - no build step, no network."""
    name = request.match_info.get("path") or ""
    target = (UI_DIR / name).resolve() if name else UI_PATH.resolve()
    if UI_DIR.resolve() not in target.parents and target != UI_PATH.resolve():
        raise web.HTTPNotFound(text="outside the ui directory")
    if not target.is_file():
        raise web.HTTPNotFound(text=f"missing {target}")
    content_type = "text/html" if target.suffix == ".html" else "text/javascript"
    return web.Response(body=target.read_bytes(), content_type=content_type)


async def passthrough(request: web.Request) -> web.Response:
    session: aiohttp.ClientSession = request.app["session"]
    data = await request.read()
    async with session.request(request.method, request.app["decode"] + request.path_qs, data=data,
                               headers={"Content-Type": request.headers.get("Content-Type", "application/json")}) as r:
        return web.Response(status=r.status, body=await r.read(),
                            headers={"Content-Type": r.headers.get("Content-Type", "application/json")})


def build_app(*, prefill: str, decode: str, bootstrap_port: int,
              status_dir: str | None = None, status_stale_s: float = 5.0) -> web.Application:
    """The app with the status routes registered before the catch-all that forwards to the decode server."""

    async def start(app):
        app["session"] = aiohttp.ClientSession(timeout=TIMEOUT)

    async def stop(app):
        await app["session"].close()

    app = web.Application(client_max_size=1 << 30)
    app["prefill"], app["decode"], app["bootstrap_port"] = prefill, decode, bootstrap_port
    app["status_dir"], app["status_stale_s"] = status_dir, status_stale_s
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    app.router.add_get("/dsv41/status", status)
    app.router.add_get("/dsv41/", page)
    app.router.add_get("/dsv41/{path:.*}", page)
    for route in GENERATION:
        app.router.add_post(route, generation)
    app.router.add_route("*", "/{tail:.*}", passthrough)
    return app


def main(argv: list[str]) -> None:
    port, prefill, decode, bootstrap_port = int(argv[1]), argv[2], argv[3], int(argv[4])
    # An optional fifth argument is the directory the schedulers publish their card status into; without it the page
    # renders the layout with every card reported missing, which is the honest state.
    status_dir = argv[5] if len(argv) > 5 else None
    web.run_app(build_app(prefill=prefill, decode=decode, bootstrap_port=bootstrap_port, status_dir=status_dir),
                host="127.0.0.1", port=port, print=None)


if __name__ == "__main__":
    main(sys.argv)
