"""The DSV4.1 status surface on a single instance: the JSON the page polls, and the page itself.

The runner already publishes each card's numbers as ``card<N>.json`` (``host_tier.publish_card_status`` on the metrics
tick), and the page already exists for the prefill/decode proxy (``disaggregation/hpu_state/ui/status.html``).  What was
missing is the surface on a plain serve: this mounts the two routes the page asks for, and reads the same files, through the
same ``merge_status`` the proxy uses, so a single-card serve and the proxy cannot disagree about a number.

Off unless ``SGLANG_HPU_DSV41_STATUS_DIR`` says where the runner publishes: mounting an empty page that polls a directory
nothing writes would be the UI equivalent of the one-expert stub that 583 deleted.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib

logger = logging.getLogger(__name__)

#: Where the runner publishes ``card<N>.json``; both the page and the dispatcher read this directory.
STATUS_DIR_ENV = "SGLANG_HPU_DSV41_STATUS_DIR"

#: The page, owned by the disaggregation package because the proxy serves it too.
_PAGE = (
    pathlib.Path(__file__).resolve().parents[3]
    / "disaggregation"
    / "hpu_state"
    / "ui"
    / "status.html"
)


def status_dir() -> str:
    return os.environ.get(STATUS_DIR_ENV, "").strip()


def page_path() -> pathlib.Path:
    return _PAGE


def read_cards(directory: str) -> tuple[list[dict], list[str]]:
    """Every ``card<N>.json`` in ``directory``, ordered, plus the ones that could not be read.

    A card that fails to parse is reported rather than dropped - the page shows a gap instead of a wrong total - which is
    the same rule the proxy follows.
    """
    cards: list[dict] = []
    errors: list[str] = []
    for path in sorted(pathlib.Path(directory).glob("card*.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        if not isinstance(payload, dict) or "experts" not in payload:
            errors.append(f"{path.name}: not a card status payload")
            continue
        cards.append(payload)
    return cards, errors


def aggregate(directory: str) -> dict:
    """The payload ``/dsv41/status`` serves: the cards, the totals, and what could not be read."""
    from sglang.srt.disaggregation.hpu_state.proxy import merge_status

    cards, errors = read_cards(directory)
    return merge_status(cards, errors=errors)


def register_status_routes(app) -> bool:
    """Mount ``/dsv41/status`` and ``/dsv41/`` on a FastAPI app; returns whether they were mounted."""
    directory = status_dir()
    if not directory:
        logger.debug("%s is unset, so the DSV4.1 status page is not mounted", STATUS_DIR_ENV)
        return False
    page = page_path()
    if not page.is_file():
        logger.warning("the DSV4.1 status page is missing at %s; not mounting it", page)
        return False

    from fastapi.responses import HTMLResponse

    @app.get("/dsv41/status")
    def _status() -> dict:
        return aggregate(directory)

    @app.get("/dsv41/", response_class=HTMLResponse)
    def _page() -> str:
        return page.read_text()

    logger.info(
        "DSV4.1 status: /dsv41/ serves %s and /dsv41/status reads %s", page.name, directory
    )
    return True
