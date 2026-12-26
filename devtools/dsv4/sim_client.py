"""Talk to a running ``tensorsim serve`` instance.

Stdlib only, on purpose: this runs inside the serving process when the mirror
hook is enabled, so it must not add an import to the model path that could
itself become a graph break.

The wire format is TensorSim's flat op record::

    {"op": "compute", "rank": 0, "op_class": "gemm", "flops": 1.2e12,
     "bytes": 8388608, "dtype": "bf16", "label": "..."}

See ``tensorsim --help`` / TensorSim's ``crates/tensorsim-core/src/wire.rs``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8765"


class SimClientError(RuntimeError):
    """The simulator refused a request or could not be reached."""


class SimClient:
    """A client for one ``tensorsim serve`` instance."""

    def __init__(self, url: str = DEFAULT_URL, timeout: float = 60.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.session: str | None = None

    # -- transport ---------------------------------------------------------

    def _request(self, method: str, path: str, payload: object | None = None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.url}{path}",
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")
            raise SimClientError(f"{method} {path} failed ({error.code}): {detail}") from None
        except urllib.error.URLError as error:
            raise SimClientError(
                f"{method} {path} could not reach {self.url}: {error.reason}"
            ) from None
        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))

    # -- endpoints ---------------------------------------------------------

    def health(self) -> dict:
        """Liveness probe."""
        return self._request("GET", "/health")

    def catalog(self) -> dict:
        """Every card, host, link, network, and setup the server knows."""
        return self._request("GET", "/v1/catalog")

    def describe_setup(self, setup_id: str) -> dict:
        """The setup as the server resolves it: card, host, fabric, execution."""
        return self._request("GET", f"/v1/setups/{setup_id}")

    def describe_card(self, card_id: str) -> dict:
        """The card's own time model: launch costs and measured per-operator times."""
        return self._request("GET", f"/v1/cards/{card_id}")

    def open(self, setup: str | dict | None = None, name: str | None = None) -> dict:
        """Open a session and remember its id."""
        payload: dict = {}
        if setup is not None:
            payload["setup"] = setup
        if name is not None:
            payload["name"] = name
        created = self._request("POST", "/v1/session", payload)
        self.session = created["session"]["id"]
        return created

    def _session_path(self, suffix: str) -> str:
        if self.session is None:
            raise SimClientError("no open session: call open() first")
        return f"/v1/session/{self.session}{suffix}"

    def reset(self) -> dict:
        """Forget the ops streamed so far, keeping the session."""
        return self._request("POST", self._session_path("/reset"), {})

    def ops(self, records) -> dict:
        """Stream op records into the open session."""
        return self._request("POST", self._session_path("/ops"), {"ops": list(records)})

    def step(self) -> dict:
        """Price the ops streamed so far and return the step numbers."""
        return self._request("POST", self._session_path("/step"), {})

    def close(self) -> None:
        """Delete the open session, if any."""
        if self.session is not None:
            self._request("DELETE", self._session_path(""))
            self.session = None

    def throughput(
        self,
        prefill=(),
        decode=(),
        setup: str | dict | None = None,
    ) -> dict:
        """Tokens per second for one request shape, without opening a session."""
        payload: dict = {"prefill": list(prefill), "decode": list(decode)}
        if setup is not None:
            payload["setup"] = setup
        return self._request("POST", "/v1/throughput", payload)

    def __enter__(self) -> "SimClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"SimClient({self.url!r}, session={self.session!r})"
