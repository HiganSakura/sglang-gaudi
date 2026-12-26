# SPDX-License-Identifier: Apache-2.0
"""A job this server cannot run, refused before it is queued.

Several servers of one model can differ in capacity (a 2-card server compiles smaller shapes than a 4-card one). A
front end that routes between them (sub2api's render queue) sends a job to another server on this refusal, so it must
be told apart from a bad request: the HTTP API answers it with 413 and the code below, before any work is done.
"""

from __future__ import annotations

SERVER_CAPACITY_ERROR_CODE = "exceeds_server_capacity"


class ServerCapacityError(Exception):
    """The job needs ``rows`` packed rows; this server runs at most ``max_rows``."""

    def __init__(self, message: str, *, rows: int, max_rows: int) -> None:
        super().__init__(message)
        self.rows = int(rows)
        self.max_rows = int(max_rows)

    def to_response(self) -> dict:
        return {
            "error": {
                "type": "invalid_request_error",
                "code": SERVER_CAPACITY_ERROR_CODE,
                "message": str(self),
                "rows": self.rows,
                "max_rows": self.max_rows,
            }
        }
