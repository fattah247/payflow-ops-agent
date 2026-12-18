"""A typed, synchronous HTTP client for PayFlow's API."""

import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from types import TracebackType
from typing import Self
from urllib.parse import quote

import httpx
from pydantic import JsonValue, SecretStr, TypeAdapter, ValidationError

from payflow_ops_agent import __version__
from payflow_ops_agent.payflow_client.errors import (
    ApiError,
    PayFlowConnectionError,
    PayFlowError,
    PayFlowProtocolError,
    PayFlowTimeoutError,
    error_for_status,
)
from payflow_ops_agent.payflow_client.retry import (
    RetryPolicy,
    may_retry,
    retry_after_seconds,
    should_retry_status,
)
from payflow_ops_agent.settings import Settings

Params = Mapping[str, str | int | None]

_JSON = TypeAdapter[JsonValue](JsonValue)


def api_path(*segments: str) -> str:
    """Build `/api/...` with each segment percent-encoded, so an id can't add path parts."""
    return "/api/" + "/".join(quote(segment, safe="") for segment in segments)


@dataclass(frozen=True)
class PayFlowResponse:
    status: int
    body: JsonValue
    request_id: str
    next_after: str | None
    replayed: bool
    raw: bytes = b""


class PayFlowClient:
    def __init__(
        self,
        base_url: str,
        api_key: SecretStr,
        *,
        timeout_seconds: float = 10.0,
        retry: RetryPolicy | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._retry = retry or RetryPolicy()
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 5.0)),
            headers={
                "Authorization": f"Bearer {api_key.get_secret_value()}",
                "Accept": "application/json",
                "User-Agent": f"payflow-ops-agent/{__version__}",
            },
            transport=transport,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Self:
        return cls(
            str(settings.payflow_base_url),
            settings.require_api_key(),
            timeout_seconds=settings.payflow_timeout_seconds,
            retry=RetryPolicy(max_retries=settings.payflow_max_retries),
            transport=transport,
            sleep=sleep,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def get(self, path: str, params: Params | None = None) -> PayFlowResponse:
        return self._send("GET", path, params=params)

    def post(
        self, path: str, body: JsonValue, *, idempotency_key: str | None = None
    ) -> PayFlowResponse:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        return self._send("POST", path, json=body, headers=headers)

    def get_pages(
        self, path: str, params: Params | None = None, *, max_pages: int
    ) -> Iterator[PayFlowResponse]:
        """Follow PayFlow's keyset paging (`X-Next-After`), at most `max_pages` pages."""
        query = dict(params or {})
        for _ in range(max_pages):
            page = self.get(path, query)
            yield page
            if page.next_after is None:
                return
            query["after"] = page.next_after

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: Params | None = None,
        json: JsonValue = None,
        headers: Mapping[str, str] | None = None,
    ) -> PayFlowResponse:
        request_id = f"ops-agent-{uuid.uuid4().hex}"
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        retries_left = self._retry.max_retries if may_retry(method) else 0
        retry_number = 0
        while True:
            try:
                response = self._http.request(
                    method,
                    path,
                    params=clean_params,
                    json=json if method != "GET" else None,
                    headers={"X-Request-Id": request_id, **(headers or {})},
                )
            except httpx.TimeoutException as exc:
                error: PayFlowError = PayFlowTimeoutError(
                    _timeout_message(method, exc), method=method, path=path, request_id=request_id
                )
                wait = self._retry.delay(retry_number)
            except httpx.TransportError as exc:
                error = PayFlowConnectionError(
                    f"could not reach PayFlow: {exc}",
                    method=method,
                    path=path,
                    request_id=request_id,
                )
                wait = self._retry.delay(retry_number)
            else:
                if response.is_success:
                    return _parse_success(response, method, path, request_id)
                body = _parse_error_body(response)
                error = error_for_status(
                    response.status_code,
                    body,
                    method=method,
                    path=path,
                    request_id=response.headers.get("X-Request-Id", request_id),
                )
                if not should_retry_status(response.status_code, body.retryable):
                    raise error
                wait = self._retry.delay(retry_number, retry_after_seconds(response))
            if retries_left == 0:
                raise error
            retries_left -= 1
            retry_number += 1
            self._sleep(wait)


def _timeout_message(method: str, exc: httpx.TimeoutException) -> str:
    if may_retry(method):
        return f"no response in time ({type(exc).__name__})"
    return f"no response in time ({type(exc).__name__}); the outcome is unknown, not failed"


def _parse_success(
    response: httpx.Response, method: str, path: str, request_id: str
) -> PayFlowResponse:
    if response.status_code == 204 or not response.content:
        body: JsonValue = None
    else:
        try:
            body = _JSON.validate_json(response.content)
        except ValidationError as exc:
            raise PayFlowProtocolError(
                f"response is not JSON: {exc.errors()[0]['msg']}",
                method=method,
                path=path,
                status=response.status_code,
                request_id=request_id,
            ) from exc
    return PayFlowResponse(
        status=response.status_code,
        body=body,
        request_id=response.headers.get("X-Request-Id", request_id),
        next_after=response.headers.get("X-Next-After"),
        replayed=response.headers.get("Idempotent-Replayed") == "true",
        raw=response.content,
    )


def _parse_error_body(response: httpx.Response) -> ApiError:
    try:
        return ApiError.model_validate_json(response.content)
    except ValidationError:
        # A proxy or a crash can answer with HTML or nothing: keep the status, drop the body.
        return ApiError(status=response.status_code, error=response.reason_phrase or None)
