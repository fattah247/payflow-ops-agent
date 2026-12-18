"""Typed errors for PayFlow calls, built from PayFlow's common error body."""

from pydantic import BaseModel, ConfigDict


class ApiError(BaseModel):
    """PayFlow's error body: every non-2xx response has this shape."""

    model_config = ConfigDict(extra="ignore")

    status: int | None = None
    error: str | None = None
    code: str | None = None
    message: str | None = None
    retryable: bool | None = None
    requestId: str | None = None  # noqa: N815 (PayFlow's field name)


class PayFlowError(Exception):
    """Base class: every failure of a PayFlow call raises a subclass of this."""

    def __init__(
        self,
        message: str,
        *,
        method: str,
        path: str,
        status: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.method = method
        self.path = path
        self.status = status
        self.code = code
        self.request_id = request_id
        self.retryable = retryable

    def __str__(self) -> str:
        where = f"{self.method} {self.path}"
        status = f" -> {self.status}" if self.status is not None else ""
        code = f" {self.code}" if self.code else ""
        return f"{where}{status}{code}: {self.message}"


class PayFlowNotFoundError(PayFlowError):
    """404: the resource does not exist, or the key may not see it."""


class PayFlowAuthError(PayFlowError):
    """401 or 403: the key is missing, wrong, or lacks the right (e.g. FOUR_EYES_REQUIRED)."""


class PayFlowClientError(PayFlowError):
    """Any other 4xx: the request itself was rejected."""


class PayFlowServerError(PayFlowError):
    """5xx: PayFlow failed."""


class PayFlowTimeoutError(PayFlowError):
    """No response in time. For a POST the outcome is unknown, not failed."""


class PayFlowConnectionError(PayFlowError):
    """PayFlow could not be reached."""


class PayFlowProtocolError(PayFlowError):
    """A 2xx response whose body is not the JSON the caller expects."""


def error_for_status(
    status: int, body: ApiError, *, method: str, path: str, request_id: str | None
) -> PayFlowError:
    cls: type[PayFlowError]
    if status == 404:
        cls = PayFlowNotFoundError
    elif status in (401, 403):
        cls = PayFlowAuthError
    elif status >= 500:
        cls = PayFlowServerError
    else:
        cls = PayFlowClientError
    return cls(
        body.message or body.error or f"HTTP {status}",
        method=method,
        path=path,
        status=status,
        code=body.code,
        request_id=body.requestId or request_id,
        retryable=body.retryable,
    )
