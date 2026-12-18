"""PayFlow's read endpoints as typed calls. Only endpoints listed in docs/payflow-gaps.md."""

from pydantic import BaseModel, TypeAdapter, ValidationError

from payflow_ops_agent.payflow_client import (
    Params,
    PayFlowClient,
    PayFlowProtocolError,
    PayFlowResponse,
    api_path,
)

DEFAULT_PAGE_SIZE = 100
DEFAULT_MAX_PAGES = 5


class PayFlowGapError(Exception):
    """PAYFLOW GAP: the agent needs data PayFlow has no endpoint for (docs/payflow-gaps.md)."""


class PayFlowApi:
    def __init__(self, client: PayFlowClient, *, max_pages: int = DEFAULT_MAX_PAGES) -> None:
        self._client = client
        self._max_pages = max_pages

    def _one[M: BaseModel](self, model: type[M], path: str, params: Params | None = None) -> M:
        response = self._client.get(path, params)
        return _parse(TypeAdapter(model), response, path)

    def _many[M: BaseModel](
        self, model: type[M], path: str, params: Params | None = None
    ) -> list[M]:
        adapter = TypeAdapter(list[model])  # type: ignore[valid-type]
        rows: list[M] = []
        query = {"limit": DEFAULT_PAGE_SIZE, **(params or {})}
        for page in self._client.get_pages(path, query, max_pages=self._max_pages):
            rows.extend(_parse(adapter, page, path))
        return rows


def _parse[T](adapter: TypeAdapter[T], response: PayFlowResponse, path: str) -> T:
    try:
        return adapter.validate_python(response.body)
    except ValidationError as exc:
        raise PayFlowProtocolError(
            f"unexpected response shape: {exc.errors(include_url=False)[0]['msg']}",
            method="GET",
            path=path,
            status=response.status,
            request_id=response.request_id,
        ) from exc


__all__ = ["PayFlowApi", "PayFlowGapError", "api_path"]
