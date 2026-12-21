"""search_runbooks: passages from PayFlow's ADRs and runbooks, cited like any other tool call."""

from pydantic import Field

from payflow_ops_agent.retrieval.embedder import RetrievalNotInstalledError
from payflow_ops_agent.retrieval.search import Searcher
from payflow_ops_agent.retrieval.store import StoreUnavailableError
from payflow_ops_agent.tools.base import Tool, ToolInput, ToolOutput, ToolUnavailableError
from payflow_ops_agent.tools.payflow_api import PayFlowApi

SEARCH_RUNBOOKS = "search_runbooks"
MAX_K = 8
# Search matches words and alert names as well as meaning, and PayFlow's own terms are what the
# runbook uses: a paraphrase loses them (P3-RECALL, ADR 005).
QUERY_GUIDANCE = (
    "Search with PayFlow's own terms from what you read, such as a break category"
    " (MISSING_CREDIT), an alert name (PayflowLedgerInvariantViolated), a status (NEEDS_REVIEW)"
    " or an error code, not a paraphrase of them."
)


class SearchInput(ToolInput):
    query: str = Field(
        min_length=3,
        max_length=500,
        description="PayFlow's own terms from what you read, e.g. 'MISSING_CREDIT break"
        " PayflowReconciliationBreaksOverdue' or 'PROVIDER_OUTCOME_UNKNOWN NEEDS_REVIEW'.",
    )
    k: int = Field(default=5, ge=1, le=MAX_K, description="How many passages to return.")


class RunbookPassage(ToolOutput):
    path: str
    heading_path: str
    commit: str
    score: float
    text: str

    def summary(self) -> str:
        # Fused reciprocal-rank scores sit around 0.01 to 0.05: two places would hide them.
        return f"{self.path} {self.heading_path} (score {self.score:.4f})"


class RunbookResults(ToolOutput):
    query: str
    commit: str
    passages: list[RunbookPassage]

    def summary(self) -> str:
        if not self.passages:
            return f"no passages at PayFlow {self.commit}"
        top = self.passages[0]
        return f"{len(self.passages)} passage(s) at PayFlow {self.commit}; top: {top.summary()}"


def search_runbooks_tool(searcher: Searcher) -> Tool[SearchInput, RunbookResults]:
    def handler(api: PayFlowApi, args: SearchInput) -> RunbookResults:
        try:
            passages = searcher.search(args.query, args.k)
        except (RetrievalNotInstalledError, StoreUnavailableError) as exc:
            raise ToolUnavailableError(str(exc)) from exc
        return RunbookResults(
            query=args.query,
            commit=searcher.commit,
            passages=[
                RunbookPassage(
                    path=p.path,
                    heading_path=p.heading_path,
                    commit=p.commit,
                    score=round(p.score, 4),
                    text=p.text,
                )
                for p in passages
            ],
        )

    return Tool(
        SEARCH_RUNBOOKS,
        "Search PayFlow's ADRs and operational runbooks for passages about a situation, e.g."
        " what an alert means or what an operator should do next. " + QUERY_GUIDANCE + " Returns"
        " passages with their file, heading and score. Cite this call as evidence when a"
        " passage supports the recommended action.",
        SearchInput,
        handler,
    )
