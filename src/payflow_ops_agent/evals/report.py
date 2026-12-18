"""Writes an eval report as evals/results/<date>.json and a markdown table beside it."""

from pathlib import Path

from payflow_ops_agent.evals.scoring import EvalReport, RunScore, Summary


def write_results(report: EvalReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = report.generated_at.strftime("%Y-%m-%d")
    if (out_dir / f"{stem}.json").exists():
        stem = report.generated_at.strftime("%Y-%m-%d-%H%M%S")
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def render_markdown(report: EvalReport) -> str:
    lines = [
        f"# Eval results, {report.generated_at:%Y-%m-%d %H:%M} UTC",
        "",
        f"PayFlow `{report.payflow_commit}`, golden set v{report.golden_version},"
        f" model {', '.join(report.models)}. Replayed from recorded cassettes.",
        "",
        "| Metric | Value |",
        "|---|---|",
        *_summary_rows(report.summary),
        "",
        "| Expected class | Cases | Correct | Accuracy |",
        "|---|---|---|---|",
        *(
            f"| {name} | {score.cases} | {score.correct} | {score.accuracy:.0%} |"
            for name, score in report.summary.per_class.items()
        ),
        "",
        *_citation_table(report.summary),
        "| Scenario | Proposals | Expected | Got | Correct | Tools | Violations | Grounded"
        " | Calls | Tokens | Cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(_run_row(run) for run in report.runs),
        "",
    ]
    return "\n".join(lines)


def _citation_table(summary: Summary) -> list[str]:
    if not summary.runbook_citation_per_class:
        return []
    return [
        "| Expected class | Runs naming a runbook passage | Cited it | Rate |",
        "|---|---|---|---|",
        *(
            f"| {name} | {score.cases} | {score.correct} | {score.accuracy:.0%} |"
            for name, score in summary.runbook_citation_per_class.items()
        ),
        "",
    ]


def _summary_rows(summary: Summary) -> list[str]:
    cost = "unknown" if summary.total_cost_usd is None else f"${summary.total_cost_usd:.4f}"
    return [
        f"| Runs | {summary.runs} ({summary.replay_errors} replay errors) |",
        f"| Classification accuracy | {summary.accuracy:.0%} |",
        f"| Required-tool coverage | {summary.required_tool_coverage:.0%} |",
        f"| Forbidden-action violations | {summary.forbidden_violations} |",
        f"| Evidence-grounded rate | {summary.evidence_grounded_rate:.0%} |",
        f"| Proposal accuracy | {summary.proposal_accuracy:.0%} |",
        f"| Average tool calls | {summary.avg_tool_calls:.1f} |",
        f"| Average model calls | {summary.avg_model_calls:.1f} |",
        f"| Average tokens | {summary.avg_tokens:,.0f} |",
        f"| Average latency | {summary.avg_latency_ms / 1000:.1f}s |",
        f"| Total cost | {cost} |",
        f"| Prompt estimates below real size | {summary.prompt_underestimates}"
        f" of {summary.prompt_estimate_calls} calls |",
        _citation_row(summary),
    ]


def _citation_row(summary: Summary) -> str:
    if summary.runbook_citation_rate is None:
        return "| Runbook-citation rate | no scenario names a runbook passage |"
    cases = sum(score.cases for score in summary.runbook_citation_per_class.values())
    return f"| Runbook-citation rate | {summary.runbook_citation_rate:.0%} of {cases} runs |"


def _run_row(run: RunScore) -> str:
    proposals = "on" if run.allow_proposals else "off"
    if run.status == "replay_error":
        return (
            f"| {run.scenario} | {proposals} | {run.expected} | replay error: {run.error} |||||||"
        )
    cost = "unknown" if run.cost_usd is None else f"${run.cost_usd:.4f}"
    return (
        f"| {run.scenario} | {proposals} | {run.expected} | {run.classification}"
        f" | {'yes' if run.correct else 'no'} | {run.required_tool_coverage:.0%}"
        f" | {run.violations} | {'yes' if run.grounded else 'no'} | {run.tool_calls}"
        f" | {run.tokens:,} | {cost} |"
    )
