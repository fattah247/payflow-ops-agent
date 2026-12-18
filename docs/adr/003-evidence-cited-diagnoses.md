# 003 Every Diagnosis Cites the Tool Calls It Rests On

## Context

A diagnosis is something a person acts on: they retry a call, tell a shop, or approve a reversal. A model can state something no tool returned, and a confident sentence reads the same whether it's grounded or not. The person needs to see where each claim came from, and the agent needs to reject a claim that came from nowhere.

The final answer is already held to a JSON schema. A schema can check the shape of an answer, but it can't know which tool calls happened in this run.

## Decision

- A diagnosis has a classification, a summary, evidence, a recommended action, an optional `proposal_id` and a confidence. Each evidence item names the id of a tool call and what that call's result shows.
- The agent checks every answer against what actually happened in the run:
  - Each evidence id must be a call made in this run that reached PayFlow, whether it succeeded or PayFlow answered with an error such as not found. A call refused before it ran (an unknown tool, bad arguments, over budget) isn't evidence.
  - The answer must be about the payment that was asked about.
  - A `proposal_id` must follow ADR 001.
  - Every class but `needs_human_review` must cite at least one call.
- A rejected answer gets one retry. The model is told exactly what was wrong and which call ids it may cite. Values quoted back from the model are cut short, so a long made-up id can't flood the message.
- If the second answer is rejected too, the payment goes to a person as `needs_human_review`, with the reason. The fallback keeps any proposal the run made (ADR 001), and it can't fail: ids have a length limit and its text is cut to fit.

## Consequences

Every accepted claim points at a tool result in the run's trace, so a reviewer can check it. A diagnosis can still be grounded and wrong. The evals measure that separately, along with how often answers are grounded. The retry costs one model call, which counts against the run's budget (ADR 002).
