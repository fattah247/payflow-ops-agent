# 002 A Hard Step and Cost Budget for Every Run

## Context

The agent runs a tool-use loop: the model asks for a tool, gets the result, and asks again until it answers. Nothing in the model stops that loop, and every turn costs time and money. A run that loops, or reads far more than a payment needs, should stop on its own and hand the payment to a person.

A budget checked only after each call isn't enough. The last call can still push the run over, by as much as one full answer.

## Decision

- A run makes at most 8 tool calls. The limit can be set lower, never higher. A ninth call is never run: it gets an `over_budget` result, and the next request tells the model it can't use tools (`tool_choice: none`), so it has to answer. A name the agent doesn't know still counts as a call.
- A run makes at most 2 more model calls than its tool-call limit, which leaves room for the answer and its one retry (ADR 003).
- The token and cost budgets hold for the worst case of every call. Before each model call, its `max_tokens` is lowered so that even if every output token is used and the whole prompt is billed as a cache write (1.25 times the input price, or the model's long-prompt rate once the prompt is that long), the run stays inside both budgets. If fewer than 1024 output tokens would fit, the run stops before the call and the payment goes to `needs_human_review`. The defaults are 200,000 tokens, $1.00 and 16,000 output tokens per call.
- The prompt size is estimated high. The first call's whole request is counted at 2 characters per token. After that, the estimate is the last call's measured prompt and answer, plus the text added since at 1.5 characters per token, plus 100 tokens for the new turn's framing. Each call's estimate is kept in the trace, and the evals compare it with real usage.
- Those numbers come from the first live run (26 runs, 100 model calls). The first version counted added text at 2 characters per token, with nothing for framing. It came in under the real size on 48 of the 100 calls, by up to 129 tokens: tool results ran to 1.7 characters a token, and each turn added framing. With the current numbers none of the 100 is under, and none is more than 20% over. A test replays every recording to keep it that way.
- Prices come from one table, dated 2026-11-03. A model missing from it gets no cost, never a guess, and then only the token budget applies.
- A stop reason the loop doesn't expect ends the run. It isn't resent.

## Consequences

A run never ends over budget, as long as the prompt estimate holds. Lowering `max_tokens` instead of reserving a fixed 16,000 tokens a call keeps the budget usable: at Claude Opus 5.5's prices, a fixed reservation would have let a $1.00 run make only two or three calls. A hard case can run out of budget and go to a person without a diagnosis.
