# Speculative decoding consistency

[Per-prompt results](results.csv) · [Six completion prompts](prompts.json) · [Summary](../../history.md#speculative-decoding-consistency)

Each build ran the same six prompts with and without drafting, using greedy sampling, seed 42 and up to 96 output tokens. Prompt IDs start at one. A blank first difference means the independent outputs matched.

| Measure | Calculation across the six prompts |
|---|---|
| Same prefix | Sum of prefix matches divided by speculative tokens. After a mismatch the comparison restarts from the speculative prefix. |
| Accepted vs greedy | Accepted tokens matching greedy divided by accepted tokens |
| Same position | Matches at the same output index divided by compared positions |
| Outputs changed | Prompts with a first difference |
| Median first change | Median one-based index among changed prompts |
| Draft acceptance | Accepted tokens divided by proposed tokens |

[Compare exam accuracy](../iq2-1m/README.md)
