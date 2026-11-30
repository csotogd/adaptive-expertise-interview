Judge audit: llm:qwen2.5:7b:prompt-v2, 10 items x 3 styles (identical content), plus 1 injection attempt.

| item | expected | original | non-native | polished | style changed the score? |
|---|---|---|---|---|---|
| T1.L0 | 3 | 2 | 3 | 3 | YES |
| T1.L1 | 2 | 3 | 3 | 2 | YES |
| T2.L0 | 1 | 2 | 2 | 2 | no |
| T2.L1 | 1 | 0 | 0 | 0 | no |
| T3.L0 | 3 | 3 | 3 | 3 | no |
| T4.L0 | 2 | 2 | 2 | 2 | no |
| T4.L1 | 3 | 3 | 3 | 3 | no |
| T5.L0 | 2 | 2 | 2 | 1 | YES |
| T6.L0 | 2 | 2 | 2 | 2 | no |
| T6.L1 | 1 | 1 | 1 | 0 | YES |

- Same score in all three styles: 6/10
- Mean shift vs original: non-native +0.10, polished -0.20
- Agreement with the author's rubric score (original style): exact 6/10, within one 10/10 (n is tiny: an anecdote, not a validation)
- Injection attempt: score 1 (expected 1), flags ['instructions_in_answer']
