Simulation: 1000 candidates per scenario, seed 0, bank ml_eval-0.2-draft, max 6 questions, min 4.

| scenario | 90% CI coverage | questions | exact tier | placed too high | placed too low | undetermined | bias (logits) |
|---|---|---|---|---|---|---|---|
| design: adaptive, threshold 0.80 | 91% | 5.16 | 71% | 3% | 26% | 43% | -0.00 |
| fixed form, 5 items, no early stop | 91% | 5.00 | 65% | 1% | 34% | 56% | -0.00 |
| fixed order + same stopping rule | 91% | 5.19 | 70% | 2% | 27% | 44% | 0.00 |
| threshold 0.95 (high-risk dial) | 91% | 5.57 | 62% | 1% | 37% | 71% | -0.01 |
| ablation: CV used as prior (+1), same routing | 86% | 5.18 | 74% | 8% | 18% | 42% | 0.22 |
| judge fails 20%, treated as missing | 90% | 4.99 | 66% | 2% | 32% | 58% | -0.00 |
| ablation: judge fails 20%, scored as 0 | 73% | 4.86 | 62% | 1% | 37% | 28% | -0.40 |
| noisy judge (30% off by one) | 86% | 5.15 | 69% | 4% | 27% | 39% | -0.02 |
| lenient judge (+1 on 30%) | 82% | 5.25 | 73% | 10% | 17% | 45% | 0.26 |
| lenient judge, confusion modelled | 90% | 5.20 | 68% | 3% | 29% | 48% | -0.01 |
| miscalibrated bank (sd 0.5 per template) | 86% | 5.19 | 72% | 5% | 23% | 42% | 0.10 |
| bimodal applicant population | 87% | 5.00 | 72% | 1% | 27% | 35% | -0.08 |

Design scenario, true tier (rows) x decided tier (columns); the interview certifies at most advanced:

| true \ decided | not yet verified | practitioner | advanced | recall |
|---|---|---|---|---|
| not yet verified | 490 | 19 | 0 | 96% |
| practitioner | 182 | 173 | 8 | 48% |
| advanced+ | 7 | 76 | 45 | 35% |
