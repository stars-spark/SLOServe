# ExpP exploratory run (superseded)

This directory keeps the first ExpP run: 80 measured requests per seed, 3 seeds, Azure Conv Trace
at `rate_scale=3.0`, dual V100S + Qwen2.5-7B. The three-tier arm in that run checked early
rejection before clipping and applied it class-blind. Because interactive requests have the tighter
TTFT SLO, the rule rejected them first (85% of all requests), and interactive SLO fell to 0.018.

The corrected policy (clip first, then batch-only early rejection) is in
`results/raw/expP-final-rs1.5/` and `results/raw/expP-final-rs3.0/`, and is what section M of
`docs/REPORT.md` reports. The raw JSONL/CSV here are retained as a negative iteration and should
not be compared numerically with the final runs without checking the policy/config difference.
