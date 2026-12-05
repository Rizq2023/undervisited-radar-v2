# Quiet Meridian v2 — Undervisited Radar

A compact forecaster that ranks the Roblox games likeliest to pass
100,000 visits within 30 days of a snapshot. It reads one snapshot
and writes a ranked shortlist of at most ten game ids.

## How it works

The odds that matter are P(breakout | speed + staying power). A
16-feature logistic model (weights fitted offline on the 12 public
practice snapshots) scores every eligible game (<25,000 visits).
One-day spikes are clipped first, because they fade within days and
carry no signal about the next 30 days.

The week kind is read off platform drift by nearest centroid
(none / quiet / normal / viral), and the pick count follows the
kind: 0 / 3 / 6 / 10. A week with no breakout answers with an empty
list. When the summed probabilities reach 8 or more, the week is
viral in effect and 10 games are picked.

## Run

```sh
python3 main.py
```

The program reads each `<id>.in` from `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes `<id>.out` with
`{"ranked": ["g123", ...]}` to `$MAKEFUN_OUTPUT_DIR` (default
`/output`). Pure Python 3 standard library, fully deterministic
(no randomness, no clock, no network), well inside the 2-second
cap per test.

## Results (dev phase, 13 public examples)

- Dev score 100/100; practice average 0.728 (quiet 0.57, normal
  0.53, viral 0.81, no-breakout weeks 1.00).
- Output identical to the original Quiet Meridian on all 13
  examples; this version is a compact rewrite of the same model
  (same logic, same fitted weights) in about 20% fewer bytes,
  which matters because ties are broken by compressed repo size.
  The model itself is already at its local optimum — simple
  heuristics score far worse (0.03–0.26) and every model tweak
  tested made it worse — so the win here is size, not a new model.
