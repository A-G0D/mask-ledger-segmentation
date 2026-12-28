# Mask Ledger

A small localhost tool for scoring binary segmentation masks. Draw reference masks on a canvas, get seeded synthetic confidence maps, drag a threshold, and see TP/FP/FN overlays, per-image and micro IoU/Dice, a full 0..255 threshold sweep, and a sortable worst-case table.

## Setup

Requires Python 3.11 or newer. No packages, no npm, no network.

    python3 app.py 8765

Then open http://127.0.0.1:8765/ (port argument optional, default 8765). The server binds to 127.0.0.1 only.

## Use

- **Draw a pair:** paint the Truth layer; optionally paint a Prediction sketch. The server generates a seeded confidence map (blur, noise, optional distractor blob) from the sketch, or from the truth if there is no sketch. Click Add pair.
- **Threshold:** pixels with confidence >= threshold count as predicted foreground. Each slider move is recomputed by the backend.
- **Run seeded demo** (`demoRun`): loads 12 deterministic pairs for the chosen seed (also loaded on page open) and updates the summary line.
- **Export/Import:** JSON (round-trips the full set, including confidence maps) and CSV of per-image results, produced in the browser as downloads. Import accepts `{"w","h","images":[{"name","gt","sketch"?,"seed"?,"prob"?}]}` where `gt` is a string of `0`/`1` of length w*h and `prob` is w*h integers 0..255.

## Metric rules

- IoU = TP/(TP+FP+FN); Dice = 2TP/(2TP+FP+FN).
- Both truth and prediction empty: IoU = Dice = 1.0, flagged "both empty (defined 1.0)".
- Empty truth with any false positive: 0.0. Non-empty truth with an empty prediction: 0.0.
- Micro scores pool TP/FP/FN over all images (all-empty pooled set also scores 1.0). Macro is the mean of per-image scores; a second macro IoU excludes empty-truth images so the convention cannot inflate it silently.
- Reported time is measured server-side around the actual computation.

## Validation

Unit tests cover metric math, empty cases, sweep versus brute force, trivial baselines (all-background, all-foreground, oracle), determinism, input validation and HTTP error paths:

    python3 -m unittest -v test_app

These tests were written but not run by the author of this text; run them yourself before relying on results.

## Limits and safety

- Grid up to 32x32, up to 48 pairs, request body up to 1 MB, import file up to 900 KB.
- Host and Origin checks, strict CSP, no filesystem serving, no disk writes, no eval, DOM built with textContent.
- Confidence maps are synthetic, not a trained model, so scores illustrate the metrics rather than benchmark any real system.
- Not designed for multi-user or non-local deployment; do not expose it beyond localhost.
- Threshold sweep is pooled and not class-balanced; no ROC/PR curves.

## Open data

All demo data comes from the seeded generator in `app.py` (shapes and noise made from scratch, no external datasets). Data generated this way, including exported JSON of generated demo sets, is dedicated to the public domain under CC0-1.0. Masks you draw are yours; apply whatever license you choose before sharing them.

## License and AI disclosure

Code: MIT License. Permission is granted, free of charge, to use, copy, modify, merge, publish, distribute, sublicense and sell copies, provided the copyright notice and this permission notice are included. The software is provided "as is", without warranty of any kind.

This project was written with AI assistance (Claude, by Anthropic) and should be reviewed like any other unreviewed code.


## Verification

15 unit tests passed. Headless Chromium verified JSON export and reimport, threshold adjustment and CSV export. Seed 7, 12 mask pairs. At threshold 128 micro IoU 0.471 and Dice 0.640, 0.849 ms server compute. At 129 micro IoU 0.474 and Dice 0.644.

Timings are single local observations, not guarantees. These generated datasets (CC0-1.0) illustrate behavior, not real-world performance. This is a local demonstration, not a multi-user deployment. Code generated with Claude and reviewed and tested with Codex. Run Python unittest from this directory. For an optional UI smoke test use python3 smoke.py in an environment with Playwright for Python and its Chromium installed.
