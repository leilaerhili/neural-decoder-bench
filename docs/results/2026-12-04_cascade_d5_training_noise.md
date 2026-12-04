# Choosing the training noise level, surface code d = 5 (2026-12-04)

**Question:** the Cascade paper trains at p = 0.7%, but under our uniform noise
0.5% is already above threshold (`2026-11-20_reference_surface.md`). Which
training noise level works best?

**Setup:** NVIDIA L4 (Brev). Three runs, identical except for p_train:
`surface_d5`, uniform noise, H = 128, L = 5, batch 1024, lr 1e-3, AdamW,
1e7 training shots each, low-p curriculum (2%). About 23 minutes each.
All three scored on the **same 200,000 test shots** at p = 0.3%.

| Trained at | Cascade wrong | LER/shot [95% CI] | ÷ PyMatching |
|---|---|---|---|
| 0.3% | 5,220 | 2.61e-2 [2.54, 2.68] | 0.73 [0.71, 0.75] |
| **0.5%** | **5,082** | **2.54e-2 [2.47, 2.61]** | **0.71 [0.70, 0.73]** |
| 0.7% (paper) | 5,297 | 2.65e-2 [2.58, 2.72] | 0.74 [0.73, 0.76] |

PyMatching on the same shots: 7,134 wrong (3.57e-2). Tesseract (long-beam) at
this setting: 2.16e-2 (reference sweep, 10,000 shots).

**Conclusions**
- **Train at 0.5%.** The margin over 0.3% and 0.7% is small but measured on
  identical shots. The paper's 0.7% is not the best choice under our noise
  model, as the advisor predicted.
- **Already close to the G1 target after a short run:** 29% fewer errors than
  PyMatching and about 1.18× Tesseract (target: better than PyMatching and
  within 2× of Tesseract). d = 7 still has to confirm it.
- Training ran at ~7,200 shots/s, half the speed test's 13,800/s: per-step
  GPU waits in the loop, fixed after this run (decision log, 2026-12-04).
