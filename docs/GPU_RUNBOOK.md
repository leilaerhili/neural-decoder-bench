# GPU runbook: training Cascade on a rented GPU

Step-by-step instructions for the first GPU session (Phase 2: Cascade on the
surface code, distances 5 and 7). Read it once fully before renting: the meter
runs from the moment the machine starts.

## 0. Before renting (free, on your laptop)

- `pytest` passes on your laptop, and everything is pushed to GitHub (the GPU
  machine downloads the code from there).
- Check whether the university can give you GPU time (free). If yes, skip
  step 1 and run steps 2–7 on the cluster instead.

## 1. Rent the machine

Any GPU rental service works (RunPod, Lambda, Vast.ai, ...). What to pick:

| Setting | Choose | Why |
|---|---|---|
| GPU | One consumer or mid-range card (e.g. RTX 4090, L4, A10, A100). Not 8 GPUs. | Our models are small (≈ 0.3–1M parameters); a big GPU barely helps. Run the speed test (step 3) and compare price per run, not price per hour. |
| CPUs | 8 or more | Workers generate training problems on the CPU. |
| Disk | 30–50 GB | PyTorch alone is several GB. |
| Image/template | One with PyTorch + CUDA preinstalled | Saves setup time. |
| On-demand vs spot | On-demand for the first session | Spot is cheaper but can stop at any moment. Training resumes automatically, so spot is fine once things work. |

Prices change; check them on the day. Rough guide: consumer GPUs well under
$1/hour, A100/H100 a few $/hour.

## 2. Set up (≈ 10 minutes)

Open the machine's terminal (web terminal or `ssh`), then:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
git clone https://github.com/leilaerhili/neural-decoder-bench
cd neural-decoder-bench
git checkout cascade-surface          # or main, once merged
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[baselines,nn,dev]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
pytest -q
```

The `python -c` line must print `True` and the GPU's name. If it prints
`False`, PyTorch can't see the GPU: stop and ask before going further.

## 3. Speed test (≈ 5 minutes)

```bash
python scripts/benchmark_training.py --price-per-hour 0.70   # use your machine's real price
```

It prints samples/s, hours and cost per 1e8-sample run for distances 5 and 7.
Pick the batch size and number of workers with the highest samples/s. Write
the numbers into `docs/results/` (they're the "G0c-surface pilot" in the plan).

**Stop and rethink if** a distance-7 run would cost more than about $15:
the whole core project has to fit in about $150.

## 4. Train: one command runs everything (unattended, ~15 hours)

The training noise level was settled on 2026-12-04 (0.5%; see
`docs/results/2026-12-04_cascade_d5_training_noise.md`). Everything else in
Phase 2 is one script: two short learning-rate runs, picking the best rate on
identical test shots, the four long runs (d5 seeds 0–2, d7 seed 0), and
scoring them against PyMatching.

On the GPU machine (prompt `ubuntu@brev-...`), one command at a time:

```bash
cd ~/neural-decoder-bench
source .venv/bin/activate
git pull
nohup bash scripts/run_surface_phase2.sh > phase2.log 2>&1 &
```

`nohup ... &` keeps it running after you disconnect or close the laptop. (We
use it instead of tmux because tmux's `Ctrl-b` shortcut is easy to get wrong.)

Check progress any time:

```bash
cd ~/neural-decoder-bench
grep "^\[" phase2.log        # one line per started/finished run
tail -3 phase2.log           # latest training progress
```

Healthy training lines show `samples_per_s` around 12,000–14,000 for d = 5
and ~4,000 for d = 7 on an L4. (Before the 2026-12-04 speed-up it was ~7,200.)

**If the machine stops or the connection drops mid-run:** reconnect, then
rerun the same `nohup` line. Finished runs are skipped and the interrupted one
resumes where it was. Rough timing on an L4: learning-rate runs ~45 min, each
d = 5 run ~2–4 h, the d = 7 run ~6–7 h, scoring ~30 min, about 15 hours total
(~$13–15 at $0.90/h).

When `phase2.log` ends with `ALL DONE`, go straight to step 7 and stop the
machine.

## 5. Score the models (done by the script; to rerun by hand)

```bash
for P in 0.001 0.002 0.003 0.005; do
  python scripts/eval_checkpoint.py runs/cascade_d5_uniform_s0/final.pt --p $P --shots 1000000
done
```

This scores Cascade and PyMatching on the same shots and prints the ratio.
Tesseract comparisons use `results/reference_surface.jsonl`, computed on a CPU.

## 6. Bring the results home

The trained models are not in git (too big). Copy them to your laptop. From
your **laptop's** terminal (the host and port are on the rental page):

```bash
scp -P <port> -r root@<host>:neural-decoder-bench/runs ~/code/neural-decoder-bench/
scp -P <port> root@<host>:neural-decoder-bench/results/neural.jsonl ~/code/neural-decoder-bench/results/
```

Then commit `results/neural.jsonl` and a short write-up in `docs/results/`.

## 7. Stop the machine

**Stop or terminate it on the rental website.** Closing the browser tab does
not stop billing. Check the billing page afterwards.

## What "success" looks like (gate G1 in PLAN.md)

On distances 5 and 7, uniform noise, p ≤ 0.3%:
- Cascade makes fewer errors than PyMatching, and
- at most 2× Tesseract's errors, and
- going from d = 5 to d = 7 reduces errors at least as much as it does for PyMatching.
