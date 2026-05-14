# NCA Image Generators

Hackable PyTorch experiments for using neural cellular automata as image denoisers,
in-painters, and eventually standalone image generators.

The core idea is to train a local, shared NCA update rule to restore a clean image from a
corrupted initial grid. At generation time we can seed the grid with pure noise, run the
same local dynamics, and watch image structure emerge over time.

![Inpainting validation](runs/flowers-inpaint-10min-001/samples/validation_005000.png)

## How It Works

For each training image:

1. Load a clean image `x`.
2. Mix it with uniform noise: `x_noised = alpha * x + (1 - alpha) * noise`.
3. Seed an `n`-channel grid with `x_noised` in the first RGB channels.
4. Fill hidden channels with small noise or zeros.
5. Optionally append fixed coordinate channels: `x`, `y`, and distance from center.
6. Optionally erase a square patch back to pure noise for inpainting training.
7. Run the NCA for a random number of steps.
8. Read RGB, or dedicated output channels, and regress to the clean image with MSE.

The NCA uses fixed local perception filters, a shared 1x1 update MLP, zero-initialized final
update layer, stochastic update masks, and random unroll lengths. The implementation is
kept deliberately small so it is easy to change the model and training objective.

## Quickstart

```bash
python -m pip install -e .
python -m nca_gen.train --dataset fake --steps 3 --batch-size 2 --image-size 32 --unroll-min 2 --unroll-max 4 --run-name smoke
```

Train a small local Oxford Flowers run:

```bash
python -m nca_gen.train \
  --dataset nkirschi/oxford-flowers \
  --steps 200 \
  --image-size 64 \
  --batch-size 12 \
  --run-name flowers-local
```

## Interactive Viewer

The Flask viewer in `viewer/` lets you load a checkpoint, sample random images, adjust
noise, click or drag to erase square patches, run the NCA with play/pause controls, and
inspect individual hidden state channels.

```bash
python viewer/app.py \
  --checkpoint runs/flowers-inpaint-10min-001/checkpoints/latest.pt \
  --dataset nkirschi/oxford-flowers \
  --split test \
  --port 5050
```

Open `http://127.0.0.1:5050`. Use `--dataset fake` for a dependency-light smoke test.

## Modal Training

Remote training uses Modal and writes results to the `nca-gen-runs` Volume mounted at
`/runs`.

```bash
modal run modal_app.py --steps 300 --image-size 64 --batch-size 16 --run-name flowers-a10g-001
modal volume get nca-gen-runs flowers-a10g-001 runs --force
```

If Modal is not already authenticated, put credentials in `.env` using `.env.example` as
the template, then run:

```bash
set -a; source .env; set +a
modal token set --token-id "$MODAL_TOKEN_ID" --token-secret "$MODAL_TOKEN_SECRET"
```

## Useful Knobs

- `--state-channels`: mutable grid channels, including RGB and any dedicated readout channels.
- `--nca-hidden` and `--nca-depth`: width and depth of the shared 1x1 update MLP.
- `--readout-mode rgb|dedicated`: use the first RGB channels as output or reserve the last 3 channels for output.
- `--use-coords / --no-use-coords`: append fixed x/y/r coordinate features to perception.
- `--hidden-init noise|zeros`: initialize hidden channels with small Gaussian noise or zeros.
- `--alpha-min`, `--alpha-max`: range for per-image noising.
- `--erase-prob`, `--erase-size`: replace a random square of the seeded image with pure noise.
- `--unroll-min`, `--unroll-max`: random NCA steps per training batch.
- `--output-activation identity|sigmoid`: raw RGB state values or sigmoid-constrained outputs.
- `--val-items`, `--val-every`, `--val-alpha-bins`: fixed validation batch size, cadence, and alpha-bin logging.

## Outputs

Each run writes:

- `config.json`: model and training settings.
- `metrics.jsonl`: loss and training diagnostics.
- `samples/comparison_*.png`: clean, noised, reconstructed, and pure-noise generated images.
- `samples/validation_*.png`: fixed validation batches for smoother progress tracking.
- `samples/generation_*.gif`: pure-noise generation trajectory.
- `samples/loss.png`: training curves.
- `checkpoints/latest.pt` and periodic checkpoints.
- `journal.md`: per-run notes with artifact links.

The root [journal.md](journal.md) tracks experiment notes and links to selected artifacts.

## Current Runs

- `runs/flowers-poc-001`: first Oxford Flowers proof of concept.
- `runs/flowers-inpaint-poc-001` through `003`: square-erasing/inpainting experiments.
- `runs/flowers-inpaint-10min-001`: A10G run used by the viewer demo.
- `runs/flowers-scaled-64px-depth4-001`: larger H100 run with 64 channels, 4-layer update MLP, and 192-step validation unroll.
- `runs/flowers-deep8-64px-quick-001`: shorter H100 depth probe with an 8-layer update MLP.

Current run artifacts are included in this initial repository snapshot so journal links work.
New local run outputs are ignored by default unless intentionally added.

## Repo Layout

```text
src/nca_gen/       Training, model, data, eval, and visualization code
viewer/            Flask app for interactive checkpoint inspection
modal_app.py       Modal entrypoint
runs/              Selected experiment artifacts
journal.md         Research notes and run history
```
