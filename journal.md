# NCA Image Generator Journal

## 2026-05-14 - Scaffold

Goal: train image-generating neural cellular automata on Oxford Flowers, starting with the denoising/generation setup:

- First 3 mutable channels are seeded with a noised image.
- Remaining mutable channels are seeded with configurable noise or zeros.
- Optional fixed coordinate features expose x, y, and distance from center.
- The NCA applies local 3x3 perception filters and a shared 1x1 MLP update.
- Random unroll length trains the model to produce a clean RGB readout after many recurrent steps.

Sources checked:

- NCA training note: https://gist.github.com/johnowhitaker/bf664eb56dfe50b05d5ef319a0364dae
- Oxford Flowers dataset card: https://huggingface.co/datasets/nkirschi/oxford-flowers

Initial implementation plan:

- Build a didactic PyTorch package with separate model, data, visualization, and training modules.
- Keep local smoke tests possible without downloading Oxford Flowers by supporting `--dataset fake`.
- Use Modal for GPU runs and persist outputs in a Volume.
- Save comparison PNGs, pure generation GIFs, metrics, checkpoints, and per-run journals.

## 2026-05-14 - First Smoke Tests

Local fake-data smoke:

```bash
PYTHONPATH=src python -m nca_gen.train --dataset fake --steps 3 --batch-size 2 --image-size 32 --num-workers 0 --unroll-min 2 --unroll-max 4 --sample-every 2 --checkpoint-every 2 --sample-items 2 --gif-steps 6 --gif-frames 4 --run-name smoke-final --run-root runs --device cpu
```

Result: training loop, sampling, GIF writing, checkpoint writing, and checkpoint eval all work.

Modal fake-data smoke:

```bash
modal run modal_app.py --steps 1 --image-size 32 --batch-size 2 --run-name modal-smoke --unroll-min 2 --unroll-max 2 --sample-every 1 --checkpoint-every 1 --extra-args "--dataset fake --num-workers 0 --gif-steps 4 --gif-frames 3 --sample-items 2"
```

Result: Modal image builds, GPU function runs, and outputs commit to the `nca-gen-runs` Volume.

## 2026-05-14 - Oxford Flowers POC 001

Command:

```bash
modal run modal_app.py --steps 120 --image-size 64 --batch-size 16 --run-name flowers-poc-001 --unroll-min 32 --unroll-max 64 --sample-every 40 --checkpoint-every 80 --extra-args "--log-every 10 --sample-items 8 --gif-steps 128 --gif-frames 16"
```

Downloaded artifacts:

```bash
modal volume get nca-gen-runs flowers-poc-001 runs --force
```

Run notes:

- Dataset: Oxford Flowers train split, 7,169 examples.
- Image size: 64 px.
- Mutable state channels: 16.
- Readout: first 3 RGB state channels.
- Coordinate features: x, y, distance from center.
- Alpha range: 0.0 to 0.75.
- Unroll range: 32 to 64 NCA steps.
- Best logged training MSE: 0.0371 at step 90.
- Final logged training MSE: 0.0505 at step 120.

Artifacts:

- [Step 1 comparison](runs/flowers-poc-001/samples/comparison_000001.png)
- [Step 40 comparison](runs/flowers-poc-001/samples/comparison_000040.png)
- [Step 80 comparison](runs/flowers-poc-001/samples/comparison_000080.png)
- [Step 120 comparison](runs/flowers-poc-001/samples/comparison_000120.png)
- [Step 120 generation GIF](runs/flowers-poc-001/samples/generation_000120.gif)
- [Loss plot](runs/flowers-poc-001/samples/loss.png)
- [Per-run journal](runs/flowers-poc-001/journal.md)

Qualitative read: after 120 steps, reconstructions are denoised but soft. Pure-noise generation no longer stays random; it trends toward flower-like color fields with petal-ish light blobs and green/dark background structure. This is a useful proof of concept, not yet a high-quality generator.

Next experiments:

- Train longer now that the full Modal image and HF cache are warm.
- Compare `--readout-mode dedicated` against RGB-channel readout.
- Push `--alpha-max` lower or train with more pure-noise batches if generation matters more than reconstruction.
- Try 96 px images after the 64 px dynamics look stable.

## 2026-05-14 - Depth + Fixed Validation

Code changes:

- Added `--nca-depth`, default `2`, preserving the original two-layer update MLP.
- Depth now controls the number of learnable 1x1 layers in the per-cell update network.
- Added fixed validation batches with frozen clean images, alpha levels, RGB noise, and hidden-state initialization.
- Validation logs `val_mse` plus per-alpha-bin metrics such as `val_mse_bin_00`.
- Validation panels are saved as `samples/validation_*.png`.
- Modal now supports `--gpu A10G|H100` and `--background` for long jobs.

Local smoke:

```bash
PYTHONPATH=src python -m nca_gen.train --dataset fake --steps 3 --batch-size 2 --image-size 24 --num-workers 0 --unroll-min 2 --unroll-max 3 --state-channels 12 --nca-hidden 32 --nca-depth 4 --sample-every 2 --checkpoint-every 2 --sample-items 2 --gif-steps 4 --gif-frames 3 --run-name depth-val-smoke --run-root runs --device cpu --val-items 6 --val-every 2 --val-chunk-size 3 --val-alpha-bins 3
```

Remote smoke:

```bash
modal run modal_app.py --steps 1 --image-size 24 --batch-size 2 --run-name modal-depth-val-smoke --state-channels 12 --nca-hidden 32 --nca-depth 3 --unroll-min 1 --unroll-max 1 --sample-every 1 --checkpoint-every 1 --extra-args "--dataset fake --num-workers 0 --gif-steps 2 --gif-frames 2 --sample-items 2 --val-items 4 --val-every 1 --val-chunk-size 2"
```

## 2026-05-14 - Scaled 64px Run

Submitted as a detached H100 Modal call:

- App: https://modal.com/apps/johnowhitaker/main/ap-9i18TDAyTRK2lF1AuYU4aW
- Function call: https://modal.com/id/fc-01KRKQ5HXHH4W004KJSWR6W1FW
- Run name: `flowers-scaled-64px-depth4-001`

Command:

```bash
modal run --detach modal_app.py --background --gpu H100 --steps 5000 --image-size 64 --batch-size 32 --run-name flowers-scaled-64px-depth4-001 --state-channels 64 --nca-hidden 256 --nca-depth 4 --unroll-min 64 --unroll-max 192 --sample-every 250 --checkpoint-every 500 --readout-mode dedicated --alpha-min 0.0 --alpha-max 0.6 --extra-args "--lr 1e-3 --log-every 25 --sample-items 8 --gif-steps 256 --gif-frames 24 --val-items 128 --val-split test --val-every 100 --val-unroll 192 --val-chunk-size 32 --val-alpha-bins 8"
```

Initial logged metrics at step 1:

- Training MSE: `0.09299`
- Fixed validation MSE: `0.05284`
- Validation unroll: `192`
- Validation samples: `128`

Completed and downloaded locally to `runs/flowers-scaled-64px-depth4-001`.

Final metrics at step 5000:

- Training MSE: `0.01139`
- Fixed validation MSE: `0.01345`
- Best fixed validation MSE: `0.01190` at step 3600
- Validation unroll: `192`
- Validation samples: `128`

Final validation by alpha bin:

- Alpha `0.059`: MSE `0.04671`
- Alpha `0.185`: MSE `0.02069`
- Alpha `0.311`: MSE `0.01122`
- Alpha `0.437`: MSE `0.00754`
- Alpha `0.563`: MSE `0.00580`
- Alpha `0.689`: MSE `0.00331`
- Alpha `0.815`: MSE `0.00412`
- Alpha `0.941`: MSE `0.00819`

Artifacts:

- [Step 5000 comparison](runs/flowers-scaled-64px-depth4-001/samples/comparison_005000.png)
- [Step 5000 fixed validation](runs/flowers-scaled-64px-depth4-001/samples/validation_005000.png)
- [Step 5000 generation GIF](runs/flowers-scaled-64px-depth4-001/samples/generation_005000.gif)
- [Loss plot](runs/flowers-scaled-64px-depth4-001/samples/loss.png)
- Checkpoint: `runs/flowers-scaled-64px-depth4-001/checkpoints/latest.pt`

Read: the larger model gets a stronger denoising/reconstruction signal than the small POC,
especially when the input keeps moderate image signal. Pure-noise generation still collapses
toward soft flower-colored priors rather than sharp samples, which is useful evidence that
we need sharper losses, richer sampling/training curricula, or a better generative objective.

## 2026-05-14 - Square-Erase Inpainting Augmentation

Code changes:

- Added `--erase-prob`, default `0.0`.
- Added `--erase-size`, default `10`.
- When selected, a random `erase_size x erase_size` square in the seeded RGB image is replaced with fresh uniform noise.
- Fixed validation now also freezes square locations and square noise values.
- Added `--val-erase-prob`, defaulting to `--erase-prob`, so validation can be inpainting-focused without changing the training distribution.
- Validation sample panels now display evenly spaced fixed-validation examples rather than only the lowest-alpha examples.
- Added masked validation metrics: `val_erase_mse` for erased pixels and `val_context_mse` for non-erased pixels.

Local smoke:

```bash
PYTHONPATH=src python -m nca_gen.train --dataset fake --steps 2 --batch-size 2 --image-size 24 --num-workers 0 --unroll-min 1 --unroll-max 2 --state-channels 12 --nca-hidden 32 --nca-depth 3 --erase-prob 1.0 --erase-size 10 --sample-every 1 --checkpoint-every 1 --sample-items 2 --gif-steps 2 --gif-frames 2 --run-name erase-smoke --run-root runs --device cpu --val-items 4 --val-every 1 --val-chunk-size 2 --val-erase-prob 1.0
```

### Flowers Inpaint POC 001

Training used a 25% erase rate. Validation used 100% erase rate over the full alpha sweep.

```bash
modal run modal_app.py --gpu A10G --steps 240 --image-size 64 --batch-size 16 --run-name flowers-inpaint-poc-001 --unroll-min 32 --unroll-max 64 --sample-every 40 --checkpoint-every 80 --erase-prob 0.25 --erase-size 10 --extra-args "--log-every 10 --sample-items 8 --gif-steps 128 --gif-frames 16 --val-items 128 --val-split test --val-every 40 --val-unroll 64 --val-chunk-size 32 --val-alpha-bins 8 --val-erase-prob 1.0"
```

Artifacts:

- [Step 240 comparison](runs/flowers-inpaint-poc-001/samples/comparison_000240.png)
- [Step 240 validation](runs/flowers-inpaint-poc-001/samples/validation_000240.png)
- [Step 240 generation GIF](runs/flowers-inpaint-poc-001/samples/generation_000240.gif)

Metrics:

- Best training MSE: `0.02494` at step 240.
- Best fixed validation MSE: `0.03290` at step 80.
- Final fixed validation MSE: `0.03830`.

Note: the validation panel was less useful visually because the displayed examples came from low-alpha rows in the alpha sweep.

### Flowers Inpaint POC 002

Same training setup, but validation alpha was fixed to `1.0`, so the panel is a direct inpainting demo: clean image, clean image plus 10px noisy square, reconstruction.

```bash
modal run modal_app.py --gpu A10G --steps 240 --image-size 64 --batch-size 16 --run-name flowers-inpaint-poc-002 --unroll-min 32 --unroll-max 64 --sample-every 40 --checkpoint-every 80 --erase-prob 0.25 --erase-size 10 --extra-args "--log-every 10 --sample-items 8 --gif-steps 128 --gif-frames 16 --val-items 128 --val-split test --val-every 40 --val-unroll 64 --val-chunk-size 32 --val-alpha-min 1.0 --val-alpha-max 1.0 --val-alpha-bins 1 --val-erase-prob 1.0"
```

Artifacts:

- [Step 240 comparison](runs/flowers-inpaint-poc-002/samples/comparison_000240.png)
- [Step 240 inpainting validation](runs/flowers-inpaint-poc-002/samples/validation_000240.png)
- [Step 240 generation GIF](runs/flowers-inpaint-poc-002/samples/generation_000240.gif)

Metrics:

- Best training MSE: `0.02494` at step 240.
- Best alpha-1 inpainting validation MSE: `0.00438` at step 1.
- Final alpha-1 inpainting validation MSE: `0.05648`.

Qualitative read: at this short scale, the NCA smooths the noisy square into surrounding color/texture but does not yet recover crisp local details. The panel is promising as a demo scaffold, but we likely want a longer run or a higher erase probability/curriculum to make the behavior more intentional.

### Flowers Inpaint POC 003

Same as POC 002, but after adding masked validation metrics.

```bash
modal run modal_app.py --gpu A10G --steps 240 --image-size 64 --batch-size 16 --run-name flowers-inpaint-poc-003 --unroll-min 32 --unroll-max 64 --sample-every 40 --checkpoint-every 80 --erase-prob 0.25 --erase-size 10 --extra-args "--log-every 10 --sample-items 8 --gif-steps 128 --gif-frames 16 --val-items 128 --val-split test --val-every 40 --val-unroll 64 --val-chunk-size 32 --val-alpha-min 1.0 --val-alpha-max 1.0 --val-alpha-bins 1 --val-erase-prob 1.0"
```

Artifacts:

- [Step 240 comparison](runs/flowers-inpaint-poc-003/samples/comparison_000240.png)
- [Step 240 inpainting validation](runs/flowers-inpaint-poc-003/samples/validation_000240.png)
- [Step 240 generation GIF](runs/flowers-inpaint-poc-003/samples/generation_000240.gif)
- [Loss plot](runs/flowers-inpaint-poc-003/samples/loss.png)

Metrics:

- Best training MSE: `0.02494` at step 240.
- Best erased-region validation MSE: `0.05468` at step 160.
- Final erased-region validation MSE: `0.05741`.
- Final context validation MSE: `0.05645`.

Read: the model is not yet preserving known context during alpha-1 inpainting; it turns the whole image into a blurry learned flower prior. The next better experiment is probably a masked loss that weights known pixels and erased pixels separately, or a curriculum with alpha closer to 1.0 plus erase probability near 1.0 for a while.

## 2026-05-14 - Interactive Viewer

Added a Flask viewer in `viewer/` for probing trained checkpoints interactively.

Features:

- Load and reload a checkpoint path without restarting the server.
- Load random dataset images.
- Apply configurable alpha noise.
- Click or drag on the seed canvas to erase square patches to fresh noise.
- Step the NCA manually or play it with speed and steps-per-tick controls.
- Scale 64px images up with nearest-neighbor rendering for crisp interaction.
- Inspect any NCA state channel as a normalized grayscale image while the model runs.

Run:

```bash
python viewer/app.py --checkpoint runs/flowers-inpaint-10min-001/checkpoints/latest.pt --dataset nkirschi/oxford-flowers --split test --port 5050
```

Local smoke used the fake dataset because the current local environment did not have `datasets` installed:

```bash
python viewer/app.py --checkpoint runs/flowers-inpaint-10min-001/checkpoints/latest.pt --dataset fake --device cpu --port 5051
```

Smoke-tested endpoints:

- `POST /api/random_image`
- `POST /api/noise`
- `POST /api/erase`
- `POST /api/step`
- `GET /api/channel/<index>`

## 2026-05-14 - Flowers Inpaint 10 Minute Background Run

Submitted a smaller inpainting-focused A10G run intended to produce a more useful viewer checkpoint quickly.

- App: https://modal.com/apps/johnowhitaker/main/ap-IDaZqHPiJK8xpPDZWJZFWT
- Function call: https://modal.com/id/fc-01KRKRB3JE90DBCPPNB890DX9F
- Run name: `flowers-inpaint-10min-001`

Command:

```bash
modal run --detach modal_app.py --background --gpu A10G --steps 5000 --image-size 64 --batch-size 16 --run-name flowers-inpaint-10min-001 --unroll-min 32 --unroll-max 64 --sample-every 250 --checkpoint-every 500 --erase-prob 0.5 --erase-size 10 --extra-args "--lr 2e-3 --log-every 25 --sample-items 8 --gif-steps 128 --gif-frames 16 --val-items 128 --val-split test --val-every 250 --val-unroll 64 --val-chunk-size 32 --val-alpha-min 1.0 --val-alpha-max 1.0 --val-alpha-bins 1 --val-erase-prob 1.0"
```

Completed and downloaded locally to `runs/flowers-inpaint-10min-001`.

Final metrics at step 5000:

- Fixed alpha-1 erase validation MSE: `0.01215`.
- Erased-region validation MSE: `0.04094`.
- Context validation MSE: `0.01143`.
- Final training MSE: `0.01845`.

Artifacts:

- [Step 5000 comparison](runs/flowers-inpaint-10min-001/samples/comparison_005000.png)
- [Step 5000 inpainting validation](runs/flowers-inpaint-10min-001/samples/validation_005000.png)
- [Step 5000 generation GIF](runs/flowers-inpaint-10min-001/samples/generation_005000.gif)
- [Loss plot](runs/flowers-inpaint-10min-001/samples/loss.png)
- Checkpoint: `runs/flowers-inpaint-10min-001/checkpoints/latest.pt`

## 2026-05-14 - Deeper Quick 64px Run

Submitted a shorter H100 run to test model depth rather than more training time.

- App: https://modal.com/apps/johnowhitaker/main/ap-YEGZZOdF0QNbjMLaf80khm
- Function call: https://modal.com/id/fc-01KRKTNGB2XAF16PF3Q0GQJFTA
- Run name: `flowers-deep8-64px-quick-001`

Command:

```bash
modal run --detach modal_app.py --background --gpu H100 --steps 1500 --image-size 64 --batch-size 24 --run-name flowers-deep8-64px-quick-001 --state-channels 64 --nca-hidden 256 --nca-depth 8 --unroll-min 48 --unroll-max 144 --sample-every 300 --checkpoint-every 300 --readout-mode dedicated --alpha-min 0.0 --alpha-max 0.6 --extra-args "--lr 8e-4 --log-every 25 --sample-items 8 --sample-recon-steps 144 --gif-steps 192 --gif-frames 20 --val-items 128 --val-split test --val-every 150 --val-unroll 144 --val-chunk-size 32 --val-alpha-bins 8"
```

Setup relative to `flowers-scaled-64px-depth4-001`:

- Update MLP depth increased from `4` to `8`.
- State channels and hidden width held at `64` and `256`.
- Batch size reduced from `32` to `24`.
- Unroll range reduced from `64-192` to `48-144`.
- Steps reduced from `5000` to `1500`.
- Validation cadence reduced from every `100` steps to every `150` steps.

Completed and downloaded locally to `runs/flowers-deep8-64px-quick-001`.

Final metrics at step 1500:

- Training MSE: `0.02048`
- Fixed validation MSE: `0.02004`
- Best fixed validation MSE: `0.02004` at step 1500
- Validation unroll: `144`
- Validation samples: `128`

Final validation by alpha bin:

- Alpha `0.059`: MSE `0.06420`
- Alpha `0.185`: MSE `0.02641`
- Alpha `0.311`: MSE `0.01512`
- Alpha `0.437`: MSE `0.01099`
- Alpha `0.563`: MSE `0.00942`
- Alpha `0.689`: MSE `0.00714`
- Alpha `0.815`: MSE `0.01006`
- Alpha `0.941`: MSE `0.01698`

Artifacts:

- [Step 1500 comparison](runs/flowers-deep8-64px-quick-001/samples/comparison_001500.png)
- [Step 1500 fixed validation](runs/flowers-deep8-64px-quick-001/samples/validation_001500.png)
- [Step 1500 generated panel](runs/flowers-deep8-64px-quick-001/samples/generated_001500.png)
- [Step 1500 generation GIF](runs/flowers-deep8-64px-quick-001/samples/generation_001500.gif)
- [Loss plot](runs/flowers-deep8-64px-quick-001/samples/loss.png)
- Checkpoint: `runs/flowers-deep8-64px-quick-001/checkpoints/latest.pt`

Read: deeper is not obviously better here. It adds more high-frequency texture and green
background structure to pure-noise generations, but not more coherent flower shapes. It also
underperforms the depth-4 scaled run on fixed validation (`0.02004` vs depth-4 final
`0.01345`, best `0.01190`). This suggests depth alone is not the next lever; the bigger gain
likely needs objective/curriculum changes, e.g. masked/perceptual losses, explicit stability
losses across longer rollouts, or a training path that more directly teaches pure-noise
generation.
