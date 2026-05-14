# NCA Viewer

Interactive Flask app for poking at trained NCA checkpoints.

Run from the repo root:

```bash
python viewer/app.py --checkpoint runs/flowers-inpaint-10min-001/checkpoints/latest.pt --dataset nkirschi/oxford-flowers --split test --port 5050
```

If you do not have `datasets` installed locally, install the project first:

```bash
python -m pip install -e .
```

Open:

```text
http://127.0.0.1:5050
```

Controls:

- Reload a checkpoint by changing the checkpoint path and pressing **Load**.
- Load a random image from the configured dataset.
- Set alpha and apply noise.
- Click or drag on the seed canvas to replace square patches with pure noise.
- Run the NCA one step at a time or press play.
- Increase scale and keep nearest-neighbor rendering on for crisp 64px interaction.
- Scrub through NCA state channels to inspect hidden activations while the model runs.
