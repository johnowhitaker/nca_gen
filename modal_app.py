from __future__ import annotations

import shlex

import modal


APP_NAME = "nca-image-gen"
REMOTE_ROOT = "/root/nca_gen"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "datasets>=2.19",
        "huggingface-hub>=0.23",
        "imageio>=2.34",
        "matplotlib>=3.8",
        "pillow>=10.0",
        "torch>=2.3",
        "torchvision>=0.18",
        "tqdm>=4.66",
    )
    .add_local_dir("src", f"{REMOTE_ROOT}/src", copy=True)
    .add_local_file("pyproject.toml", f"{REMOTE_ROOT}/pyproject.toml", copy=True)
    .add_local_file("README.md", f"{REMOTE_ROOT}/README.md", copy=True)
)

runs_volume = modal.Volume.from_name("nca-gen-runs", create_if_missing=True)
cache_volume = modal.Volume.from_name("nca-gen-cache", create_if_missing=True)


def _run_train(train_args: list[str]) -> str:
    import os
    import sys

    os.chdir(REMOTE_ROOT)
    sys.path.insert(0, f"{REMOTE_ROOT}/src")

    from nca_gen.train import main

    main(train_args)
    runs_volume.commit()
    cache_volume.commit()
    return "done"


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=32768,
    timeout=60 * 60 * 6,
    volumes={"/runs": runs_volume, "/cache": cache_volume},
)
def train_remote_a10g(train_args: list[str]) -> str:
    return _run_train(train_args)


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=60 * 60 * 12,
    volumes={"/runs": runs_volume, "/cache": cache_volume},
)
def train_remote_h100(train_args: list[str]) -> str:
    return _run_train(train_args)


@app.local_entrypoint()
def train(
    steps: int = 300,
    image_size: int = 64,
    batch_size: int = 16,
    run_name: str = "",
    state_channels: int = 16,
    nca_hidden: int = 96,
    nca_depth: int = 2,
    unroll_min: int = 32,
    unroll_max: int = 96,
    alpha_min: float = 0.0,
    alpha_max: float = 0.75,
    erase_prob: float = 0.0,
    erase_size: int = 10,
    sample_every: int = 50,
    checkpoint_every: int = 100,
    readout_mode: str = "rgb",
    use_coords: bool = True,
    gpu: str = "A10G",
    background: bool = False,
    extra_args: str = "",
) -> None:
    args = [
        "--run-root",
        "/runs",
        "--hf-cache-dir",
        "/cache/huggingface",
        "--steps",
        str(steps),
        "--image-size",
        str(image_size),
        "--batch-size",
        str(batch_size),
        "--state-channels",
        str(state_channels),
        "--nca-hidden",
        str(nca_hidden),
        "--nca-depth",
        str(nca_depth),
        "--unroll-min",
        str(unroll_min),
        "--unroll-max",
        str(unroll_max),
        "--alpha-min",
        str(alpha_min),
        "--alpha-max",
        str(alpha_max),
        "--erase-prob",
        str(erase_prob),
        "--erase-size",
        str(erase_size),
        "--sample-every",
        str(sample_every),
        "--checkpoint-every",
        str(checkpoint_every),
        "--readout-mode",
        readout_mode,
        "--num-workers",
        "4",
    ]
    if run_name:
        args.extend(["--run-name", run_name])
    args.append("--use-coords" if use_coords else "--no-use-coords")
    if extra_args:
        args.extend(shlex.split(extra_args))

    gpu_key = gpu.lower()
    if gpu_key == "a10g":
        fn = train_remote_a10g
    elif gpu_key == "h100":
        fn = train_remote_h100
    else:
        raise ValueError("gpu must be one of: A10G, H100")

    if background:
        call = fn.spawn(args)
        print(f"spawned {gpu.upper()} training call: {call.object_id}")
        print(call.get_dashboard_url())
    else:
        fn.remote(args)
