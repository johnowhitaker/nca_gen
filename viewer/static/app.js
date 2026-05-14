const els = {
  checkpointPath: document.getElementById("checkpointPath"),
  loadCheckpoint: document.getElementById("loadCheckpoint"),
  randomImage: document.getElementById("randomImage"),
  modelInfo: document.getElementById("modelInfo"),
  alpha: document.getElementById("alpha"),
  alphaValue: document.getElementById("alphaValue"),
  applyNoise: document.getElementById("applyNoise"),
  eraseSize: document.getElementById("eraseSize"),
  eraseSizeValue: document.getElementById("eraseSizeValue"),
  stepsPerTick: document.getElementById("stepsPerTick"),
  stepsValue: document.getElementById("stepsValue"),
  fps: document.getElementById("fps"),
  fpsValue: document.getElementById("fpsValue"),
  singleStep: document.getElementById("singleStep"),
  playPause: document.getElementById("playPause"),
  reset: document.getElementById("reset"),
  stepCount: document.getElementById("stepCount"),
  scale: document.getElementById("scale"),
  scaleValue: document.getElementById("scaleValue"),
  nearest: document.getElementById("nearest"),
  channel: document.getElementById("channel"),
  channelValue: document.getElementById("channelValue"),
  refreshChannel: document.getElementById("refreshChannel"),
  channelInfo: document.getElementById("channelInfo"),
  error: document.getElementById("error"),
  cleanCanvas: document.getElementById("cleanCanvas"),
  seedCanvas: document.getElementById("seedCanvas"),
  outputCanvas: document.getElementById("outputCanvas"),
  channelCanvas: document.getElementById("channelCanvas"),
};

let imageSize = 64;
let playing = false;
let stepping = false;
let erasing = false;

function setError(message) {
  els.error.textContent = message || "";
}

async function api(path, body = null) {
  const options = body
    ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }
    : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok || data.error) {
    throw new Error(data.error || `Request failed: ${path}`);
  }
  return data;
}

function drawDataUrl(canvas, dataUrl) {
  const ctx = canvas.getContext("2d");
  if (!dataUrl) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const image = new Image();
    image.onload = () => {
      canvas.width = image.width;
      canvas.height = image.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0);
      resolve();
    };
    image.src = dataUrl;
  });
}

async function render(data) {
  imageSize = data.image_size || imageSize;
  if (data.checkpoint) {
    els.checkpointPath.value = data.checkpoint;
  }
  els.stepCount.textContent = data.step || 0;
  if (data.model) {
    const maxChannel = Math.max(0, Number(data.model.state_channels) - 1);
    els.channel.max = String(maxChannel);
    if (Number(els.channel.value) > maxChannel) {
      els.channel.value = String(maxChannel);
    }
    els.channelValue.textContent = els.channel.value;
    els.modelInfo.innerHTML = [
      `Device: ${data.device}`,
      `Dataset: ${data.dataset} / ${data.split}`,
      `State: ${data.model.state_channels}`,
      `Hidden: ${data.model.hidden_channels}`,
      `Depth: ${data.model.nca_depth}`,
      `Readout: ${data.model.readout_mode}`,
      `Coords: ${data.model.use_coords}`,
    ].join("<br />");
  }
  await Promise.all([
    drawDataUrl(els.cleanCanvas, data.clean),
    drawDataUrl(els.seedCanvas, data.seed),
    drawDataUrl(els.outputCanvas, data.output),
  ]);
  await refreshStateChannel(false);
  applyScale();
}

function applyScale() {
  const scale = Number(els.scale.value);
  els.scaleValue.textContent = scale;
  for (const canvas of [els.cleanCanvas, els.seedCanvas, els.outputCanvas, els.channelCanvas]) {
    canvas.style.width = `${imageSize * scale}px`;
    canvas.style.height = `${imageSize * scale}px`;
    canvas.classList.toggle("smooth", !els.nearest.checked);
  }
}

async function refreshStateChannel(reportErrors = true) {
  try {
    const index = Number(els.channel.value);
    const data = await api(`/api/channel/${index}`);
    await drawDataUrl(els.channelCanvas, data.image);
    els.channelValue.textContent = data.index;
    els.channelInfo.textContent = `min ${data.min.toFixed(4)} / max ${data.max.toFixed(4)}`;
  } catch (error) {
    if (reportErrors) setError(error.message);
  }
}

async function checkedRun(fn) {
  try {
    setError("");
    const data = await fn();
    await render(data);
  } catch (error) {
    setError(error.message);
  }
}

async function doStep() {
  if (stepping) return;
  stepping = true;
  try {
    const steps = Number(els.stepsPerTick.value);
    const data = await api("/api/step", { steps });
    await render(data);
  } catch (error) {
    setError(error.message);
    playing = false;
    els.playPause.textContent = "Play";
  } finally {
    stepping = false;
  }
}

function playLoop() {
  if (!playing) return;
  doStep().finally(() => {
    const fps = Number(els.fps.value);
    window.setTimeout(playLoop, Math.max(1, 1000 / fps));
  });
}

function canvasPoint(event) {
  const rect = els.seedCanvas.getBoundingClientRect();
  return {
    x: Math.floor(((event.clientX - rect.left) / rect.width) * imageSize),
    y: Math.floor(((event.clientY - rect.top) / rect.height) * imageSize),
  };
}

async function eraseAt(event) {
  const point = canvasPoint(event);
  await checkedRun(() =>
    api("/api/erase", {
      x: point.x,
      y: point.y,
      size: Number(els.eraseSize.value),
    })
  );
}

els.loadCheckpoint.addEventListener("click", () => {
  checkedRun(() => api("/api/checkpoint", { path: els.checkpointPath.value }));
});

els.randomImage.addEventListener("click", () => {
  checkedRun(() => api("/api/random_image", {}));
});

els.alpha.addEventListener("input", () => {
  els.alphaValue.textContent = Number(els.alpha.value).toFixed(2);
});

els.applyNoise.addEventListener("click", () => {
  checkedRun(() => api("/api/noise", { alpha: Number(els.alpha.value) }));
});

els.eraseSize.addEventListener("input", () => {
  els.eraseSizeValue.textContent = els.eraseSize.value;
});

els.stepsPerTick.addEventListener("input", () => {
  els.stepsValue.textContent = els.stepsPerTick.value;
});

els.fps.addEventListener("input", () => {
  els.fpsValue.textContent = els.fps.value;
});

els.singleStep.addEventListener("click", () => {
  doStep();
});

els.playPause.addEventListener("click", () => {
  playing = !playing;
  els.playPause.textContent = playing ? "Pause" : "Play";
  if (playing) playLoop();
});

els.reset.addEventListener("click", () => {
  checkedRun(() => api("/api/reset", {}));
});

els.scale.addEventListener("input", applyScale);
els.nearest.addEventListener("change", applyScale);

els.channel.addEventListener("input", () => {
  els.channelValue.textContent = els.channel.value;
  refreshStateChannel();
});

els.refreshChannel.addEventListener("click", () => {
  refreshStateChannel();
});

els.seedCanvas.addEventListener("pointerdown", (event) => {
  erasing = true;
  els.seedCanvas.setPointerCapture(event.pointerId);
  eraseAt(event);
});

els.seedCanvas.addEventListener("pointermove", (event) => {
  if (erasing) eraseAt(event);
});

els.seedCanvas.addEventListener("pointerup", (event) => {
  erasing = false;
  els.seedCanvas.releasePointerCapture(event.pointerId);
});

checkedRun(async () => {
  const status = await api("/api/status");
  if (!status.clean) {
    return api("/api/random_image", {});
  }
  return status;
});
