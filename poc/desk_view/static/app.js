const MEDIAPIPE_VERSION = "0.10.18";
const MEDIAPIPE_ESM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/+esm`;
const MEDIAPIPE_WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const MODEL_ASSET_PATH = "/assets/hand_landmarker.task";

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);
const BONE_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const PULSE_MS = 520;
const WS_RECONNECT_MS = 1500;
const NATIVE_PREFIX = "native:";

const els = {
  cameraSelect: document.getElementById("cameraSelect"),
  toggleCamera: document.getElementById("toggleCamera"),
  flipHBtn: document.getElementById("flipHBtn"),
  flipVBtn: document.getElementById("flipVBtn"),
  tapThresholdSlider: document.getElementById("tapThresholdSlider"),
  tapThresholdValue: document.getElementById("tapThresholdValue"),
  statusFps: document.getElementById("statusFps"),
  statusHands: document.getElementById("statusHands"),
  statusFinger: document.getElementById("statusFinger"),
  statusLatency: document.getElementById("statusLatency"),
  errorBanner: document.getElementById("errorBanner"),
  video: document.getElementById("cameraVideo"),
  sourceCanvas: document.getElementById("sourceCanvas"),
  canvas: document.getElementById("overlayCanvas"),
  composeText: document.getElementById("composeText"),
  candidateChips: document.getElementById("candidateChips"),
  commitBtn: document.getElementById("commitBtn"),
  committedText: document.getElementById("committedText"),
  copyBtn: document.getElementById("copyBtn"),
  backspaceBtn: document.getElementById("backspaceBtn"),
  clearBtn: document.getElementById("clearBtn"),
};

const ctx = els.canvas.getContext("2d");
const sourceCtx = els.sourceCanvas.getContext("2d");

const state = {
  ws: null,
  reconnectTimer: null,
  stream: null,
  landmarker: null,
  running: false,
  rafId: null,
  lastVideoTime: -1,
  lastDetectTs: -1,
  fpsFrames: 0,
  fpsStart: 0,
  flipH: false,
  flipV: false,
  userPickedCamera: false,
  userAdjustedThreshold: false,
  autoSwitchedToDeskView: false,
  nativeMode: false,
  nativeWs: null,
  nativeHasFrame: false,
  nativeFrameBusy: false,
  nativeIntentionalClose: false,
  lastHands: [],
  tapPulse: null, // { label, until }
};

function setError(message) {
  if (!message) {
    els.errorBanner.hidden = true;
    els.errorBanner.textContent = "";
    return;
  }
  els.errorBanner.hidden = false;
  els.errorBanner.textContent = message;
}

function updateHandsReadout(count) {
  els.statusHands.textContent = `${count} ${count === 1 ? "hand" : "hands"}`;
}

function getAspectRatio() {
  const w = els.canvas.width || 1280;
  const h = els.canvas.height || 720;
  return w / Math.max(h, 1);
}

function getActiveDeviceId(stream) {
  if (!stream) return "";
  const tracks = stream.getVideoTracks();
  if (!tracks.length) return "";
  const settings = tracks[0].getSettings ? tracks[0].getSettings() : {};
  return settings.deviceId || "";
}

function transformPoint(pt) {
  return {
    x: state.flipH ? 1 - pt.x : pt.x,
    y: state.flipV ? 1 - pt.y : pt.y,
    z: pt.z,
  };
}

function transformHand(hand) {
  return hand.map(transformPoint);
}

function applyDecoderState(msg) {
  if (typeof msg.compose_text === "string") {
    els.composeText.textContent = msg.compose_text;
  }
  if (Array.isArray(msg.candidates)) {
    els.candidateChips.innerHTML = "";
    for (const cand of msg.candidates) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "candidate-chip mono";
      btn.textContent = cand;
      btn.addEventListener("click", () => {
        sendWs({ type: "commit", text: cand });
      });
      els.candidateChips.appendChild(btn);
    }
  }
  if (typeof msg.committed_text === "string") {
    els.committedText.value = msg.committed_text;
  } else if (typeof msg.text === "string") {
    els.committedText.value = msg.text;
  }
  if (typeof msg.last_finger === "string") {
    els.statusFinger.textContent = msg.last_finger;
  }
  if (typeof msg.latency_ms === "number") {
    els.statusLatency.textContent = `${msg.latency_ms.toFixed(1)} ms`;
  }
  if (msg.config && typeof msg.config.tap_threshold === "number") {
    els.tapThresholdSlider.value = String(msg.config.tap_threshold);
    els.tapThresholdValue.textContent = msg.config.tap_threshold.toFixed(2);
  }
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${window.location.host}/ws`);

  ws.addEventListener("open", () => {
    setError("");
    const cfg = {
      aspect_ratio: getAspectRatio(),
      mirrored: Boolean(state.flipH) !== Boolean(state.flipV),
    };
    if (state.userAdjustedThreshold) {
      cfg.tap_threshold = Number(els.tapThresholdSlider.value);
    }
    sendWs({ type: "config", config: cfg });
  });

  ws.addEventListener("message", (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }

    if (msg.type === "state") {
      applyDecoderState(msg);
      return;
    }

    if (msg.type === "update") {
      applyDecoderState(msg);
      if (Array.isArray(msg.taps) && msg.taps.length > 0) {
        const tap = msg.taps[msg.taps.length - 1];
        state.tapPulse = {
          label: tap.finger_name || "TAP",
          until: performance.now() + PULSE_MS,
        };
      }
      return;
    }

    if (msg.type === "error" && msg.error) {
      setError(msg.error);
    }
  });

  ws.addEventListener("close", () => {
    if (state.ws === ws) {
      state.ws = null;
      if (state.reconnectTimer === null) {
        state.reconnectTimer = window.setTimeout(() => {
          state.reconnectTimer = null;
          connectWebSocket();
        }, WS_RECONNECT_MS);
      }
    }
  });

  state.ws = ws;
}

function sendWs(payload) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(payload));
  }
}

async function fetchNativeCameras() {
  try {
    const resp = await fetch("/api/native-cameras", { method: "GET" });
    if (!resp.ok) return [];
    const data = await resp.json();
    return Array.isArray(data.cameras) ? data.cameras : [];
  } catch {
    return [];
  }
}

async function listCameras(activeDeviceId = "") {
  const nativeCameras = await fetchNativeCameras();
  let videoDevices = [];
  if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
    const devices = await navigator.mediaDevices.enumerateDevices();
    videoDevices = devices.filter((d) => d.kind === "videoinput");
  }

  const current = els.cameraSelect.value;
  els.cameraSelect.innerHTML = "";

  const availableValues = new Set();
  let preferredNativeId = "";
  for (const cam of nativeCameras) {
    if (!cam || typeof cam.id !== "string" || !cam.id) continue;
    const value = `${NATIVE_PREFIX}${cam.id}`;
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = `${cam.name || cam.id} (macOS Native)`;
    els.cameraSelect.appendChild(opt);
    availableValues.add(value);
    if (!preferredNativeId) preferredNativeId = value;
  }

  let preferredBrowserDeskViewId = "";
  videoDevices.forEach((device, idx) => {
    const opt = document.createElement("option");
    opt.value = device.deviceId;
    opt.textContent = device.label || `Camera ${idx + 1}`;
    els.cameraSelect.appendChild(opt);
    availableValues.add(device.deviceId);
    if (!preferredBrowserDeskViewId && /desk\s*view/i.test(opt.textContent)) {
      preferredBrowserDeskViewId = device.deviceId;
    }
  });

  if (availableValues.size === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No camera found";
    els.cameraSelect.appendChild(opt);
    return { preferredDeskViewId: "" };
  }

  const preferredDeskViewId = preferredNativeId || preferredBrowserDeskViewId;

  if (activeDeviceId && availableValues.has(activeDeviceId)) {
    els.cameraSelect.value = activeDeviceId;
  } else if (!state.userPickedCamera && preferredDeskViewId) {
    els.cameraSelect.value = preferredDeskViewId;
  } else if (current && availableValues.has(current)) {
    els.cameraSelect.value = current;
  } else if (preferredDeskViewId) {
    els.cameraSelect.value = preferredDeskViewId;
  }

  return { preferredDeskViewId };
}

async function loadLandmarker() {
  if (state.landmarker) return state.landmarker;

  const assetResp = await fetch(MODEL_ASSET_PATH, { method: "GET" });
  if (!assetResp.ok) {
    let detail = `HTTP ${assetResp.status}`;
    try {
      const errJson = await assetResp.json();
      if (errJson.error) detail = errJson.error;
    } catch {
      // Ignore non-JSON body.
    }
    throw new Error(`Model unavailable: ${detail}`);
  }

  const vision = await import(MEDIAPIPE_ESM_URL);
  const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
  const baseOptions = { modelAssetPath: MODEL_ASSET_PATH, delegate: "GPU" };

  try {
    state.landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions,
      numHands: 2,
      runningMode: "VIDEO",
    });
  } catch (gpuErr) {
    console.warn("GPU delegate unavailable, falling back to CPU:", gpuErr);
    state.landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_ASSET_PATH, delegate: "CPU" },
      numHands: 2,
      runningMode: "VIDEO",
    });
  }

  return state.landmarker;
}

function processDetectionResult(result, now) {
  const rawHands = result.landmarks || [];
  const transformedHands = rawHands.map(transformHand);

  state.lastHands = transformedHands;
  updateHandsReadout(transformedHands.length);

  sendWs({
    type: "frame",
    timestamp_ms: now,
    hands: transformedHands,
  });

  state.fpsFrames += 1;
  const elapsed = now - state.fpsStart;
  if (elapsed >= 500) {
    const fps = Math.round((state.fpsFrames * 1000) / elapsed);
    els.statusFps.textContent = `${fps} FPS`;
    state.fpsFrames = 0;
    state.fpsStart = now;
  }
}

async function handleNativeFrame(blob, ws) {
  if (!state.running || state.nativeWs !== ws || state.nativeFrameBusy) return;
  state.nativeFrameBusy = true;
  let bitmap = null;
  try {
    bitmap = await createImageBitmap(blob);
    if (!state.running || state.nativeWs !== ws) return;

    const sizeChanged =
      els.sourceCanvas.width !== bitmap.width ||
      els.sourceCanvas.height !== bitmap.height ||
      els.canvas.width !== bitmap.width ||
      els.canvas.height !== bitmap.height;

    if (sizeChanged) {
      els.sourceCanvas.width = bitmap.width;
      els.sourceCanvas.height = bitmap.height;
      els.canvas.width = bitmap.width;
      els.canvas.height = bitmap.height;
      sendWs({ type: "config", config: { aspect_ratio: getAspectRatio() } });
    }

    sourceCtx.drawImage(bitmap, 0, 0);
    state.nativeHasFrame = true;

    const detectTs = Math.max(performance.now(), state.lastDetectTs + 1);
    state.lastDetectTs = detectTs;
    const result = state.landmarker.detectForVideo(els.sourceCanvas, detectTs);
    processDetectionResult(result, detectTs);
    drawFrame();
  } catch (err) {
    if (state.running && state.nativeWs === ws) {
      setError(`Native camera frame error: ${err.message || err}`);
    }
  } finally {
    if (bitmap) bitmap.close();
    state.nativeFrameBusy = false;
  }
}

function startNativeCamera(deviceId) {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const query = deviceId ? `?device_id=${encodeURIComponent(deviceId)}` : "";
  const url = `${proto}://${window.location.host}/ws/native-camera${query}`;

  state.nativeMode = true;
  state.nativeHasFrame = false;
  state.nativeFrameBusy = false;
  state.nativeIntentionalClose = false;
  state.running = true;
  state.fpsFrames = 0;
  state.fpsStart = performance.now();
  els.toggleCamera.textContent = "Stop";

  const ws = new WebSocket(url);
  ws.binaryType = "blob";

  ws.addEventListener("open", () => {
    if (state.nativeWs !== ws) return;
    if (!state.ws) connectWebSocket();
    else sendWs({ type: "config", config: { aspect_ratio: getAspectRatio() } });
  });

  ws.addEventListener("message", (event) => {
    if (state.nativeWs !== ws) return;
    if (event.data instanceof Blob) {
      handleNativeFrame(event.data, ws);
      return;
    }
    if (typeof event.data === "string") {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "error" && msg.error) setError(msg.error);
      } catch {
        // Ignore malformed control payload.
      }
    }
  });

  ws.addEventListener("error", () => {
    if (state.nativeWs === ws && !state.nativeIntentionalClose) {
      setError("Native Desk View camera WebSocket error.");
    }
  });

  ws.addEventListener("close", (event) => {
    if (state.nativeWs !== ws) return;
    state.nativeWs = null;
    if (!state.nativeIntentionalClose && state.running) {
      if (!els.errorBanner.textContent) {
        setError(`Native Desk View camera stream closed unexpectedly (code ${event.code}).`);
      }
      stopCamera();
    }
  });

  state.nativeWs = ws;
}

async function startCamera() {
  setError("");
  try {
    await loadLandmarker();
  } catch (err) {
    setError(`Failed to load MediaPipe HandLandmarker: ${err.message || err}`);
    return;
  }

  const selectedId = els.cameraSelect.value;
  if (selectedId && selectedId.startsWith(NATIVE_PREFIX)) {
    startNativeCamera(selectedId.slice(NATIVE_PREFIX.length));
    return;
  }

  state.nativeMode = false;
  state.nativeHasFrame = false;

  const baseVideo = {
    width: { ideal: 1280 },
    height: { ideal: 720 },
    frameRate: { ideal: 60 },
  };
  const constraints = {
    audio: false,
    video: selectedId ? { ...baseVideo, deviceId: { exact: selectedId } } : baseVideo,
  };

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    setError(`Camera permission or device error: ${err.message || err}`);
    return;
  }

  const activeDeviceId = getActiveDeviceId(stream);
  const { preferredDeskViewId } = await listCameras(activeDeviceId);

  if (
    !state.userPickedCamera &&
    !state.autoSwitchedToDeskView &&
    preferredDeskViewId &&
    preferredDeskViewId !== activeDeviceId
  ) {
    state.autoSwitchedToDeskView = true;
    for (const track of stream.getTracks()) track.stop();
    els.cameraSelect.value = preferredDeskViewId;
    await startCamera();
    return;
  }

  state.stream = stream;
  els.video.srcObject = stream;
  await els.video.play();

  els.canvas.width = els.video.videoWidth || 1280;
  els.canvas.height = els.video.videoHeight || 720;

  state.running = true;
  state.lastVideoTime = -1;
  state.fpsFrames = 0;
  state.fpsStart = performance.now();
  els.toggleCamera.textContent = "Stop";

  if (!state.ws) connectWebSocket();
  else sendWs({ type: "config", config: { aspect_ratio: getAspectRatio() } });
  loop();
}

function stopCamera() {
  state.running = false;
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.nativeWs) {
    state.nativeIntentionalClose = true;
    const ws = state.nativeWs;
    state.nativeWs = null;
    ws.close();
  }
  state.nativeMode = false;
  state.nativeHasFrame = false;
  state.nativeFrameBusy = false;
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
    state.stream = null;
  }
  els.video.srcObject = null;
  els.toggleCamera.textContent = "Start";
  state.lastHands = [];
  updateHandsReadout(0);
  els.statusFps.textContent = "0 FPS";
  drawFrame();
}

function drawHands(w, h) {
  for (const hand of state.lastHands) {
    ctx.strokeStyle = "rgba(130, 215, 255, 0.72)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (const [a, b] of BONE_EDGES) {
      const pa = hand[a];
      const pb = hand[b];
      ctx.moveTo(pa.x * w, pa.y * h);
      ctx.lineTo(pb.x * w, pb.y * h);
    }
    ctx.stroke();

    hand.forEach((pt, idx) => {
      const isTip = FINGERTIP_INDICES.has(idx);
      ctx.beginPath();
      ctx.arc(pt.x * w, pt.y * h, isTip ? 5 : 2.5, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? "#4f8cff" : "rgba(235, 244, 255, 0.8)";
      ctx.fill();
    });
  }
}

function drawTapPulse(w, h, now) {
  if (!state.tapPulse || state.tapPulse.until <= now) {
    state.tapPulse = null;
    return;
  }
  const alpha = Math.max(0, (state.tapPulse.until - now) / PULSE_MS);
  ctx.save();
  ctx.font = '700 22px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillStyle = `rgba(79, 140, 255, ${0.9 * alpha})`;
  ctx.fillText(`TAP · ${state.tapPulse.label}`, w - 20, 18);
  ctx.restore();
}

function drawFrame() {
  const w = els.canvas.width;
  const h = els.canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (state.running && state.nativeMode && state.nativeHasFrame) {
    ctx.save();
    ctx.translate(state.flipH ? w : 0, state.flipV ? h : 0);
    ctx.scale(state.flipH ? -1 : 1, state.flipV ? -1 : 1);
    ctx.drawImage(els.sourceCanvas, 0, 0, w, h);
    ctx.restore();
  } else if (state.running && els.video.readyState >= 2) {
    ctx.save();
    ctx.translate(state.flipH ? w : 0, state.flipV ? h : 0);
    ctx.scale(state.flipH ? -1 : 1, state.flipV ? -1 : 1);
    ctx.drawImage(els.video, 0, 0, w, h);
    ctx.restore();
  } else {
    ctx.fillStyle = "#090b0f";
    ctx.fillRect(0, 0, w, h);
  }

  drawHands(w, h);
  drawTapPulse(w, h, performance.now());
}

function loop() {
  if (!state.running) return;
  const now = performance.now();
  if (els.video.readyState >= 2 && els.video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = els.video.currentTime;
    const detectTs = Math.max(now, state.lastDetectTs + 1);
    state.lastDetectTs = detectTs;
    const result = state.landmarker.detectForVideo(els.video, detectTs);
    processDetectionResult(result, detectTs);
  }
  drawFrame();
  state.rafId = requestAnimationFrame(loop);
}

function bindEvents() {
  els.toggleCamera.addEventListener("click", () => {
    if (state.running) stopCamera();
    else startCamera();
  });

  els.cameraSelect.addEventListener("change", () => {
    state.userPickedCamera = true;
    if (state.running) {
      stopCamera();
      startCamera();
    }
  });

  els.flipHBtn.addEventListener("click", () => {
    state.flipH = !state.flipH;
    els.flipHBtn.setAttribute("aria-pressed", String(state.flipH));
    sendWs({
      type: "config",
      config: { mirrored: Boolean(state.flipH) !== Boolean(state.flipV) },
    });
  });

  els.flipVBtn.addEventListener("click", () => {
    state.flipV = !state.flipV;
    els.flipVBtn.setAttribute("aria-pressed", String(state.flipV));
    sendWs({
      type: "config",
      config: { mirrored: Boolean(state.flipH) !== Boolean(state.flipV) },
    });
  });

  els.tapThresholdSlider.addEventListener("input", () => {
    const val = Number(els.tapThresholdSlider.value);
    state.userAdjustedThreshold = true;
    els.tapThresholdValue.textContent = val.toFixed(2);
    sendWs({ type: "config", config: { tap_threshold: val } });
  });

  els.commitBtn.addEventListener("click", () => {
    sendWs({ type: "commit" });
  });

  els.backspaceBtn.addEventListener("click", () => {
    sendWs({ type: "backspace" });
  });

  els.clearBtn.addEventListener("click", () => {
    sendWs({ type: "clear" });
  });

  els.copyBtn.addEventListener("click", async () => {
    const text = els.committedText.value;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch (err) {
      setError(`Copy failed: ${err.message || err}`);
    }
  });

  window.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.repeat && document.activeElement !== els.copyBtn) {
      sendWs({ type: "commit" });
    }
  });
}

bindEvents();
connectWebSocket();
listCameras().catch(() => {});
drawFrame();
