const MEDIAPIPE_VERSION = "0.10.18";
const MEDIAPIPE_ESM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/+esm`;
const MEDIAPIPE_WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const MODEL_ASSET_PATH = "/assets/hand_landmarker.task";

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);
const BONE_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
];

const KEY_FLASH_MS = 240;

const els = {
  cameraSelect: document.getElementById("cameraSelect"),
  toggleCamera: document.getElementById("toggleCamera"),
  calibrateBtn: document.getElementById("calibrateBtn"),
  flipHBtn: document.getElementById("flipHBtn"),
  flipVBtn: document.getElementById("flipVBtn"),
  sensitivitySlider: document.getElementById("sensitivitySlider"),
  sensitivityValue: document.getElementById("sensitivityValue"),
  statusFps: document.getElementById("statusFps"),
  statusHands: document.getElementById("statusHands"),
  statusState: document.getElementById("statusState"),
  errorBanner: document.getElementById("errorBanner"),
  video: document.getElementById("cameraVideo"),
  sourceCanvas: document.getElementById("sourceCanvas"),
  canvas: document.getElementById("overlayCanvas"),
  countdownOverlay: document.getElementById("countdownOverlay"),
  typedText: document.getElementById("typedText"),
  copyBtn: document.getElementById("copyBtn"),
  backspaceBtn: document.getElementById("backspaceBtn"),
  clearBtn: document.getElementById("clearBtn"),
};

const ctx = els.canvas.getContext("2d");
const sourceCtx = els.sourceCanvas.getContext("2d");

const WS_RECONNECT_MS = 1500;
const NATIVE_PREFIX = "native:";

const state = {
  running: false,
  flipH: false,
  flipV: false,
  userPickedCamera: false,
  autoSwitchedToDeskView: false,
  stream: null,
  nativeWs: null,
  nativeMode: false,
  nativeFrameBusy: false,
  nativeHasFrame: false,
  nativeIntentionalClose: false,
  lastDetectTs: 0,
  landmarker: null,
  ws: null,
  reconnectTimer: null,
  rafId: null,
  lastVideoTime: -1,
  lastHands: [],
  overlay: null,
  keyFlashes: new Map(),
  fpsFrames: 0,
  fpsStart: performance.now(),
  calibrating: false,
  calibrationTimer: null,
  appState: "idle",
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

function setStatusState(label) {
  state.appState = label;
  els.statusState.textContent = label;
}

function updateHandsReadout(count) {
  els.statusHands.textContent = `${count} ${count === 1 ? "hand" : "hands"}`;
}

function getAspectRatio() {
  if (els.canvas.width > 0 && els.canvas.height > 0) {
    return els.canvas.width / els.canvas.height;
  }
  return 16.0 / 9.0;
}

function getActiveDeviceId(stream) {
  if (!stream) {
    return "";
  }
  const track = stream.getVideoTracks()[0];
  if (!track || typeof track.getSettings !== "function") {
    return "";
  }
  return track.getSettings().deviceId || "";
}

function transformPoint(pt) {
  return {
    x: state.flipH ? 1.0 - pt.x : pt.x,
    y: state.flipV ? 1.0 - pt.y : pt.y,
    z: pt.z ?? 0.0,
  };
}

function transformHand(hand) {
  return hand.map(transformPoint);
}

function transformWorldPoint(pt) {
  return {
    x: state.flipH ? -pt.x : pt.x,
    y: state.flipV ? -pt.y : pt.y,
    z: pt.z ?? 0.0,
  };
}

function transformWorldHand(hand) {
  return hand.map(transformWorldPoint);
}

function swapHandednessLabel(label) {
  if (!state.flipH) {
    return label;
  }
  if (/left/i.test(label)) {
    return "Right";
  }
  if (/right/i.test(label)) {
    return "Left";
  }
  return label;
}

function connectWebSocket() {
  if (state.reconnectTimer !== null) {
    window.clearTimeout(state.reconnectTimer);
    state.reconnectTimer = null;
  }
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${window.location.host}/ws`;
  const ws = new WebSocket(url);

  ws.addEventListener("open", () => {
    if (state.reconnectTimer !== null) {
      window.clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
    setStatusState(state.running ? "running" : "ready");
    if (state.running) {
      sendWs({ type: "config", config: { aspect_ratio: getAspectRatio() } });
    }
  });

  ws.addEventListener("message", (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }

    if (msg.type === "state") {
      if (msg.overlay) {
        state.overlay = msg.overlay;
      }
      if (typeof msg.text === "string") {
        els.typedText.value = msg.text;
      }
      if (msg.config && typeof msg.config.sensitivity === "number") {
        els.sensitivitySlider.value = String(msg.config.sensitivity);
        els.sensitivityValue.textContent = msg.config.sensitivity.toFixed(2);
      }
      if (!state.running) {
        drawFrame();
      }
      return;
    }

    if (msg.type === "update") {
      if (typeof msg.text === "string") {
        els.typedText.value = msg.text;
      }
      if (Array.isArray(msg.taps)) {
        const now = performance.now();
        for (const tap of msg.taps) {
          state.keyFlashes.set(tap.token, now + KEY_FLASH_MS);
        }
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
      setStatusState("reconnecting");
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
    if (!resp.ok) {
      return [];
    }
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
    if (!cam || typeof cam.id !== "string" || !cam.id) {
      continue;
    }
    const value = `${NATIVE_PREFIX}${cam.id}`;
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = `${cam.name || cam.id} (macOS Native)`;
    els.cameraSelect.appendChild(opt);
    availableValues.add(value);
    if (!preferredNativeId) {
      preferredNativeId = value;
    }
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
  if (state.landmarker) {
    return state.landmarker;
  }

  setStatusState("loading model");
  // Pre-check local same-origin asset so offline download errors surface clearly.
  const assetResp = await fetch(MODEL_ASSET_PATH, { method: "GET" });
  if (!assetResp.ok) {
    let detail = `HTTP ${assetResp.status}`;
    try {
      const errJson = await assetResp.json();
      if (errJson.error) {
        detail = errJson.error;
      }
    } catch {
      // Ignore non-JSON body.
    }
    throw new Error(`Model unavailable: ${detail}`);
  }

  const vision = await import(MEDIAPIPE_ESM_URL);
  const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

  const baseOptions = {
    modelAssetPath: MODEL_ASSET_PATH,
    delegate: "GPU",
  };

  try {
    state.landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions,
      numHands: 2,
      runningMode: "VIDEO",
    });
  } catch (gpuErr) {
    console.warn("GPU delegate unavailable, falling back to CPU:", gpuErr);
    state.landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: MODEL_ASSET_PATH,
        delegate: "CPU",
      },
      numHands: 2,
      runningMode: "VIDEO",
    });
  }

  return state.landmarker;
}

function processDetectionResult(result, now) {
  const rawHands = result.landmarks || [];
  const transformedHands = rawHands.map(transformHand);
  const transformedWorld = (result.worldLandmarks || []).map(transformWorldHand);
  const handedness = (result.handedness || []).map((cats) =>
    swapHandednessLabel((cats && cats[0] && cats[0].categoryName) || "")
  );

  state.lastHands = transformedHands;
  updateHandsReadout(transformedHands.length);

  sendWs({
    type: "frame",
    timestamp_ms: now,
    hands: transformedHands,
    world_landmarks: transformedWorld,
    handedness,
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
  if (!state.running || state.nativeWs !== ws || state.nativeFrameBusy) {
    return;
  }
  state.nativeFrameBusy = true;
  let bitmap = null;
  try {
    bitmap = await createImageBitmap(blob);
    if (!state.running || state.nativeWs !== ws) {
      return;
    }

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
    if (bitmap) {
      bitmap.close();
    }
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
  setStatusState("connecting");

  const ws = new WebSocket(url);
  ws.binaryType = "blob";

  ws.addEventListener("open", () => {
    if (state.nativeWs !== ws) {
      return;
    }
    setStatusState("running");
    if (!state.ws) {
      connectWebSocket();
    } else {
      sendWs({ type: "config", config: { aspect_ratio: getAspectRatio() } });
    }
  });

  ws.addEventListener("message", (event) => {
    if (state.nativeWs !== ws) {
      return;
    }
    if (event.data instanceof Blob) {
      handleNativeFrame(event.data, ws);
      return;
    }
    if (typeof event.data === "string") {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "error" && msg.error) {
          setError(msg.error);
          setStatusState("error");
        }
      } catch {
        // Ignore malformed control payload.
      }
    }
  });

  ws.addEventListener("error", () => {
    if (state.nativeWs === ws && !state.nativeIntentionalClose) {
      setError("Native Desk View camera WebSocket error.");
      setStatusState("error");
    }
  });

  ws.addEventListener("close", (event) => {
    if (state.nativeWs !== ws) {
      return;
    }
    state.nativeWs = null;
    const unexpected = !state.nativeIntentionalClose && state.running;
    if (unexpected) {
      if (!els.errorBanner.textContent) {
        setError(
          `Native Desk View camera stream closed unexpectedly (code ${event.code}).`
        );
      }
      stopCamera();
      setStatusState("error");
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
    setStatusState("error");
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
    setStatusState("error");
    return;
  }

  const activeDeviceId = getActiveDeviceId(stream);
  const { preferredDeskViewId } = await listCameras(activeDeviceId);

  // After first permission grant, switch once to "Desk View" if user did not pick a camera.
  if (
    !state.userPickedCamera &&
    !state.autoSwitchedToDeskView &&
    preferredDeskViewId &&
    preferredDeskViewId !== activeDeviceId
  ) {
    state.autoSwitchedToDeskView = true;
    for (const track of stream.getTracks()) {
      track.stop();
    }
    els.cameraSelect.value = preferredDeskViewId;
    await startCamera();
    return;
  }

  state.stream = stream;
  els.video.srcObject = stream;
  await els.video.play();

  const width = els.video.videoWidth || 1280;
  const height = els.video.videoHeight || 720;
  els.canvas.width = width;
  els.canvas.height = height;

  state.running = true;
  state.lastVideoTime = -1;
  state.fpsFrames = 0;
  state.fpsStart = performance.now();
  els.toggleCamera.textContent = "Stop";
  setStatusState("running");

  if (!state.ws) {
    connectWebSocket();
  } else {
    sendWs({ type: "config", config: { aspect_ratio: getAspectRatio() } });
  }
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
    for (const track of state.stream.getTracks()) {
      track.stop();
    }
    state.stream = null;
  }
  els.video.srcObject = null;
  els.toggleCamera.textContent = "Start";
  state.lastHands = [];
  updateHandsReadout(0);
  els.statusFps.textContent = "0 FPS";
  setStatusState("idle");
  drawFrame();
}

function drawKeyboardOverlay(w, h, now) {
  if (!state.overlay || !Array.isArray(state.overlay.keys)) {
    return;
  }

  if (Array.isArray(state.overlay.bounds) && state.overlay.bounds.length === 4) {
    ctx.beginPath();
    state.overlay.bounds.forEach(([nx, ny], i) => {
      const px = nx * w;
      const py = ny * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(15, 19, 28, 0.24)";
    ctx.fill();
    ctx.strokeStyle = state.overlay.calibrated
      ? "rgba(79, 140, 255, 0.65)"
      : "rgba(255, 255, 255, 0.35)";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const fontSize = Math.max(12, Math.round((state.overlay.pitch || 0.09) * h * 0.3));
  ctx.font = `600 ${fontSize}px ui-monospace, "SF Mono", Menlo, monospace`;

  for (const key of state.overlay.keys) {
    const flashUntil = state.keyFlashes.get(key.token) || 0;
    const isFlashing = flashUntil > now;

    ctx.beginPath();
    key.polygon.forEach(([nx, ny], i) => {
      const px = nx * w;
      const py = ny * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();

    if (isFlashing) {
      ctx.fillStyle = "rgba(79, 140, 255, 0.72)";
      ctx.strokeStyle = "rgba(220, 236, 255, 0.95)";
      ctx.lineWidth = 2.5;
    } else {
      ctx.fillStyle =
        key.token === "f" || key.token === "j"
          ? "rgba(79, 140, 255, 0.20)"
          : "rgba(20, 26, 36, 0.36)";
      ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
      ctx.lineWidth = 1.25;
    }
    ctx.fill();
    ctx.stroke();

    const [cx, cy] = key.center;
    ctx.fillStyle = isFlashing ? "#ffffff" : "rgba(240, 245, 255, 0.88)";
    ctx.fillText(key.label, cx * w, cy * h);
  }

  for (const [token, until] of state.keyFlashes.entries()) {
    if (until <= now) {
      state.keyFlashes.delete(token);
    }
  }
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
      ctx.arc(pt.x * w, pt.y * h, isTip ? 6 : 3, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? "#4f8cff" : "rgba(235, 244, 255, 0.8)";
      ctx.fill();
      if (isTip) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    });
  }
}

function drawFrame() {
  const w = els.canvas.width;
  const h = els.canvas.height;
  const now = performance.now();

  ctx.clearRect(0, 0, w, h);

  const source =
    state.running && state.nativeMode && state.nativeHasFrame
      ? els.sourceCanvas
      : state.running && !state.nativeMode && els.video.readyState >= 2
        ? els.video
        : null;

  if (source) {
    ctx.save();
    ctx.translate(state.flipH ? w : 0, state.flipV ? h : 0);
    ctx.scale(state.flipH ? -1 : 1, state.flipV ? -1 : 1);
    ctx.drawImage(source, 0, 0, w, h);
    ctx.restore();
  } else {
    ctx.fillStyle = "#0b0e14";
    ctx.fillRect(0, 0, w, h);
  }

  drawKeyboardOverlay(w, h, now);
  drawHands(w, h);
}

function loop() {
  if (!state.running || state.nativeMode) {
    return;
  }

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

function startCalibrationCountdown() {
  if (state.calibrating) {
    return;
  }
  if (!state.running) {
    setError("Start the camera before calibrating F & J.");
    return;
  }
  setError("");
  state.calibrating = true;
  let remaining = 3;
  els.countdownOverlay.hidden = false;
  els.countdownOverlay.textContent = `Hold F & J… ${remaining}`;

  state.calibrationTimer = window.setInterval(() => {
    remaining -= 1;
    if (remaining > 0) {
      els.countdownOverlay.textContent = `Hold F & J… ${remaining}`;
      return;
    }

    window.clearInterval(state.calibrationTimer);
    state.calibrationTimer = null;
    els.countdownOverlay.hidden = true;
    state.calibrating = false;

    if (state.lastHands.length < 2) {
      setError("Calibration needs both index fingertips (F & J) visible.");
      return;
    }

    const tips = state.lastHands
      .slice(0, 2)
      .map((hand) => hand[8])
      .filter((pt) => pt && Number.isFinite(pt.x) && Number.isFinite(pt.y))
      .sort((a, b) => a.x - b.x);

    if (tips.length < 2) {
      setError("Calibration could not read both index fingertips.");
      return;
    }

    sendWs({
      type: "calibrate",
      f_xy: [tips[0].x, tips[0].y],
      j_xy: [tips[1].x, tips[1].y],
      aspect_ratio: getAspectRatio(),
    });
  }, 1000);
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

  els.calibrateBtn.addEventListener("click", startCalibrationCountdown);

  els.flipHBtn.addEventListener("click", () => {
    state.flipH = !state.flipH;
    els.flipHBtn.setAttribute("aria-pressed", String(state.flipH));
    sendWs({ type: "reset" });
    drawFrame();
  });

  els.flipVBtn.addEventListener("click", () => {
    state.flipV = !state.flipV;
    els.flipVBtn.setAttribute("aria-pressed", String(state.flipV));
    sendWs({ type: "reset" });
    drawFrame();
  });

  els.sensitivitySlider.addEventListener("input", () => {
    const val = Number(els.sensitivitySlider.value);
    els.sensitivityValue.textContent = val.toFixed(2);
    sendWs({ type: "config", config: { sensitivity: val } });
  });

  els.copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(els.typedText.value);
    } catch (err) {
      setError(`Copy failed: ${err.message || err}`);
    }
  });

  els.backspaceBtn.addEventListener("click", () => {
    sendWs({ type: "backspace" });
  });

  els.clearBtn.addEventListener("click", () => {
    sendWs({ type: "clear" });
  });

  if (navigator.mediaDevices && typeof navigator.mediaDevices.addEventListener === "function") {
    navigator.mediaDevices.addEventListener("devicechange", () => {
      listCameras(state.nativeMode ? els.cameraSelect.value : getActiveDeviceId(state.stream)).catch(
        () => {}
      );
    });
  }
}

bindEvents();
connectWebSocket();
listCameras().catch(() => {});
drawFrame();
