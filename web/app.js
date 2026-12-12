/* SWAR — Hinglish Micro-Voice Acoustic Console Client */

const state = {
  engineMode: "auto",
  activeCartridge: "ananya_care",
  cartridges: [],
  audioCtx: null,
  currentSource: null,
  playStartTime: 0,
  totalSamples24k: 0,
  durationSec: 0,
  envelope: [],
  spans: [],
  cutRatio: null,
  isPlaying: false,
  rafId: null,
  v2vOrigB64: null,
  v2vMorphB64: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("visible");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("visible"), 3200);
}

function getAudioCtx() {
  if (!state.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    state.audioCtx = new Ctx();
  }
  if (state.audioCtx.state === "suspended") {
    state.audioCtx.resume();
  }
  return state.audioCtx;
}

function base64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return buf.buffer;
}

async function playWavBase64(b64, { trackPlayback = false } = {}) {
  const ctx = getAudioCtx();
  stopPlayback(false);
  const arrayBuf = base64ToArrayBuffer(b64);
  const audioBuf = await ctx.decodeAudioData(arrayBuf.slice(0));
  const src = ctx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(ctx.destination);
  state.currentSource = src;
  state.playStartTime = ctx.currentTime;
  state.durationSec = audioBuf.duration;

  if (trackPlayback) {
    state.isPlaying = true;
    state.cutRatio = null;
    $("interruptBtn").disabled = false;
    $("playLed").className = "led-indicator active";
    animateScope();
  }

  src.onended = () => {
    if (state.currentSource === src) {
      state.currentSource = null;
      if (trackPlayback && state.isPlaying) {
        state.isPlaying = false;
        $("interruptBtn").disabled = true;
        $("playLed").className = "led-indicator";
        $("scopeStatus").textContent = "Playback complete";
        drawScope(1.0);
        highlightSpanAtSample(state.totalSamples24k);
      }
    }
  };
  src.start();
  return audioBuf;
}

function stopPlayback(resetUi = true) {
  if (state.currentSource) {
    try {
      state.currentSource.onended = null;
      state.currentSource.stop();
    } catch (_) {}
    state.currentSource = null;
  }
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (resetUi) {
    state.isPlaying = false;
    $("interruptBtn").disabled = true;
  }
}

function currentPlayedSample24k() {
  if (!state.audioCtx || !state.isPlaying || state.durationSec <= 0) {
    return Math.floor(state.totalSamples24k * 0.45);
  }
  const elapsed = Math.max(0, state.audioCtx.currentTime - state.playStartTime);
  const frac = Math.min(0.98, elapsed / Math.max(state.durationSec, 0.01));
  return Math.floor(frac * state.totalSamples24k);
}

/* OSCILLOSCOPE RENDERING */
function drawScope(progressRatio = 0) {
  const canvas = $("oscilloscope");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const mid = h / 2;

  ctx.clearRect(0, 0, w, h);

  // Baseline axis
  ctx.strokeStyle = "rgba(244, 239, 226, 0.14)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  const env = state.envelope.length ? state.envelope : new Array(120).fill(0.03);
  const stepX = w / env.length;

  // Draw harmonic envelope bars
  for (let i = 0; i < env.length; i++) {
    const x = i * stepX + stepX * 0.5;
    const ratio = i / env.length;
    const amp = Math.max(3, env[i] * (h * 0.42));

    let color = "rgba(74, 214, 184, 0.34)";
    if (state.cutRatio !== null && ratio >= state.cutRatio) {
      color = "rgba(230, 100, 53, 0.25)";
    } else if (ratio <= progressRatio) {
      color = "#4AD6B8";
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, stepX * 0.48);
    ctx.beginPath();
    ctx.moveTo(x, mid - amp);
    ctx.lineTo(x, mid + amp);
    ctx.stroke();
  }

  // Draw glowing sine trace along top peaks
  ctx.strokeStyle = "rgba(221, 163, 60, 0.72)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < env.length; i++) {
    const x = i * stepX + stepX * 0.5;
    const y = mid - env[i] * (h * 0.38) * Math.sin(i * 0.55 + progressRatio * 8);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Splice zone if interrupted
  if (state.cutRatio !== null) {
    const cutX = state.cutRatio * w;
    ctx.fillStyle = "rgba(230, 100, 53, 0.2)";
    ctx.fillRect(cutX, 0, 26, h);
    ctx.strokeStyle = "#E66435";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cutX, 0);
    ctx.lineTo(cutX, h);
    ctx.stroke();
  }

  // Brass playhead
  const headX = Math.max(2, Math.min(w - 2, progressRatio * w));
  ctx.strokeStyle = "#DDA33C";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(headX, 0);
  ctx.lineTo(headX, h);
  ctx.stroke();
}

function animateScope() {
  if (!state.isPlaying) return;
  const elapsed = Math.max(0, state.audioCtx.currentTime - state.playStartTime);
  const frac = Math.min(1.0, elapsed / Math.max(state.durationSec, 0.01));
  const samplePos = Math.floor(frac * state.totalSamples24k);
  $("cursorReadout").textContent = `SAMPLE ${samplePos} / ${state.totalSamples24k}`;
  drawScope(frac);
  highlightSpanAtSample(samplePos);
  state.rafId = requestAnimationFrame(animateScope);
}

function highlightSpanAtSample(samplePos) {
  const chips = document.querySelectorAll(".span-chip");
  chips.forEach((chip, i) => {
    const sp = state.spans[i];
    if (!sp) return;
    const active = samplePos >= sp.sample_start && samplePos <= sp.sample_end;
    chip.classList.toggle("active", active);
  });
}

function drawTimbreRadar(radarValues) {
  const canvas = $("timbreRadar");
  const ctx = canvas.getContext("2d");
  const cx = canvas.width / 2;
  const cy = canvas.height / 2;
  const maxR = cx - 8;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Concentric brass rings
  ctx.strokeStyle = "rgba(221, 163, 60, 0.25)";
  ctx.lineWidth = 1;
  for (const frac of [0.35, 0.7, 1.0]) {
    ctx.beginPath();
    ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2);
    ctx.stroke();
  }

  const vals = radarValues && radarValues.length ? radarValues : new Array(16).fill(0.4);
  ctx.beginPath();
  vals.forEach((v, idx) => {
    const angle = (idx / vals.length) * Math.PI * 2 - Math.PI / 2;
    const r = maxR * Math.max(0.15, Math.min(1.0, v));
    const x = cx + Math.cos(angle) * r;
    const y = cy + Math.sin(angle) * r;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.fillStyle = "rgba(74, 214, 184, 0.24)";
  ctx.fill();
  ctx.strokeStyle = "#4AD6B8";
  ctx.lineWidth = 1.6;
  ctx.stroke();
}

function drawV2VWaveforms(inEnv, outEnv) {
  const canvas = $("v2vCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const drawTrace = (arr, color, yCenter, scale) => {
    if (!arr || !arr.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    const step = w / arr.length;
    for (let i = 0; i < arr.length; i++) {
      const x = i * step + step * 0.5;
      const amp = Math.max(2, arr[i] * scale);
      ctx.beginPath();
      ctx.moveTo(x, yCenter - amp);
      ctx.lineTo(x, yCenter + amp);
      ctx.stroke();
    }
  };
  drawTrace(inEnv, "rgba(221, 163, 60, 0.72)", h * 0.3, h * 0.24);
  drawTrace(outEnv, "#4AD6B8", h * 0.72, h * 0.24);
}

/* RENDERING UI */
function renderCartridges() {
  const grid = $("cartridgeGrid");
  grid.innerHTML = "";
  state.cartridges.forEach((c) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cartridge-card" + (c.id === state.activeCartridge ? " selected" : "") + (c.is_cloned ? " cloned" : "");
    btn.setAttribute("role", "radio");
    btn.setAttribute("aria-checked", String(c.id === state.activeCartridge));
    btn.innerHTML = `
      <span class="cart-title">${c.label}</span>
      <span class="cart-role">${c.role}</span>
      <span class="cart-meta">${c.bytes} B · ${c.is_cloned ? "WM ON" : "CORE"}</span>
    `;
    btn.addEventListener("click", () => selectCartridge(c.id));
    grid.appendChild(btn);
  });
  updateInspector();
}

function selectCartridge(id) {
  state.activeCartridge = id;
  $("v2vTargetLabel").textContent = `TARGET: ${id}`;
  renderCartridges();
}

function updateInspector() {
  const c = state.cartridges.find((item) => item.id === state.activeCartridge);
  if (!c) return;
  $("inspBytes").textContent = `BYTES: ${c.bytes} B`;
  $("inspCrc").textContent = `FNV-1A: ${c.checksum.slice(0, 10)}`;
  $("inspMode").textContent = c.is_cloned ? `CLONED · WM #${c.watermark_key}` : "MODE: BUILT-IN";
  drawTimbreRadar(c.radar);
}

function renderSpanRibbon(spans) {
  const el = $("spanRibbon");
  el.innerHTML = "";
  spans.forEach((sp) => {
    const chip = document.createElement("span");
    chip.className = "span-chip";
    chip.innerHTML = `<span class="word">${escapeHtml(sp.raw_token)}</span><span class="ipa">${escapeHtml(sp.phonemes.join(" "))}</span>`;
    el.appendChild(chip);
  });
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

/* API CALLS */
async function loadStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  state.cartridges = data.cartridges || [];
  state.activeCartridge = data.active_cartridge || "ananya_care";

  const kb = (data.runtime_binary_bytes / 1024).toFixed(1);
  $("runtimeSizeVal").textContent = `${kb} KB`;
  $("v2vTargetLabel").textContent = `TARGET: ${state.activeCartridge}`;

  const lamp = $("weightsLamp");
  if (data.trained_loaded) {
    lamp.classList.add("trained");
    const gpu = data.training_summary?.gpu_name || "Colab GPU";
    const s1 = data.training_summary?.stages?.stage1;
    const s2 = data.training_summary?.stages?.stage2;
    const s3 = data.training_summary?.stages?.stage3;
    const ex = data.training_summary?.exports || {};
    $("weightsLabel").textContent = `Colab Trained (${gpu})`;
    const parts = [];
    if (s1) parts.push(`S1 step ${s1.step} (loss ${Number(s1.loss).toFixed(2)})`);
    if (s2) parts.push(`S2 loss ${Number(s2.loss).toFixed(2)}`);
    if (s3) parts.push(`S3 loss ${Number(s3.loss).toFixed(2)}`);
    const links = [
      ex.stage1_core ? `<a href="/api/artifacts/stage1_core.hmv" style="color:var(--teal-harmonic)">stage1_core.hmv (${ex.stage1_core.mb} MB)</a>` : "",
      ex.stage2_cloner ? `<a href="/api/artifacts/stage2_cloner.hmv" style="color:var(--teal-harmonic)">stage2_cloner.hmv (${ex.stage2_cloner.mb} MB)</a>` : "",
      ex.stage3_v2v ? `<a href="/api/artifacts/stage3_v2v.hmv" style="color:var(--teal-harmonic)">stage3_v2v.hmv (${ex.stage3_v2v.mb} MB)</a>` : "",
    ].filter(Boolean).join(" · ");
    $("footerTrainingInfo").innerHTML = `${escapeHtml(gpu)} · ${escapeHtml(parts.join(" | "))}${links ? " · Download: " + links : ""}`;
  } else {
    lamp.classList.remove("trained");
    $("weightsLabel").textContent = "Native C++17 Live Core";
    $("footerTrainingInfo").textContent = "Running C++17 SIMD core · Drop Colab weights in artifacts/trained/ to switch to Neural";
  }

  renderCartridges();

  // Render backchannel pads
  const pads = $("backchannelPads");
  pads.innerHTML = "";
  (data.backchannels || []).forEach((bc) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pad-btn";
    btn.innerHTML = `<span class="pad-name">${bc.label}</span><span class="pad-hint">${bc.hint}</span>`;
    btn.addEventListener("click", () => triggerBackchannel(bc.id, bc.label));
    pads.appendChild(btn);
  });
}

async function synthesizeAndPlay() {
  const text = $("ttsInput").value.trim();
  if (!text) {
    showToast("Type a Hinglish sentence first.");
    return;
  }
  const format = $("outputFormat").value;
  $("speakBtn").disabled = true;
  $("scopeStatus").textContent = "Streaming Hinglish micro-spans…";

  try {
    const res = await fetch("/api/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        persona: state.activeCartridge,
        engine: state.engineMode,
        format,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Synthesis failed");

    state.envelope = data.envelope || [];
    state.spans = data.spans || [];
    state.totalSamples24k = data.total_samples_24k || 0;
    state.cutRatio = null;

    $("ttfaVal").textContent = `${data.ttfa_ms} ms`;
    $("rtfVal").textContent = String(data.rtf);
    $("formatReadout").textContent = format === "mulaw8k" ? "8 kHz μ-law" : format === "pcm16k" ? "16 kHz PCM" : "24 kHz PCM";
    $("scopeStatus").textContent = `Playing via ${data.engine_used.toUpperCase()} (${data.duration_ms} ms)`;

    const wm = $("watermarkBadge");
    if (data.watermark?.active) {
      wm.textContent = `WATERMARK: 24k ${data.watermark.pcm24k_verified ? "OK" : "FAIL"} · 8k μ-law ${data.watermark.mulaw8k_verified ? "OK" : "FAIL"}`;
      wm.classList.toggle("verified", Boolean(data.watermark.pcm24k_verified && data.watermark.mulaw8k_verified));
    } else {
      wm.textContent = "WATERMARK: BUILT-IN PERSONA";
      wm.classList.remove("verified");
    }

    renderSpanRibbon(state.spans);
    $("rollbackReadout").innerHTML = `Playing <strong>${state.spans.length}</strong> micro-spans. Hit <strong>Interrupt</strong> or press <kbd>Space</kbd> mid-word to test barge-in yield.`;
    await playWavBase64(data.wav_b64, { trackPlayback: true });
  } catch (err) {
    showToast(err.message);
    $("scopeStatus").textContent = "Error during synthesis";
  } finally {
    $("speakBtn").disabled = false;
  }
}

async function triggerInterrupt(explicitSample = null) {
  if (!state.totalSamples24k) return;
  const played = explicitSample !== null ? explicitSample : currentPlayedSample24k();
  const ratio = Math.min(0.99, Math.max(0.02, played / Math.max(1, state.totalSamples24k)));
  stopPlayback(true);
  state.cutRatio = ratio;
  $("playLed").className = "led-indicator interrupted";

  const res = await fetch("/api/interrupt", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ played_sample_offset: played, duration_ms: 90 }),
  });
  const data = await res.json();
  drawScope(ratio);

  document.querySelectorAll(".span-chip").forEach((chip, i) => {
    const sp = state.spans[i];
    if (sp) chip.classList.toggle("cut", sp.char_start >= data.last_heard_char_end);
  });

  $("scopeStatus").textContent = `Barge-in yield (${data.yield_duration_ms} ms) at sample ${played}`;
  $("rollbackReadout").innerHTML = `
    <span class="heard-text">${escapeHtml(data.heard_text)}</span>
    <span class="cut-marker">YIELD @ char ${data.last_heard_char_end}</span>
    <span class="unspoken-text">${escapeHtml(data.unspoken_text)}</span>
  `;
  if (data.wav_b64) {
    await playWavBase64(data.wav_b64, { trackPlayback: false });
  }
}

async function triggerBackchannel(cueId, label) {
  const res = await fetch("/api/backchannel", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cue: cueId, persona: state.activeCartridge }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Backchannel error");
    return;
  }
  $("backchannelLatency").textContent = `"${label}" · ${data.latency_ms} ms`;
  state.envelope = data.envelope || [];
  drawScope(1.0);
  await playWavBase64(data.wav_b64, { trackPlayback: false });
}

/* WAV RECORDING HELPER (PCM16 mono for Mic Enroll & Live V2V) */
async function recordMicWavBase64(durationMs) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const ctx = getAudioCtx();
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  proc.onaudioprocess = (ev) => {
    chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
  };
  src.connect(proc);
  proc.connect(ctx.destination);

  await new Promise((resolve) => setTimeout(resolve, durationMs));
  proc.disconnect();
  src.disconnect();
  stream.getTracks().forEach((t) => t.stop());

  const totalLen = chunks.reduce((a, c) => a + c.length, 0);
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.length;
  }
  return encodeFloat32ToWavBase64(merged, ctx.sampleRate);
}

function encodeFloat32ToWavBase64(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let idx = 44;
  for (let i = 0; i < samples.length; i++, idx += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

async function enrollCartridge({ wavB64 = null, useDemo = false }) {
  const name = $("cloneName").value.trim() || "custom_voice";
  const consent = $("consentCheck").checked;
  $("enrollStatus").textContent = "Compiling .vdna…";
  const res = await fetch("/api/enroll", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      speaker_consent_verified: consent,
      wav_b64: wavB64,
      use_demo_sample: useDemo,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    $("enrollStatus").textContent = data.code || "Rejected";
    showToast(data.error || "Enrollment rejected");
    return;
  }
  $("enrollStatus").textContent = `Compiled in ${data.compile_ms} ms · SNR ${data.quality.snr_db} dB`;
  await loadStatus();
  selectCartridge(data.cartridge.id);
  showToast(`Mounted Voice-DNA cartridge "${data.cartridge.label}" (${data.cartridge.bytes} B)`);
}

async function runV2V({ wavB64 = null, useDemo = false }) {
  const denoise = Number($("denoiseSlider").value) / 100.0;
  $("v2vLatencyVal").textContent = "MORPHING…";
  const res = await fetch("/api/v2v", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      wav_b64: wavB64,
      target_persona: state.activeCartridge,
      denoise_strength: denoise,
      use_demo_input: useDemo,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "V2V morph failed");
    return;
  }
  state.v2vOrigB64 = data.input_wav_b64;
  state.v2vMorphB64 = data.output_wav_b64;
  $("v2vLatencyVal").textContent = `FRAME: ${data.frame_latency_ms} ms (${data.engine_used.toUpperCase()})`;
  $("v2vPlayOrigBtn").disabled = false;
  $("v2vPlayMorphedBtn").disabled = false;
  drawV2VWaveforms(data.input_envelope, data.output_envelope);
  await playWavBase64(data.output_wav_b64, { trackPlayback: false });
  showToast(`Stage 3 morphed caller voice -> ${data.target_persona}`);
}

/* EVENT BINDINGS */
function bindEvents() {
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.engineMode = btn.dataset.engine;
    });
  });

  document.querySelectorAll(".preset-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("ttsInput").value = btn.dataset.text;
    });
  });

  $("speakBtn").addEventListener("click", synthesizeAndPlay);
  $("interruptBtn").addEventListener("click", () => triggerInterrupt());

  // Click oscilloscope directly to trigger barge-in at that exact sample offset
  $("oscilloscope").addEventListener("click", (ev) => {
    if (!state.totalSamples24k) return;
    const rect = ev.target.getBoundingClientRect();
    const ratio = Math.max(0.02, Math.min(0.98, (ev.clientX - rect.left) / rect.width));
    triggerInterrupt(Math.floor(ratio * state.totalSamples24k));
  });

  // Spacebar interrupts when playing (outside text inputs)
  window.addEventListener("keydown", (ev) => {
    if (ev.code === "Space" && state.isPlaying && !["TEXTAREA", "INPUT"].includes(document.activeElement.tagName)) {
      ev.preventDefault();
      triggerInterrupt();
    }
  });

  $("demoEnrollBtn").addEventListener("click", () => enrollCartridge({ useDemo: true }));

  $("recordEnrollBtn").addEventListener("click", async () => {
    try {
      $("recordEnrollBtn").disabled = true;
      $("recordEnrollBtn").textContent = "Recording 3.5s…";
      const wavB64 = await recordMicWavBase64(3600);
      await enrollCartridge({ wavB64, useDemo: false });
    } catch (err) {
      showToast("Microphone unavailable — try Compile Demo Voice or Upload WAV.");
    } finally {
      $("recordEnrollBtn").disabled = false;
      $("recordEnrollBtn").textContent = "Record 3.5s Mic";
    }
  });

  $("uploadEnrollInput").addEventListener("change", async (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    const arr = new Uint8Array(await file.arrayBuffer());
    let bin = "";
    for (let i = 0; i < arr.length; i++) bin += String.fromCharCode(arr[i]);
    await enrollCartridge({ wavB64: btoa(bin), useDemo: false });
    ev.target.value = "";
  });

  $("denoiseSlider").addEventListener("input", (ev) => {
    $("denoiseVal").textContent = `${ev.target.value}%`;
  });

  $("v2vDemoBtn").addEventListener("click", () => runV2V({ useDemo: true }));

  $("v2vRecordBtn").addEventListener("click", async () => {
    try {
      $("v2vRecordBtn").disabled = true;
      $("v2vRecordBtn").textContent = "Recording 2.5s…";
      const wavB64 = await recordMicWavBase64(2500);
      await runV2V({ wavB64, useDemo: false });
    } catch (_) {
      showToast("Microphone unavailable — click Morph Noisy Demo Caller instead.");
    } finally {
      $("v2vRecordBtn").disabled = false;
      $("v2vRecordBtn").textContent = "Record Mic (2.5s)";
    }
  });

  $("v2vPlayOrigBtn").addEventListener("click", () => state.v2vOrigB64 && playWavBase64(state.v2vOrigB64));
  $("v2vPlayMorphedBtn").addEventListener("click", () => state.v2vMorphB64 && playWavBase64(state.v2vMorphB64));

  $("reloadWeightsBtn").addEventListener("click", async () => {
    const res = await fetch("/api/reload-weights", { method: "POST" });
    const info = await res.json();
    await loadStatus();
    showToast(info.trained_loaded ? "Reloaded Colab-trained neural weights!" : "No trained weights in artifacts/trained/ yet.");
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  drawScope(0);
  drawTimbreRadar([]);
  await loadStatus();
});
