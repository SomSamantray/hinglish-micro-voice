/**
 * Zero-dependency Node / Browser ESM SDK for Hinglish Micro Voice.
 * Provides commit-ready Hinglish micro-span buffering, barge-in rollback tracking,
 * and 8 kHz G.711 mu-law framing alongside WASM/native module loading.
 */

const OPEN_SPAN_TAIL = /(?:₹|Rs\.?|INR|\+91|\d[\d,./-]*|[A-Za-z\u0900-\u097F]+-)$/i;
const SENTENCE_END = /(?<!\bRs)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)[.!?।]\s*$/i;
const HOMOGRAPHS = new Set(["main", "to", "is", "us", "hum"]);

export class StreamingMicroSpanChunker {
  constructor(lookaheadWords = 1) {
    this.lookaheadWords = Math.max(1, Math.min(2, lookaheadWords));
    this.buffer = "";
    this.offset = 0;
  }

  reset() {
    this.buffer = "";
    this.offset = 0;
  }

  push(chunk) {
    if (!chunk) return [];
    this.buffer += chunk;
    return this._drain(false);
  }

  flush() {
    return this._drain(true);
  }

  _drain(force) {
    if (!this.buffer) return [];
    if (force || SENTENCE_END.test(this.buffer)) {
      return [this._emit(this.buffer.length)];
    }
    const boundaries = [];
    const re = /\S+\s+/g;
    let m;
    while ((m = re.exec(this.buffer)) !== null) {
      boundaries.push(m.index + m[0].length);
    }
    if (boundaries.length <= this.lookaheadWords) return [];

    const words = this.buffer.slice(0, boundaries[boundaries.length - 1]).trim().split(/\s+/);
    const firstClean = words[0].toLowerCase().replace(/[,;:]/g, "");
    if (HOMOGRAPHS.has(firstClean) && words.length < this.lookaheadWords + 1) return [];

    const commitIdx = boundaries.length - this.lookaheadWords - 1;
    const endIdx = boundaries[commitIdx];
    const candidate = this.buffer.slice(0, endIdx).trimEnd();
    if (OPEN_SPAN_TAIL.test(candidate)) return [];
    return [this._emit(endIdx)];
  }

  _emit(endIdx) {
    const rawText = this.buffer.slice(0, endIdx);
    const charStart = this.offset;
    const charEnd = charStart + rawText.length;
    this.buffer = this.buffer.slice(endIdx);
    this.offset = charEnd;
    return { rawText, charStart, charEnd };
  }
}

export class BargeInPlaybackTracker {
  constructor() {
    this.spans = [];
  }

  recordChunk(sampleStart, sampleEnd, charStart, charEnd) {
    this.spans.push({ sampleStart, sampleEnd, charStart, charEnd });
  }

  resolvePlayedCursor(playedSampleOffset) {
    let last = { charStart: 0, charEnd: 0 };
    for (const entry of this.spans) {
      if (playedSampleOffset >= entry.sampleStart && playedSampleOffset <= entry.sampleEnd) {
        return { charStart: entry.charStart, charEnd: entry.charEnd };
      }
      if (playedSampleOffset > entry.sampleEnd) {
        last = { charStart: entry.charStart, charEnd: entry.charEnd };
      }
    }
    return last;
  }
}

export function encodeMulaw8k(pcm24k) {
  const outLen = Math.floor(pcm24k.length / 3);
  const out = new Uint8Array(outLen);
  const mu = 255.0;
  const logMu = Math.log1p(mu);
  for (let i = 0; i < outLen; i++) {
    const avg = (pcm24k[3 * i] + pcm24k[3 * i + 1] + pcm24k[3 * i + 2]) / 3.0;
    const clamped = Math.max(-1.0, Math.min(1.0, avg));
    const sign = clamped < 0 ? -1.0 : 1.0;
    const companded = (sign * Math.log1p(mu * Math.abs(clamped))) / logMu;
    out[i] = Math.max(0, Math.min(255, Math.round((companded + 1.0) * 127.5)));
  }
  return out;
}

if (typeof process !== "undefined" && process.argv.includes("--self-test")) {
  const chunker = new StreamingMicroSpanChunker(1);
  if (chunker.push("₹").length !== 0) throw new Error("Committed mid-currency");
  if (chunker.push("1,50,000").length !== 0) throw new Error("Committed open number");
  const committed = [...chunker.push(" hai "), ...chunker.flush()];
  if (committed.map((c) => c.rawText).join("") !== "₹1,50,000 hai ") {
    throw new Error("Stream concatenation mismatch");
  }

  const tracker = new BargeInPlaybackTracker();
  tracker.recordChunk(0, 2400, 0, 5);
  tracker.recordChunk(2400, 9600, 6, 15); // raw ₹1,50,000 span
  tracker.recordChunk(9600, 14400, 16, 20);
  const heard = tracker.resolvePlayedCursor(5000);
  if (heard.charStart !== 6 || heard.charEnd !== 15) {
    throw new Error(`Unexpected rollback span: ${JSON.stringify(heard)}`);
  }

  const pcm = new Float32Array(2400);
  for (let i = 0; i < pcm.length; i++) pcm[i] = 0.3 * Math.sin((2 * Math.PI * 180 * i) / 24000);
  const mulaw = encodeMulaw8k(pcm);
  if (mulaw.length !== 800) throw new Error(`Expected 800 mu-law bytes, got ${mulaw.length}`);
  console.log("Node/Web SDK self-test passed.");
}
