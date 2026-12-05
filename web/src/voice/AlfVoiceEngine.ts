/**
 * `AlfVoiceEngine` coordinates browser microphone capture with our two-stage Romanian
 * voice spotter (`Pas`, `Stop`, `Șezi`, `Culcat`, `Bravo`):
 *
 * Why two stages?
 *   A keyword classifier can only recognize a word *after* you finish saying it (~300-700 ms).
 *   Waiting silently until the end of the word makes Alf feel unresponsive. Splitting the pipeline
 *   gives two reactions at different timescales:
 *   1. Stage 1 (~25-40 ms, inside `AudioWorklet`): simple vocal-band energy check perks Alf's ears
 *      as soon as voice energy starts, before anyone knows which word is being spoken.
 *   2. Stage 2 (~120-180 ms after word end, inside `kwsWorker.ts`): a 592 KB ONNX model running on
 *      WebAssembly SIMD128 classifies the 1,000 ms Log-Mel window and triggers the command.
 *
 * Where it works (and where it does not):
 *   - Works in modern desktop and mobile browsers (Safari, Chrome, Firefox, Edge on macOS, iOS,
 *     Android, Windows) served over HTTPS or `http://localhost`.
 *   - Most of the defensive ceremony in `start()` (disposable gesture-unlock context, switching
 *     `navigator.audioSession` to `"play-and-record"`, verifying non-zero ADC samples after the
 *     permission sheet, and explicitly calling `track.stop()` to turn off the orange Dynamic Island
 *     dot) exists specifically for iOS Safari / WebKit, which aggressively suspends or mutes WebAudio
 *     around microphone permission prompts.
 *   - Does NOT work inside mobile in-app browsers (LinkedIn, WhatsApp, Instagram), which block
 *     `getUserMedia` at the WebView level, or over plain `http://192.168.x.x` LAN URLs.
 *   - Designed for a single speaker in a reasonably quiet room or yard; heavy wind, music, or
 *     overlapping voices will degrade accuracy because browser `noiseSuppression` and `autoGainControl`
 *     are intentionally disabled (`false`) so they do not clip short 250 ms commands like "Pas" or "Stop".
 */

import {
  createAlfWorkletBlobUrl,
  ProsodySummary,
  WorkletToMainMessage,
} from "./worklet/alfAudioWorklet";
import type {
  KwsClassName,
  KwsCommandName,
  MainToWorkerMessage,
  WorkerToMainMessage,
} from "./worker/kwsWorker";

export type { KwsClassName, KwsCommandName, ProsodySummary };

export interface AttentionReflexEvent {
  rms: number;
  noiseFloor: number;
  vocalRatio: number;
  repetitionCount: number;
  estimatedOnsetLatencyMs: number;
  timestampMs: number;
}

export interface VoiceCommandEvent {
  command: KwsCommandName;
  confidence: number;
  probs: Record<KwsClassName, number>;
  prosody: ProsodySummary;
  inferenceMs: number;
  timestampMs: number;
}

export interface VoiceTelemetryEvent {
  rms: number;
  peak: number;
  noiseFloor: number;
  vocalRatio: number;
  isSpeech: boolean;
  probs: Record<KwsClassName, number>;
  dspMs: number;
  ortMs: number;
  totalMs: number;
  sampleRateHz: number;
  wakeLockActive: boolean;
}

export interface AlfVoiceEngineOptions {
  modelUrl?: string;
  filterbankUrl?: string;
  wasmPaths?: string;
  commandThreshold?: number;
  unknownMaxProb?: number;
  cooldownMs?: number;
}

const ZERO_PROBS: Record<KwsClassName, number> = {
  sezi: 0,
  culcat: 0,
  pas: 0,
  stop: 0,
  bravo: 0,
  unknown: 0,
  noise: 1,
};

export function isEmbeddedInAppBrowser(): boolean {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  return (
    /LinkedInApp|WhatsApp|Instagram|FBAN|FBAV|Line\/|MicroMessenger|TikTok/i.test(ua) ||
    (/iPhone|iPad|iPod/i.test(ua) && !/Safari/i.test(ua))
  );
}

/**
 * Copies a clean URL to the system clipboard inside embedded WebViews (LinkedIn, WhatsApp, Instagram).
 * Executes synchronous `execCommand("copy")` first before awaiting `navigator.clipboard.writeText`
 * so iOS WKWebView never loses the transient user-gesture token.
 */
export async function copyUrlToClipboard(url: string): Promise<boolean> {
  let syncCopied = false;
  if (typeof document !== "undefined") {
    try {
      const ta = document.createElement("textarea");
      ta.value = url;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "0";
      ta.style.left = "0";
      ta.style.width = "1px";
      ta.style.height = "1px";
      ta.style.opacity = "0.001";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      ta.setSelectionRange(0, url.length);
      syncCopied = document.execCommand("copy");
      document.body.removeChild(ta);
    } catch {
      syncCopied = false;
    }
  }
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(url);
      return true;
    } catch {
      return syncCopied;
    }
  }
  return syncCopied;
}

export class MicPermissionBlockedError extends Error {
  readonly isBlocked = true;
  constructor(message: string) {
    super(message);
    this.name = "MicPermissionBlockedError";
  }
}

function toVoiceEngineError(err: unknown): Error {
  const name = err instanceof DOMException ? err.name : (err as { name?: string })?.name ?? "";
  const msg = err instanceof Error ? err.message : String(err);

  if (
    name === "NotAllowedError" ||
    name === "SecurityError" ||
    /not allowed by the user agent/i.test(msg)
  ) {
    return new MicPermissionBlockedError(
      "Browserele interne din aplicații (LinkedIn, WhatsApp) nu permit accesul la microfon pe telefon."
    );
  }

  if (name === "NotFoundError") {
    return new Error("Nu am găsit niciun microfon disponibil pe acest dispozitiv.");
  }

  return new Error(msg);
}

export class AlfVoiceEngine {
  private worker: Worker | null = null;
  private workerReadyPromise: Promise<number> | null = null;
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private keepAliveGain: GainNode | null = null;
  private workletBlobUrl: string | null = null;
  private wakeLock: WakeLockSentinel | null = null;

  private active = false;
  private starting = false;
  private awaitingGestureResume = false;
  private workerReady = false;
  private warmupMs = 0;
  private meterFramesReceived = 0;
  private maxPeakSinceStart = 0;
  private lastProbs: Record<KwsClassName, number> = { ...ZERO_PROBS };
  private lastDspMs = 0;
  private lastOrtMs = 0;
  private lastTotalMs = 0;
  private accumWorkerMs = 0;
  private lastRms = 0;
  private lastPeak = 0;
  private lastNoiseFloor = 0.004;
  private lastVocalRatio = 0;
  private lastIsSpeech = false;

  private readonly options: Required<AlfVoiceEngineOptions>;
  private readonly reflexListeners = new Set<(ev: AttentionReflexEvent) => void>();
  private readonly commandListeners = new Set<(ev: VoiceCommandEvent) => void>();
  private readonly telemetryListeners = new Set<(ev: VoiceTelemetryEvent) => void>();
  private readonly errorListeners = new Set<(msg: string) => void>();

  constructor(options: AlfVoiceEngineOptions = {}) {
    this.options = {
      modelUrl: options.modelUrl ?? "/models/alf_kws_ro.onnx?v=20261205-gemini",
      filterbankUrl: options.filterbankUrl ?? "/models/mel_filterbank.json?v=20261205-gemini",
      wasmPaths: options.wasmPaths ?? "/ort/",
      commandThreshold: options.commandThreshold ?? 0.84,
      unknownMaxProb: options.unknownMaxProb ?? 0.30,
      cooldownMs: options.cooldownMs ?? 650,
    };

    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", this.handleVisibilityChange);
    }
  }

  get isRunning(): boolean {
    return this.active;
  }

  get audioContext(): AudioContext | null {
    return this.audioCtx;
  }

  get isStarting(): boolean {
    return this.starting;
  }

  get needsGestureResume(): boolean {
    return this.awaitingGestureResume;
  }

  get workerWarmupMs(): number {
    return this.warmupMs;
  }

  /** Returns and resets accumulated WASM DSP + inference work time (ms) since last poll. */
  consumeAccumulatedWorkMs(): number {
    const val = this.accumWorkerMs;
    this.accumWorkerMs = 0;
    return val;
  }

  onAttentionReflex(cb: (ev: AttentionReflexEvent) => void): () => void {
    this.reflexListeners.add(cb);
    return () => this.reflexListeners.delete(cb);
  }

  onCommand(cb: (ev: VoiceCommandEvent) => void): () => void {
    this.commandListeners.add(cb);
    return () => this.commandListeners.delete(cb);
  }

  onTelemetry(cb: (ev: VoiceTelemetryEvent) => void): () => void {
    this.telemetryListeners.add(cb);
    return () => this.telemetryListeners.delete(cb);
  }

  onError(cb: (msg: string) => void): () => void {
    this.errorListeners.add(cb);
    return () => this.errorListeners.delete(cb);
  }

  /** Preload the ONNX Runtime Web Worker before the user even taps the mic button. */
  ensureWorkerInitialized(): Promise<number> {
    if (this.workerReadyPromise) return this.workerReadyPromise;

    this.workerReadyPromise = new Promise<number>((resolve, reject) => {
      const worker = new Worker(new URL("./worker/kwsWorker.ts", import.meta.url), {
        type: "module",
      });
      this.worker = worker;

      worker.onmessage = (ev: MessageEvent<WorkerToMainMessage>) => {
        const msg = ev.data;
        if (msg.type === "READY") {
          this.warmupMs = msg.warmupMs;
          this.workerReady = true;
          resolve(msg.warmupMs);
          return;
        }
        if (msg.type === "ERROR") {
          this.workerReadyPromise = null;
          for (const cb of this.errorListeners) cb(msg.message);
          reject(new Error(msg.message));
          return;
        }
        if (msg.type === "FRAME_RESULT") {
          this.lastProbs = msg.probs;
          this.lastDspMs = msg.dspMs;
          this.lastOrtMs = msg.ortMs;
          this.lastTotalMs = msg.totalMs;
          this.accumWorkerMs += msg.totalMs;
          this.emitTelemetry();
          return;
        }
        if (msg.type === "COMMAND_DETECTED") {
          // Flush the 1-second ring buffer as soon as a command fires so the spoken word
          // cannot slide into the far-left edge ~750 ms later and trigger a ghost command!
          if (this.workletNode) {
            this.workletNode.port.postMessage({ type: "CLEAR_RING" });
          }
          const eventObj: VoiceCommandEvent = {
            command: msg.command,
            confidence: msg.confidence,
            probs: msg.probs,
            prosody: msg.prosody,
            inferenceMs: msg.totalMs,
            timestampMs: performance.now(),
          };
          for (const cb of this.commandListeners) cb(eventObj);
        }
      };

      worker.onerror = (err) => {
        const text = err.message || "KWS Web Worker failed to initialize";
        this.workerReadyPromise = null;
        try {
          worker.terminate();
        } catch {
          // Ignore
        }
        this.worker = null;
        for (const cb of this.errorListeners) cb(text);
        reject(new Error(text));
      };

      const initMsg: MainToWorkerMessage = {
        type: "INIT",
        modelUrl: this.options.modelUrl,
        filterbankUrl: this.options.filterbankUrl,
        wasmPaths: this.options.wasmPaths,
        commandThreshold: this.options.commandThreshold,
        unknownMaxProb: this.options.unknownMaxProb,
        cooldownMs: this.options.cooldownMs,
      };
      worker.postMessage(initMsg);
    });

    return this.workerReadyPromise;
  }

  private teardownAudioGraphOnly(): void {
    if (this.keepAliveGain) {
      try {
        this.keepAliveGain.disconnect();
      } catch {
        // Ignore
      }
      this.keepAliveGain = null;
    }
    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      try {
        this.workletNode.disconnect();
      } catch {
        // Ignore
      }
      this.workletNode = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore
      }
      this.sourceNode = null;
    }
    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }
    if (this.audioCtx) {
      try {
        void this.audioCtx.close().catch(() => {});
      } catch {
        // Ignore
      }
      this.audioCtx = null;
    }
  }

  /**
   * Completes activation on a fresh user tap if iOS Safari kept AudioContext suspended
   * across a multi-second first-time "Allow Microphone" system dialog.
   */
  async resumeAfterPermission(): Promise<boolean> {
    if (!this.audioCtx) return false;
    const navAny = navigator as unknown as { audioSession?: { type: string } };
    if (navAny.audioSession) {
      try {
        navAny.audioSession.type = "play-and-record";
      } catch {
        // Ignore
      }
    }
    try {
      await Promise.race([
        this.audioCtx.resume(),
        new Promise<void>((r) => setTimeout(r, 400)),
      ]);
    } catch {
      // Ignore
    }
    const isRunning = (this.audioCtx.state as string) === "running";
    if (isRunning) {
      this.awaitingGestureResume = false;
      this.active = true;
      window.addEventListener("touchstart", this.handleGestureKeepAlive, { passive: true });
      window.addEventListener("click", this.handleGestureKeepAlive, { passive: true });
      this.emitTelemetry();
    }
    return isRunning;
  }

  /**
   * Must be invoked inside a synchronous user gesture (`click` / `touchend`) on iOS Safari.
   * Returns `"running"` when live non-zero microphone samples are verified flowing, or
   * `"needs-gesture"` if iOS's permission modal left WebAudio waiting for 1 post-dialog tap.
   */
  async start(): Promise<"running" | "needs-gesture"> {
    if (this.active) return "running";
    if (this.starting) return "running";

    if (this.awaitingGestureResume && this.audioCtx && this.stream) {
      const ok = await this.resumeAfterPermission();
      if (ok) return "running";
      await this.stop();
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "Microphone API unavailable. On iPhone Safari, open this page over HTTPS (not plain HTTP)."
      );
    }

    this.starting = true;
    const startTs = performance.now();
    const waitMs = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

    // 1. Kick off Worker WASM initialization in parallel
    const workerPromise = this.ensureWorkerInitialized();

    // 2. Switch iOS 17+/18+ navigator.audioSession to "play-and-record" BEFORE getUserMedia()
    const navAny = navigator as unknown as { audioSession?: { type: string } };
    const assertPlayAndRecord = () => {
      if (!navAny.audioSession) return;
      try {
        navAny.audioSession.type = "play-and-record";
      } catch {
        try {
          navAny.audioSession.type = "auto";
        } catch {
          // Ignore on unsupported browsers
        }
      }
    };
    assertPlayAndRecord();

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;

    // 3. Synchronously bless document-level WebAudio activation inside the click gesture,
    // then dispose this pre-permission context once getUserMedia resolves so our real
    // capture AudioContext binds cleanly to the post-permission hardware input route!
    let gestureUnlockCtx: AudioContext | null = null;
    try {
      gestureUnlockCtx = new AudioCtx({ latencyHint: "interactive" });
      const unlockBuf = gestureUnlockCtx.createBuffer(1, 1, 22050);
      const unlockSrc = gestureUnlockCtx.createBufferSource();
      unlockSrc.buffer = unlockBuf;
      unlockSrc.connect(gestureUnlockCtx.destination);
      unlockSrc.start(0);
      void gestureUnlockCtx.resume().catch(() => {});
    } catch {
      // Ignore if buffer warmup fails
    }

    const requestMicStream = () =>
      navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      });

    // 4. Trigger getUserMedia synchronously on the same user-gesture tick
    const streamPromise = requestMicStream();

    const resumeBounded = async (ctx: AudioContext, maxAttempts = 4): Promise<void> => {
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        if ((ctx.state as string) === "running") return;
        assertPlayAndRecord();
        await Promise.race([ctx.resume().catch(() => {}), waitMs(220)]);
        if ((ctx.state as string) === "running") return;
        if (attempt + 1 < maxAttempts) {
          await waitMs(80);
        }
      }
    };

    const mountCaptureGraph = async (activeStream: MediaStream): Promise<AudioContext> => {
      this.teardownAudioGraphOnly();
      this.meterFramesReceived = 0;
      this.maxPeakSinceStart = 0;

      assertPlayAndRecord();
      const ctx = new AudioCtx({ latencyHint: "interactive" });
      this.audioCtx = ctx;

      ctx.onstatechange = () => {
        if (this.active && this.audioCtx && (this.audioCtx.state as string) !== "running") {
          assertPlayAndRecord();
          void this.audioCtx.resume().catch(() => {});
        }
      };

      await resumeBounded(ctx, 3);

      this.workletBlobUrl = createAlfWorkletBlobUrl();
      await ctx.audioWorklet.addModule(this.workletBlobUrl);

      const source = ctx.createMediaStreamSource(activeStream);
      const worklet = new AudioWorkletNode(ctx, "alf-kws-audio-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        channelCount: 1,
      });
      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;

      worklet.port.onmessage = (ev: MessageEvent<WorkletToMainMessage>) => {
        this.handleWorkletMessage(ev.data);
      };

      source.connect(worklet);
      worklet.connect(silentGain);
      silentGain.connect(ctx.destination);

      await resumeBounded(ctx, 3);

      this.sourceNode = source;
      this.workletNode = worklet;
      this.keepAliveGain = silentGain;
      return ctx;
    };

    const waitForLiveSamples = async (maxWaitMs: number): Promise<boolean> => {
      const deadline = performance.now() + maxWaitMs;
      while (performance.now() < deadline) {
        if (
          this.audioCtx &&
          (this.audioCtx.state as string) === "running" &&
          this.meterFramesReceived >= 2 &&
          this.maxPeakSinceStart > 0
        ) {
          return true;
        }
        await waitMs(40);
      }
      return Boolean(
        this.audioCtx &&
          (this.audioCtx.state as string) === "running" &&
          this.meterFramesReceived >= 1 &&
          this.maxPeakSinceStart > 0
      );
    };

    try {
      const stream = await streamPromise;
      this.stream = stream;

      if (gestureUnlockCtx) {
        try {
          await gestureUnlockCtx.close();
        } catch {
          // Ignore
        }
        gestureUnlockCtx = null;
      }

      const [ctx] = await Promise.all([
        mountCaptureGraph(stream),
        workerPromise,
        this.acquireWakeLock(),
      ]);

      if (this.worker) {
        this.worker.postMessage({ type: "RESET_STATE" } satisfies MainToWorkerMessage);
      }

      // Verify actual non-zero hardware ADC samples are flowing through AudioWorklet!
      let verified = await waitForLiveSamples(450);

      // Self-Heal #1: If AudioContext is "running" yet MediaStreamAudioSourceNode outputs all zeros
      // (WebKit cross-app / post-permission handshake bug), rebuild the audio graph once!
      if (!verified && (ctx.state as string) === "running") {
        await waitMs(150);
        const track = this.stream.getAudioTracks()[0];
        if (!track || track.readyState !== "live" || track.muted) {
          this.stream.getTracks().forEach((t) => t.stop());
          this.stream = await requestMicStream();
        }
        await mountCaptureGraph(this.stream);
        verified = await waitForLiveSamples(420);
      }

      // Ensure spinner stays visible for at least 360 ms so user gets clear visual feedback
      const elapsed = performance.now() - startTs;
      if (elapsed < 360) {
        await waitMs(360 - elapsed);
      }

      // Self-Heal #2: If iOS Safari kept AudioContext suspended across a long "Allow" prompt,
      // signal the UI to present a 1-tap synchronous resume button rather than faking "Ascult"!
      if (!this.audioCtx || (this.audioCtx.state as string) !== "running") {
        this.awaitingGestureResume = true;
        this.active = false;
        return "needs-gesture";
      }

      this.awaitingGestureResume = false;
      this.active = true;
      window.addEventListener("touchstart", this.handleGestureKeepAlive, { passive: true });
      window.addEventListener("click", this.handleGestureKeepAlive, { passive: true });

      this.emitTelemetry();
      return "running";
    } catch (err) {
      if (gestureUnlockCtx) {
        void gestureUnlockCtx.close().catch(() => {});
      }
      await this.stop();
      throw toVoiceEngineError(err);
    } finally {
      this.starting = false;
    }
  }

  /** Explicitly stop mic tracks, close AudioContext, and release Screen Wake Lock. */
  async stop(): Promise<void> {
    this.active = false;
    this.awaitingGestureResume = false;
    if (typeof window !== "undefined") {
      window.removeEventListener("touchstart", this.handleGestureKeepAlive);
      window.removeEventListener("click", this.handleGestureKeepAlive);
    }

    this.teardownAudioGraphOnly();

    // Mandatory on iOS Safari to extinguish the orange Dynamic Island mic indicator!
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }

    await this.releaseWakeLock();
    this.lastIsSpeech = false;
    this.lastRms = 0;
    this.lastPeak = 0;
    this.emitTelemetry();
  }

  /** Update Stage 2 detection thresholds on the fly without restarting mic capture. */
  updateConfig(config: {
    commandThreshold?: number;
    unknownMaxProb?: number;
    cooldownMs?: number;
  }): void {
    if (typeof config.commandThreshold === "number") {
      this.options.commandThreshold = config.commandThreshold;
    }
    if (typeof config.unknownMaxProb === "number") {
      this.options.unknownMaxProb = config.unknownMaxProb;
    }
    if (typeof config.cooldownMs === "number") {
      this.options.cooldownMs = config.cooldownMs;
    }
    if (this.worker) {
      const msg: MainToWorkerMessage = { type: "UPDATE_CONFIG", ...config };
      this.worker.postMessage(msg);
    }
  }

  /**
   * Injects a pre-recorded 16,000-sample (1,000 ms @ 16 kHz) waveform directly into
   * the Worker (`LogMelExtractor` + `onnxruntime-web` WASM) so `/voice-lab` can be tested
   * without an active microphone.
   */
  async injectTestWindow(samples16k: Float32Array, simulateReflex = true): Promise<void> {
    await this.ensureWorkerInitialized();
    if (!this.worker) return;

    if (simulateReflex) {
      const reflexEv: AttentionReflexEvent = {
        rms: 0.12,
        noiseFloor: 0.004,
        vocalRatio: 0.78,
        repetitionCount: 1,
        estimatedOnsetLatencyMs: 24,
        timestampMs: performance.now(),
      };
      for (const cb of this.reflexListeners) cb(reflexEv);
    }

    const copy = Float32Array.from(samples16k);
    const msg: MainToWorkerMessage = {
      type: "INFER_WINDOW",
      samples: copy,
      bypassSmoothing: true,
      prosody: {
        rmsPeak: 0.32,
        durationMs: 420,
        pitchTrend: "rising",
        pitchSlopeHz: 85,
        enthusiasm: 0.76,
        repetitionCount: 1,
      },
    };
    this.worker.postMessage(msg, [copy.buffer]);
  }

  dispose(): void {
    void this.stop();
    if (typeof document !== "undefined") {
      document.removeEventListener("visibilitychange", this.handleVisibilityChange);
    }
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
      this.workerReadyPromise = null;
    }
  }

  private handleWorkletMessage(msg: WorkletToMainMessage): void {
    if (msg.type === "AUDIO_METER") {
      this.meterFramesReceived++;
      if (msg.peak > this.maxPeakSinceStart) {
        this.maxPeakSinceStart = msg.peak;
      }
      this.lastRms = msg.rms;
      this.lastPeak = msg.peak;
      this.lastNoiseFloor = msg.noiseFloor;
      this.lastVocalRatio = msg.vocalRatio;
      this.lastIsSpeech = msg.isSpeech;
      this.emitTelemetry();
      return;
    }

    if (msg.type === "VOICE_ONSET") {
      this.lastRms = msg.rms;
      this.lastNoiseFloor = msg.noiseFloor;
      this.lastVocalRatio = msg.vocalRatio;
      this.lastIsSpeech = true;

      // Base latency = AudioContext baseLatency (~10-18 ms on iOS) + 2 quanta (~5.3 ms)
      const ctxLatMs = (this.audioCtx?.baseLatency ?? 0.015) * 1000;
      const hwRate = this.audioCtx?.sampleRate ?? 48000;
      const twoQuantaMs = ((128 * 2) / hwRate) * 1000;
      const estimatedOnsetLatencyMs = Math.round(ctxLatMs + twoQuantaMs);

      const ev: AttentionReflexEvent = {
        rms: msg.rms,
        noiseFloor: msg.noiseFloor,
        vocalRatio: msg.vocalRatio,
        repetitionCount: msg.repetitionCount,
        estimatedOnsetLatencyMs,
        timestampMs: performance.now(),
      };
      for (const cb of this.reflexListeners) cb(ev);
      this.emitTelemetry();
      return;
    }

    if (msg.type === "WINDOW_16K" && this.worker && this.workerReady) {
      const workerMsg: MainToWorkerMessage = {
        type: "INFER_WINDOW",
        samples: msg.samples,
        prosody: msg.prosody,
      };
      this.worker.postMessage(workerMsg, [msg.samples.buffer]);
    }
  }

  private emitTelemetry(): void {
    if (this.telemetryListeners.size === 0) return;
    const ev: VoiceTelemetryEvent = {
      rms: this.lastRms,
      peak: this.lastPeak,
      noiseFloor: this.lastNoiseFloor,
      vocalRatio: this.lastVocalRatio,
      isSpeech: this.lastIsSpeech,
      probs: this.lastProbs,
      dspMs: this.lastDspMs,
      ortMs: this.lastOrtMs,
      totalMs: this.lastTotalMs,
      sampleRateHz: this.audioCtx?.sampleRate ?? 0,
      wakeLockActive: Boolean(this.wakeLock && !this.wakeLock.released),
    };
    for (const cb of this.telemetryListeners) cb(ev);
  }

  private readonly handleGestureKeepAlive = (): void => {
    if (this.active && this.audioCtx && this.audioCtx.state !== "running") {
      void this.audioCtx.resume().catch(() => {});
    }
  };

  private readonly handleVisibilityChange = (): void => {
    if (document.visibilityState === "visible" && this.active) {
      void this.acquireWakeLock();
      if (this.audioCtx && this.audioCtx.state === "suspended") {
        void this.audioCtx.resume();
      }
    }
  };

  private async acquireWakeLock(): Promise<void> {
    if (typeof navigator === "undefined" || !("wakeLock" in navigator)) return;
    try {
      this.wakeLock = await navigator.wakeLock.request("screen");
    } catch {
      // Ignore if battery saver or background tab blocks Wake Lock
    }
  }

  private async releaseWakeLock(): Promise<void> {
    if (!this.wakeLock) return;
    try {
      await this.wakeLock.release();
    } catch {
      // Ignore
    }
    this.wakeLock = null;
  }
}
