import { useCallback, useEffect, useRef, useState } from "react";
import { AlfInteractiveEngine, RawRigBundle } from "../../engine/alfEngine";
import {
  AlfVoiceEngine,
  AttentionReflexEvent,
  KwsClassName,
  KwsCommandName,
  ProsodySummary,
  VoiceCommandEvent,
  VoiceTelemetryEvent,
} from "../AlfVoiceEngine";

const CLASS_DISPLAY: { key: KwsClassName; label: string; isCommand: boolean }[] = [
  { key: "sezi", label: "Șezi", isCommand: true },
  { key: "culcat", label: "Culcat", isCommand: true },
  { key: "pas", label: "Pas", isCommand: true },
  { key: "bravo", label: "Bravo", isCommand: true },
  { key: "unknown", label: "Unknown (capcane)", isCommand: false },
  { key: "noise", label: "Noise (fond)", isCommand: false },
];

const INITIAL_PROBS: Record<KwsClassName, number> = {
  sezi: 0,
  culcat: 0,
  pas: 0,
  bravo: 0,
  unknown: 0,
  noise: 1,
};

/** Synthesize 750 ms @ 16 kHz smoke-test archetypes matching `pipeline/kws/dataset.py`. */
function makeSmokeTestWindow(kind: KwsCommandName): Float32Array {
  const sr = 16000;
  const total = 12000;
  const out = new Float32Array(total);
  const dur = 0.44;
  const wordLen = Math.floor(dur * sr);
  const tailSamples = Math.floor(0.045 * sr);
  const start = total - tailSamples - wordLen;
  const f0 = 165.0;

  for (let i = 0; i < total; i++) {
    out[i] = (Math.random() - 0.5) * 0.008;
  }

  for (let j = 0; j < wordLen; j++) {
    const t = j / sr;
    let s = 0;
    if (kind === "sezi") {
      if (t < 0.11) {
        s = Math.sin(2 * Math.PI * 3900 * t) * 0.35 + (Math.random() - 0.5) * 0.38;
      } else {
        s = 0.45 * Math.sin(2 * Math.PI * f0 * t) + 0.30 * Math.sin(2 * Math.PI * 2100 * t);
      }
    } else if (kind === "culcat") {
      const env =
        Math.exp(-Math.pow(t - dur * 0.25, 2) / 0.006) +
        0.9 * Math.exp(-Math.pow(t - dur * 0.72, 2) / 0.007);
      s = env * (0.5 * Math.sin(2 * Math.PI * f0 * t) + 0.35 * Math.sin(2 * Math.PI * 820 * t));
    } else if (kind === "pas") {
      if (j < 0.62 * wordLen) {
        s = 0.55 * Math.sin(2 * Math.PI * f0 * t) + 0.35 * Math.sin(2 * Math.PI * 1150 * t);
      } else {
        s = Math.sin(2 * Math.PI * 4600 * t) * 0.32 + (Math.random() - 0.5) * 0.36;
      }
    } else {
      const phase = 2 * Math.PI * (f0 * t + (110.0 * t * t) / dur);
      s = 0.5 * Math.sin(phase) + 0.3 * Math.sin(2 * phase) + 0.2 * Math.sin(3 * phase);
    }

    const fade = 160;
    let win = 1.0;
    if (j < fade) win = j / fade;
    else if (wordLen - j < fade) win = (wordLen - j) / fade;
    out[start + j] += s * win * 0.7;
  }

  return out;
}

export default function VoiceLabPage({
  bundle,
  onOpenStage,
}: {
  bundle: RawRigBundle | null;
  onOpenStage: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageBoxRef = useRef<HTMLDivElement | null>(null);
  const alfEngineRef = useRef<AlfInteractiveEngine | null>(null);
  const voiceEngineRef = useRef<AlfVoiceEngine | null>(null);
  const reflexResetTimerRef = useRef<number | null>(null);

  const [workerReadyMs, setWorkerReadyMs] = useState<number | null>(null);
  const [micActive, setMicActive] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(0.85);

  const [reflexFlash, setReflexFlash] = useState(false);
  const [lastReflex, setLastReflex] = useState<AttentionReflexEvent | null>(null);
  const [lastCommand, setLastCommand] = useState<VoiceCommandEvent | null>(null);
  const [lastProsody, setLastProsody] = useState<ProsodySummary>({
    rmsPeak: 0,
    durationMs: 0,
    pitchTrend: "steady",
    pitchSlopeHz: 0,
    enthusiasm: 0,
    repetitionCount: 1,
  });

  const [telemetry, setTelemetry] = useState<VoiceTelemetryEvent>({
    rms: 0,
    peak: 0,
    noiseFloor: 0.004,
    vocalRatio: 0,
    isSpeech: false,
    probs: INITIAL_PROBS,
    dspMs: 0,
    ortMs: 0,
    totalMs: 0,
    sampleRateHz: 0,
    wakeLockActive: false,
  });

  const executeAlfVoiceCommand = useCallback((ev: VoiceCommandEvent) => {
    const alf = alfEngineRef.current;
    if (!alf) return;
    if (ev.command === "sezi") {
      alf.issueCommand("sezi", false, false, false);
    } else if (ev.command === "culcat") {
      alf.issueCommand("culcat", false, false, false);
    } else if (ev.command === "pas") {
      alf.issueCommand("la_pas", false, false, false);
    } else if (ev.command === "bravo") {
      alf.giveTreat();
      alf.triggerAttentionReflex(1.0 + ev.prosody.enthusiasm * 0.8);
    }
  }, []);

  // Initialize Alf 2D canvas
  useEffect(() => {
    if (!bundle) return;
    const alf = new AlfInteractiveEngine(bundle);
    alf.onboardingEnabled = false;
    alfEngineRef.current = alf;

    let rafId = 0;
    let lastTs = performance.now();

    const loop = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;
      const canvas = canvasRef.current;
      const box = stageBoxRef.current;
      if (canvas && box) {
        alf.step(dt);
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cssW = box.clientWidth;
        const cssH = box.clientHeight;
        const targetW = Math.round(cssW * dpr);
        const targetH = Math.round(cssH * dpr);
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          alf.renderToCanvas(ctx, cssW, cssH);
          ctx.restore();
        }
      }
      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(rafId);
      alfEngineRef.current = null;
    };
  }, [bundle]);

  // Initialize AlfVoiceEngine + preload WASM Worker
  useEffect(() => {
    const voice = new AlfVoiceEngine({ commandThreshold: 0.85 });
    voiceEngineRef.current = voice;

    voice
      .ensureWorkerInitialized()
      .then((ms) => setWorkerReadyMs(ms))
      .catch((err: unknown) => {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      });

    const unsubReflex = voice.onAttentionReflex((ev) => {
      setLastReflex(ev);
      setReflexFlash(true);
      alfEngineRef.current?.triggerAttentionReflex(1.15);
      if (reflexResetTimerRef.current) window.clearTimeout(reflexResetTimerRef.current);
      reflexResetTimerRef.current = window.setTimeout(() => setReflexFlash(false), 480);
    });

    const unsubCmd = voice.onCommand((ev) => {
      setLastCommand(ev);
      setLastProsody(ev.prosody);
      executeAlfVoiceCommand(ev);
    });

    const unsubTel = voice.onTelemetry((ev) => {
      setTelemetry(ev);
    });

    const unsubErr = voice.onError((msg) => {
      setErrorMsg(msg);
    });

    return () => {
      unsubReflex();
      unsubCmd();
      unsubTel();
      unsubErr();
      if (reflexResetTimerRef.current) window.clearTimeout(reflexResetTimerRef.current);
      alfEngineRef.current?.setVoiceCaptureContext(false, null);
      voice.dispose();
      voiceEngineRef.current = null;
    };
  }, [executeAlfVoiceCommand]);

  const handleToggleMic = async () => {
    const voice = voiceEngineRef.current;
    if (!voice) return;
    setErrorMsg(null);

    if (micActive) {
      alfEngineRef.current?.setVoiceCaptureContext(false, null);
      await voice.stop();
      setMicActive(false);
      return;
    }

    try {
      await voice.start();
      alfEngineRef.current?.setVoiceCaptureContext(true, voice.audioContext);
      setMicActive(true);
    } catch (err) {
      setMicActive(false);
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleInjectTest = async (cmd: KwsCommandName) => {
    setErrorMsg(null);
    const wav = makeSmokeTestWindow(cmd);
    await voiceEngineRef.current?.injectTestWindow(wav, true);
  };

  const meterPercent = Math.min(100, Math.round(Math.sqrt(telemetry.rms) * 260));
  const threshPercent = Math.min(
    100,
    Math.round(Math.sqrt(Math.max(0.014, telemetry.noiseFloor * 3.5)) * 260)
  );

  return (
    <div className="voice-lab-shell">
      <header className="story-topbar">
        <a
          href="/"
          className="story-back-link"
          onClick={(e) => {
            e.preventDefault();
            onOpenStage();
          }}
        >
          ← Scena principală
        </a>
        <div className="story-topbar-right">
          <a href="/collector.html" className="story-back-link">
            Collector WAV (16 kHz) →
          </a>
        </div>
      </header>

      <main className="voice-lab-grid">
        <section className="voice-lab-stage-card">
          <div className="voice-lab-stage-header">
            <div>
              <span className="story-widget-kicker">Alf Voice Lab · iOS Safari WebKit</span>
              <h1 className="voice-lab-title">
                Comenzi vocale în 2 trepte: reflex &lt;50 ms + KWS ONNX
              </h1>
            </div>
            <span className={`voice-status-pill${workerReadyMs !== null ? " is-ready" : ""}`}>
              {workerReadyMs !== null ? `ORT WASM gata (${workerReadyMs} ms)` : "Încarc ORT WASM…"}
            </span>
          </div>

          <div ref={stageBoxRef} className="voice-lab-canvas-wrap">
            <canvas ref={canvasRef} className="alf-canvas" />
            {reflexFlash && (
              <div className="voice-reflex-badge" role="status">
                Urechi ciulite · Reflex Stage 1 ({lastReflex?.estimatedOnsetLatencyMs ?? 24} ms)
              </div>
            )}
            {lastCommand && (
              <div className="voice-cmd-toast" role="status">
                <strong>{lastCommand.command.toUpperCase()}</strong> ·{" "}
                {(lastCommand.confidence * 100).toFixed(0)}% ({lastCommand.inferenceMs} ms)
              </div>
            )}
          </div>

          <div className="voice-lab-mic-row">
            <button
              type="button"
              className={`voice-mic-btn${micActive ? " is-recording" : ""}`}
              onClick={handleToggleMic}
            >
              {micActive
                ? "Oprește microfonul (stinge indicatorul iOS)"
                : "Pornește microfonul (raw 16 kHz PCM)"}
            </button>
          </div>

          {errorMsg && <p className="voice-error-banner">{errorMsg}</p>}
        </section>

        <section className="voice-lab-panels">
          <div className="panel-card">
            <div className="slider-label-row">
              <h2 className="panel-heading">Stage 1 · Orienting Reflex (&lt;50 ms, 0 KB ML)</h2>
              <span className="voice-mono-tag">
                {micActive ? `${telemetry.sampleRateHz} Hz → 16 kHz` : "Inactiv"}
              </span>
            </div>

            <div className="voice-meter-track" aria-label="Nivel RMS față de pragul adaptiv">
              <div
                className="voice-meter-fill"
                style={{ transform: `scaleX(${(meterPercent / 100).toFixed(3)})` }}
              />
              <div
                className="voice-meter-thresh"
                style={{ left: `${threshPercent}%` }}
                title="Prag adaptiv VAD"
              />
            </div>

            <div className="voice-metrics-row">
              <div className="voice-stat-box">
                <span>Latență onset</span>
                <strong>
                  {lastReflex ? `~${lastReflex.estimatedOnsetLatencyMs} ms` : "—"}
                </strong>
              </div>
              <div className="voice-stat-box">
                <span>Raport vocal</span>
                <strong>{(telemetry.vocalRatio * 100).toFixed(0)}%</strong>
              </div>
              <div className="voice-stat-box">
                <span>Wake Lock</span>
                <strong>{telemetry.wakeLockActive ? "Activ" : "Off"}</strong>
              </div>
            </div>
          </div>

          <div className="panel-card">
            <div className="slider-label-row">
              <h2 className="panel-heading">Stage 2 · KWS ONNX WASM SIMD128</h2>
              <span className="voice-mono-tag">
                DSP {telemetry.dspMs.toFixed(2)} ms + ORT {telemetry.ortMs.toFixed(2)} ms
              </span>
            </div>

            <div className="voice-prob-list">
              {CLASS_DISPLAY.map((item) => {
                const prob = telemetry.probs[item.key] ?? 0;
                const pct = Math.round(prob * 100);
                const triggered = item.isCommand && prob >= threshold;
                return (
                  <div key={item.key} className="voice-prob-row">
                    <div className="voice-prob-label">
                      <span>{item.label}</span>
                      <strong>{pct}%</strong>
                    </div>
                    <div className="voice-prob-track">
                      <div
                        className={`voice-prob-bar${
                          triggered ? " is-hit" : item.isCommand ? " is-cmd" : " is-bg"
                        }`}
                        style={{ transform: `scaleX(${prob.toFixed(4)})` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="slider-group">
              <div className="slider-label-row">
                <label htmlFor="kws-thresh">Prag confirmare comandă (2 cadre)</label>
                <span>{(threshold * 100).toFixed(0)}%</span>
              </div>
              <input
                id="kws-thresh"
                className="range-input"
                type="range"
                min="0.55"
                max="0.95"
                step="0.01"
                value={threshold}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setThreshold(val);
                  voiceEngineRef.current?.updateConfig({ commandThreshold: val });
                }}
              />
            </div>

            <div className="voice-test-strip">
              <span className="voice-sub-note">
                Simulare directă prin Worker WASM (model smoke-test Faza 1):
              </span>
              <div className="story-inline-btns">
                {(["sezi", "culcat", "pas", "bravo"] as KwsCommandName[]).map((cmd) => (
                  <button
                    key={cmd}
                    type="button"
                    className="action-btn"
                    onClick={() => void handleInjectTest(cmd)}
                  >
                    Test „{cmd}”
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="panel-card">
            <h2 className="panel-heading">Prozodie extrasă din AudioWorklet</h2>
            <div className="voice-metrics-row">
              <div className="voice-stat-box">
                <span>Entuziasm</span>
                <strong>{Math.round(lastProsody.enthusiasm * 100)}%</strong>
              </div>
              <div className="voice-stat-box">
                <span>Contur ton</span>
                <strong>{lastProsody.pitchTrend}</strong>
              </div>
              <div className="voice-stat-box">
                <span>Repetiții</span>
                <strong>{lastProsody.repetitionCount}x</strong>
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
