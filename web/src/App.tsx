import {
  lazy,
  PointerEvent as ReactPointerEvent,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  AlfInteractiveEngine,
  CommandId,
  FarPlaneStyle,
  RawRigBundle,
  TelemetrySnapshot,
} from "./engine/alfEngine";
import { StoryPage } from "./story/StoryPage";
import { StoryLang } from "./story/StoryWidgets";
import {
  AlfVoiceEngine,
  copyUrlToClipboard,
  isEmbeddedInAppBrowser,
  MicPermissionBlockedError,
  VoiceCommandEvent,
} from "./voice/AlfVoiceEngine";

const VOICE_WORDS_GUIDE: { id: "pas" | "stop" | "sezi" | "culcat" | "bravo"; label: string }[] = [
  { id: "pas", label: "Pas" },
  { id: "stop", label: "Stop" },
  { id: "sezi", label: "Șezi" },
  { id: "culcat", label: "Culcat" },
  { id: "bravo", label: "Bravo" },
];

const COMMAND_BUTTONS: { id: CommandId; label: string; keyHint: string; fullWidth?: boolean }[] = [
  { id: "la_pas", label: "La pas", keyHint: "1" },
  { id: "stop", label: "Stop", keyHint: "2" },
  { id: "sezi", label: "Șezi", keyHint: "3" },
  { id: "culcat", label: "Culcat", keyHint: "4" },
  { id: "pe_loc", label: "Pe loc (rămâi)", keyHint: "5", fullWidth: true },
];

const POSTURE_RO: Record<string, string> = {
  walk: "În deplasare",
  stand: "Stând la picior",
  sit: "Șezut atent",
  down: "Culcat (sfinx)",
};

let rigBundlePromise: Promise<RawRigBundle> | null = null;

function fetchRigBundleOnce(): Promise<RawRigBundle> {
  if (!rigBundlePromise) {
    rigBundlePromise = fetch("/alf_rig_bundle.json").then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json() as Promise<RawRigBundle>;
    });
  }
  return rigBundlePromise;
}

function isStoryPath(pathname: string): boolean {
  const clean = pathname.replace(/\/+$/, "").toLowerCase();
  return clean === "/povestea" || clean === "/story";
}

function isVoiceLabPath(pathname: string): boolean {
  const clean = pathname.replace(/\/+$/, "").toLowerCase();
  return clean === "/voice-lab" || clean === "/voice";
}

function detectInitialView(): "stage" | "story" | "voice" {
  if (isVoiceLabPath(window.location.pathname)) return "voice";
  if (isStoryPath(window.location.pathname)) return "story";
  return "stage";
}

const VoiceLabPage = lazy(() => import("./voice/demo/VoiceLabPage"));

function detectStoryLangFromLocation(): StoryLang {
  const params = new URLSearchParams(window.location.search);
  const qLang = params.get("lang")?.toLowerCase();
  if (qLang === "en") return "en";
  if (qLang === "ro") return "ro";
  const clean = window.location.pathname.replace(/\/+$/, "").toLowerCase();
  return clean === "/story" ? "en" : "ro";
}

export function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameBoxRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<AlfInteractiveEngine | null>(null);
  const voiceEngineRef = useRef<AlfVoiceEngine | null>(null);
  const voiceToastTimerRef = useRef<number | null>(null);
  const lastVoiceActivityMsRef = useRef<number>(0);

  const [view, setView] = useState<"stage" | "story" | "voice">(detectInitialView);
  const [storyLang, setStoryLang] = useState<StoryLang>(detectStoryLangFromLocation);
  const [bundleData, setBundleData] = useState<RawRigBundle | null>(null);
  const [ready, setReady] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>({
    fps: 60,
    command: "sezi",
    commandLabel: "ȘEZI!",
    posture: "sit",
    distanceMeters: 0,
    facing: 1,
    commandsCount: 0,
    autoTrainer: false,
  });

  const [walkSpeed, setWalkSpeed] = useState(1.0);
  const [springIntensity, setSpringIntensity] = useState(1.0);
  const [showXRay, setShowXRay] = useState(false);
  const [autoTrainer, setAutoTrainer] = useState(false);
  const [farStyle, setFarStyle] = useState<FarPlaneStyle>("white_uniform");
  const [tactileOn, setTactileOn] = useState(true);
  const [gestureOnlyPreview, setGestureOnlyPreview] = useState(false);
  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);
  const [isMobilePortrait, setIsMobilePortrait] = useState(false);
  const [portraitBannerDismissed, setPortraitBannerDismissed] = useState(false);
  const [voiceActive, setVoiceActive] = useState(false);
  const [voiceLoading, setVoiceLoading] = useState(false);
  const [voiceNeedsResumeTap, setVoiceNeedsResumeTap] = useState(false);
  const [voiceHeardCmd, setVoiceHeardCmd] = useState<
    "pas" | "stop" | "sezi" | "culcat" | "bravo" | null
  >(null);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [showBrowserBreakout, setShowBrowserBreakout] = useState<boolean>(() =>
    isEmbeddedInAppBrowser()
  );
  const [copiedLink, setCopiedLink] = useState(false);

  // Inside embedded in-app browsers (LinkedIn, WhatsApp), attempt clipboard copy upfront on load
  useEffect(() => {
    if (!isEmbeddedInAppBrowser()) return;
    const cleanUrl = `${window.location.origin}${window.location.pathname}`;
    void copyUrlToClipboard(cleanUrl).then((ok) => {
      if (ok) setCopiedLink(true);
    });
  }, []);

  // Automatically detect mobile portrait orientation to recommend rotating to landscape
  useEffect(() => {
    const checkOrientation = () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      const portraitPhone = h > w * 1.05 && w < 768;
      setIsMobilePortrait(portraitPhone);
      if (!portraitPhone) {
        // Quietly reset the banner if the user rotated to landscape and returns to portrait later
        setPortraitBannerDismissed(false);
      }
    };
    checkOrientation();
    window.addEventListener("resize", checkOrientation);
    window.addEventListener("orientationchange", checkOrientation);
    return () => {
      window.removeEventListener("resize", checkOrientation);
      window.removeEventListener("orientationchange", checkOrientation);
    };
  }, []);

  useEffect(() => {
    const onPopState = () => {
      setView(detectInitialView());
      setStoryLang(detectStoryLangFromLocation());
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const navigateTo = useCallback(
    (target: "stage" | "story" | "voice", explicitLang?: StoryLang) => {
      const nextLang = explicitLang ?? storyLang;
      const nextUrl =
        target === "voice"
          ? "/voice-lab"
          : target === "story"
            ? nextLang === "en"
              ? "/story"
              : "/povestea"
            : "/";
      if (window.location.pathname !== nextUrl) {
        window.history.pushState({}, "", nextUrl);
      }
      if (explicitLang) {
        setStoryLang(explicitLang);
      }
      setMobileSheetOpen(false);
      setView(target);
      window.scrollTo(0, 0);
    },
    [storyLang]
  );

  const handleSwitchStoryLang = useCallback((nextLang: StoryLang) => {
    setStoryLang(nextLang);
    const nextUrl = nextLang === "en" ? "/story" : "/povestea";
    if (window.location.pathname !== nextUrl) {
      window.history.replaceState({}, "", nextUrl);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetchRigBundleOnce()
      .then((bundle) => {
        if (cancelled) return;
        setBundleData(bundle);
        engineRef.current = new AlfInteractiveEngine(bundle);
        setReady(true);
      })
      .catch((err: unknown) => {
        rigBundlePromise = null;
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Pre-warm the KWS WASM Worker in the background on the main stage so tapping Mic is instant
  useEffect(() => {
    if (view !== "stage") return;
    const voice = new AlfVoiceEngine({ commandThreshold: 0.84 });
    voiceEngineRef.current = voice;

    // Defer WASM preload 400 ms on real browsers so initial rig render stays priority #1
    // (skip background preload inside embedded WebViews like LinkedIn where mic is blocked)
    const warmupTimer = isEmbeddedInAppBrowser()
      ? 0
      : window.setTimeout(() => {
          void voice.ensureWorkerInitialized().catch(() => {});
        }, 400);

    const unsubReflex = voice.onAttentionReflex(() => {
      lastVoiceActivityMsRef.current = performance.now();
      engineRef.current?.triggerAttentionReflex(1.15);
    });

    const unsubCmd = voice.onCommand((ev: VoiceCommandEvent) => {
      lastVoiceActivityMsRef.current = performance.now();
      const eng = engineRef.current;
      if (!eng) return;
      eng.dismissOnboarding();

      if (ev.command === "sezi") {
        eng.issueCommand("sezi", false, false, false);
      } else if (ev.command === "culcat") {
        eng.issueCommand("culcat", false, false, false);
      } else if (ev.command === "pas") {
        eng.issueCommand("la_pas", false, false, false);
      } else if (ev.command === "stop") {
        eng.issueCommand("stop", false, false, false);
      } else if (ev.command === "bravo") {
        eng.giveTreat();
        eng.triggerAttentionReflex(1.0 + ev.prosody.enthusiasm * 0.8);
      }

      setAutoTrainer(false);
      setVoiceHeardCmd(ev.command);
      if (voiceToastTimerRef.current) window.clearTimeout(voiceToastTimerRef.current);
      voiceToastTimerRef.current = window.setTimeout(() => setVoiceHeardCmd(null), 1350);
    });

    const unsubErr = voice.onError((msg) => {
      setVoiceError(msg);
    });

    return () => {
      if (warmupTimer) window.clearTimeout(warmupTimer);
      unsubReflex();
      unsubCmd();
      unsubErr();
      if (voiceToastTimerRef.current) window.clearTimeout(voiceToastTimerRef.current);
      engineRef.current?.setVoiceCaptureContext(false, null);
      voice.dispose();
      voiceEngineRef.current = null;
      setVoiceActive(false);
    };
  }, [view]);

  const handleToggleVoice = useCallback(async () => {
    const voice = voiceEngineRef.current;
    const eng = engineRef.current;
    if (!voice || voice.isStarting) return;
    setVoiceError(null);

    if (voice.isRunning) {
      eng?.setVoiceCaptureContext(false, null);
      await voice.stop();
      setVoiceActive(false);
      setVoiceNeedsResumeTap(false);
      setVoiceHeardCmd(null);
      return;
    }

    if (voice.needsGestureResume) {
      const ok = await voice.resumeAfterPermission();
      if (ok) {
        lastVoiceActivityMsRef.current = performance.now();
        eng?.setVoiceCaptureContext(true, voice.audioContext);
        eng?.dismissOnboarding();
        eng?.triggerAttentionReflex(1.0);
        setVoiceNeedsResumeTap(false);
        setVoiceActive(true);
        return;
      }
    }

    // Proactively intercept known embedded WebViews (LinkedIn, WhatsApp, Instagram):
    // copy the clean URL straight to clipboard on this user tap and show instructions!
    if (isEmbeddedInAppBrowser()) {
      const cleanUrl = `${window.location.origin}${window.location.pathname}`;
      void copyUrlToClipboard(cleanUrl).then((ok) => {
        if (ok) setCopiedLink(true);
      });
      setShowBrowserBreakout(true);
      return;
    }

    setVoiceNeedsResumeTap(false);
    setVoiceLoading(true);
    // Close any playback-only AudioContext and set "play-and-record" synchronously BEFORE getUserMedia!
    eng?.setVoiceCaptureContext(true, null);
    try {
      const status = await voice.start();
      if (status === "needs-gesture") {
        setVoiceNeedsResumeTap(true);
        setVoiceActive(false);
        return;
      }
      lastVoiceActivityMsRef.current = performance.now();
      eng?.setVoiceCaptureContext(true, voice.audioContext);
      eng?.dismissOnboarding();
      eng?.triggerAttentionReflex(1.0);
      setVoiceActive(true);
    } catch (err) {
      eng?.setVoiceCaptureContext(false, null);
      setVoiceActive(false);
      setVoiceNeedsResumeTap(false);
      if (err instanceof MicPermissionBlockedError) {
        const cleanUrl = `${window.location.origin}${window.location.pathname}`;
        void copyUrlToClipboard(cleanUrl).then((ok) => {
          if (ok) setCopiedLink(true);
        });
        setShowBrowserBreakout(true);
      } else {
        setVoiceError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setVoiceLoading(false);
    }
  }, []);
  // Auto-stop open microphone after 90 seconds of silence so battery & iOS WakeLock are respected
  useEffect(() => {
    if (!voiceActive) return;
    const timer = window.setInterval(() => {
      if (performance.now() - lastVoiceActivityMsRef.current >= 90_000) {
        const voice = voiceEngineRef.current;
        if (voice?.isRunning) {
          engineRef.current?.setVoiceCaptureContext(false, null);
          void voice.stop();
          setVoiceActive(false);
          setVoiceHeardCmd(null);
        }
      }
    }, 5000);
    return () => window.clearInterval(timer);
  }, [voiceActive]);

  const sendCommand = useCallback((cmd: CommandId) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.haptics.unlockFromUserGesture(true);
    eng.issueCommand(cmd, false, true);
    setAutoTrainer(false);
    setTelemetry((prev) => ({ ...prev, command: cmd, autoTrainer: false }));
  }, []);

  const handleFlip = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.haptics.unlockFromUserGesture(true);
    eng.flipDirection(true);
    setTelemetry((prev) => ({ ...prev, facing: eng.facing }));
  }, []);

  const handleTreat = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.haptics.unlockFromUserGesture(true);
    eng.giveTreat();
  }, []);

  const handleToggleXRay = useCallback(() => {
    setShowXRay((prev) => {
      const next = !prev;
      if (engineRef.current) engineRef.current.showXRay = next;
      return next;
    });
  }, []);

  const handleToggleAuto = useCallback(() => {
    setAutoTrainer((prev) => {
      const next = !prev;
      if (engineRef.current) engineRef.current.autoTrainer = next;
      return next;
    });
  }, []);

  const handleToggleTactile = useCallback(() => {
    setTactileOn((prev) => {
      const next = !prev;
      if (engineRef.current) {
        engineRef.current.haptics.enabled = next;
        if (next) engineRef.current.haptics.unlockFromUserGesture(true);
      }
      return next;
    });
  }, []);

  const handleSetFarStyle = useCallback((st: FarPlaneStyle) => {
    setFarStyle(st);
    if (engineRef.current) engineRef.current.farPlaneStyle = st;
  }, []);

  const cycleFarStyle = useCallback(() => {
    setFarStyle((prev) => {
      const order: FarPlaneStyle[] = ["shaded", "white_soft", "white_uniform"];
      const next = order[(order.indexOf(prev) + 1) % order.length];
      if (engineRef.current) engineRef.current.farPlaneStyle = next;
      return next;
    });
  }, []);

  // Direct pointer / touch events on the stage ("Handler's Hand")
  const toLocalCoords = (e: ReactPointerEvent<HTMLCanvasElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  };

  const onCanvasPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const [px, py] = toLocalCoords(e);
    engineRef.current?.handlePointerDown(px, py);
  };

  const onCanvasPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const [px, py] = toLocalCoords(e);
    engineRef.current?.handlePointerMove(px, py);
  };

  const onCanvasPointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const [px, py] = toLocalCoords(e);
    engineRef.current?.handlePointerUp(px, py);
  };

  useEffect(() => {
    if (view !== "stage") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const k = e.key.toLowerCase();
      if (k === "1" || k === "w") sendCommand("la_pas");
      else if (k === "2" || k === " ") {
        e.preventDefault();
        sendCommand("stop");
      } else if (k === "3" || k === "s") sendCommand("sezi");
      else if (k === "4" || k === "d") sendCommand("culcat");
      else if (k === "5") sendCommand("pe_loc");
      else if (k === "f" || k === "arrowleft" || k === "arrowright") handleFlip();
      else if (k === "r" || k === "6") handleTreat();
      else if (k === "x") handleToggleXRay();
      else if (k === "v") cycleFarStyle();
      else if (k === "escape") setMobileSheetOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [view, sendCommand, handleFlip, handleTreat, handleToggleXRay, cycleFarStyle]);

  useEffect(() => {
    if (!ready || view !== "stage") return;
    let rafId = 0;
    let lastTs = performance.now();
    let uiTick = 0;

    const loop = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;

      const eng = engineRef.current;
      const canvas = canvasRef.current;
      const box = frameBoxRef.current;
      if (eng && canvas && box) {
        const snap = eng.step(dt);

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
          eng.renderToCanvas(ctx, cssW, cssH);
          ctx.restore();
        }

        uiTick += 1;
        if (uiTick % 8 === 0) {
          setTelemetry(snap);
          setAutoTrainer(snap.autoTrainer);
        }
      }

      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [ready, view]);

  if (view === "voice") {
    return (
      <Suspense fallback={<div className="story-shell" />}>
        <VoiceLabPage bundle={bundleData} onOpenStage={() => navigateTo("stage")} />
      </Suspense>
    );
  }

  if (view === "story") {
    return (
      <StoryPage
        bundle={bundleData}
        lang={storyLang}
        onSwitchLang={handleSwitchStoryLang}
        onOpenStage={() => navigateTo("stage")}
      />
    );
  }

  const controlsContent = (
    <>
      <section className="panel-card">
        <h2 className="panel-heading">Comenzi Dresor</h2>
        <div className="commands-grid">
          {COMMAND_BUTTONS.map((btn) => {
            const active = telemetry.command === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                className={`cmd-btn${active ? " is-active" : ""}${
                  btn.fullWidth ? " span-full" : ""
                }`}
                onClick={() => {
                  sendCommand(btn.id);
                  setMobileSheetOpen(false);
                }}
              >
                <span>{btn.label}</span>
                <kbd className="kbd-tag desktop-only">{btn.keyHint}</kbd>
              </button>
            );
          })}
        </div>

        <div className="utility-row">
          <button type="button" className="action-btn" onClick={handleFlip}>
            <span>Întoarce ({telemetry.facing === 1 ? "→" : "←"})</span>
            <kbd className="kbd-tag desktop-only">F</kbd>
          </button>
          <button
            type="button"
            className="action-btn treat-btn"
            onClick={() => {
              handleTreat();
              setMobileSheetOpen(false);
            }}
          >
            <span>Bravo! Recompensă</span>
            <kbd className="kbd-tag desktop-only">R</kbd>
          </button>
        </div>
      </section>

      <section className="panel-card">
        <h2 className="panel-heading">Moduri &amp; Fizică Live</h2>
        <div className="toggles-stack">
          <button
            type="button"
            data-voice-trigger="true"
            className={`toggle-chip${voiceActive ? " is-on-tactile" : ""}`}
            disabled={voiceLoading}
            onClick={() => {
              setMobileSheetOpen(false);
              void handleToggleVoice();
            }}
          >
            <span>Voce în română (Beta): Pas · Stop · Șezi · Culcat · Bravo</span>
            <span>{voiceLoading ? "SE ÎNCARCĂ…" : voiceActive ? "ASCULT" : "OPRIT"}</span>
          </button>

          <button
            type="button"
            className={`toggle-chip${tactileOn ? " is-on-tactile" : ""}`}
            onClick={handleToggleTactile}
          >
            <span>Feedback Haptic &amp; Audio-Tactil</span>
            <span>{tactileOn ? "ACTIV" : "OPRIT"}</span>
          </button>

          <button
            type="button"
            className={`toggle-chip${autoTrainer ? " is-on-auto" : ""}`}
            onClick={handleToggleAuto}
          >
            <span>Auto-Dresor (antrenament autonom)</span>
            <span>{autoTrainer ? "ACTIV" : "OPRIT"}</span>
          </button>

          <button
            type="button"
            className={`toggle-chip${showXRay ? " is-on-xray" : ""}`}
            onClick={handleToggleXRay}
          >
            <span>Schelet 24 oase (vedere X-Ray)</span>
            <kbd className="kbd-tag">{showXRay ? "ON" : "X"}</kbd>
          </button>
        </div>

        <div className="slider-group">
          <div className="slider-label-row">
            <span>Picioare &amp; ureche plan secund</span>
            <kbd className="kbd-tag desktop-only">V</kbd>
          </div>
          <div className="seg-group" role="group" aria-label="Stil plan secund">
            {(
              [
                ["shaded", "Bej umbrit"],
                ["white_soft", "Alb + gri"],
                ["white_uniform", "Alb + negru"],
              ] as [FarPlaneStyle, string][]
            ).map(([stId, stLbl]) => (
              <button
                key={stId}
                type="button"
                className={`seg-btn${farStyle === stId ? " is-selected" : ""}`}
                onClick={() => handleSetFarStyle(stId)}
              >
                {stLbl}
              </button>
            ))}
          </div>
        </div>

        <div className="slider-group">
          <div className="slider-label-row">
            <label htmlFor="speed-range">Ritm la pas</label>
            <span>{walkSpeed.toFixed(2)}x</span>
          </div>
          <input
            id="speed-range"
            className="range-input"
            type="range"
            min="0.70"
            max="1.40"
            step="0.05"
            value={walkSpeed}
            onChange={(e) => {
              const v = Number(e.target.value);
              setWalkSpeed(v);
              if (engineRef.current) engineRef.current.walkSpeedMul = v;
            }}
          />
        </div>

        <div className="slider-group">
          <div className="slider-label-row">
            <label htmlFor="spring-range">Elasticitate coadă, urechi &amp; blană</label>
            <span>{springIntensity.toFixed(2)}x</span>
          </div>
          <input
            id="spring-range"
            className="range-input"
            type="range"
            min="0.00"
            max="1.80"
            step="0.05"
            value={springIntensity}
            onChange={(e) => {
              const v = Number(e.target.value);
              setSpringIntensity(v);
              if (engineRef.current) engineRef.current.springIntensity = v;
            }}
          />
        </div>

        <p className="school-credit-note">
          Alf a învățat comenzile în română la{" "}
          <a href="https://academia-canina.ro" target="_blank" rel="noreferrer">
            Academia Canină
          </a>
          .
        </p>
      </section>
    </>
  );

  return (
    <div className={`studio-shell${gestureOnlyPreview ? " is-mobile-preview" : ""}`}>
      <header className="studio-header">
        <div className="brand-block">
          <h1 className="brand-title">Alf</h1>
          <span className="brand-subtitle desktop-only">
            Studio Interactiv · Luring cu degetul, gesturi din mână &amp; haptics live
          </span>
        </div>

        <div className="telemetry-strip" aria-label="Telemetrie și moduri rapide">
          <span className="metric-pill">
            <strong>{POSTURE_RO[telemetry.posture] ?? telemetry.posture}</strong>
          </span>
          <span className="metric-pill">
            <strong>{telemetry.distanceMeters.toFixed(1)} m</strong>
          </span>
          <span className="metric-pill desktop-only">
            Motor: <strong>{telemetry.fps} FPS</strong>
          </span>

          <button
            type="button"
            data-voice-trigger="true"
            className={`top-pill-btn${voiceActive ? " is-active-pill" : ""}`}
            disabled={voiceLoading}
            onClick={() => void handleToggleVoice()}
            title="Pornește/oprește comenzile vocale hands-free (Șezi, Culcat, Pas, Stop, Bravo)"
          >
            {voiceLoading && <span className="mic-spinner" aria-hidden="true" />}
            <span>{voiceLoading ? "Se încarcă…" : voiceActive ? "● Voce ON" : "Voce"}</span>
            <span className="mic-beta-tag">BETA</span>
          </button>

          <button
            type="button"
            className={`top-pill-btn${tactileOn ? " is-active-pill" : ""}`}
            onClick={handleToggleTactile}
            title="Activează/oprește vibrațiile haptice și sunetul tactil"
          >
            {tactileOn ? "Tactil ON" : "Tactil OFF"}
          </button>

          <a
            href="/povestea"
            className="top-pill-btn story-pill-link"
            onClick={(e) => {
              e.preventDefault();
              navigateTo("story");
            }}
          >
            Povestea proiectului
          </a>

          <button
            type="button"
            className={`top-pill-btn desktop-only-inline${
              gestureOnlyPreview ? " is-active-pill" : ""
            }`}
            onClick={() => setGestureOnlyPreview((p) => !p)}
          >
            {gestureOnlyPreview ? "Mod Studio" : "Full-Screen Curat"}
          </button>
        </div>
      </header>

      <main className="stage-grid">
        <section className="canvas-frame" ref={frameBoxRef} aria-label="Scena interactivă a lui Alf">
          {loadError ? (
            <div className="loading-box">Eroare la încărcarea rig-ului: {loadError}</div>
          ) : !ready ? (
            <div className="loading-box">Se încarcă geometria vectorială a lui Alf…</div>
          ) : (
            <>
              <canvas
                ref={canvasRef}
                className="alf-canvas"
                onPointerDown={onCanvasPointerDown}
                onPointerMove={onCanvasPointerMove}
                onPointerUp={onCanvasPointerUp}
                onPointerCancel={onCanvasPointerUp}
              />

              <button
                type="button"
                data-voice-trigger="true"
                className={`minimal-mic-btn${voiceActive ? " is-listening" : ""}${
                  voiceLoading ? " is-loading" : ""
                }`}
                disabled={voiceLoading}
                onClick={() => void handleToggleVoice()}
                aria-label={
                  voiceLoading
                    ? "Se pregătește microfonul…"
                    : voiceActive
                      ? "Oprește microfonul"
                      : "Pornește comenzile vocale (experimental Beta)"
                }
                aria-pressed={voiceActive}
                title={
                  voiceActive
                    ? "Microfon activ: spune Pas, Stop, Șezi, Culcat, Bravo"
                    : "Pornește comenzile vocale (Beta)"
                }
              >
                {voiceLoading ? (
                  <span className="mic-spinner" aria-hidden="true" />
                ) : (
                  <svg
                    width="17"
                    height="17"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.1"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <rect x="9" y="2" width="6" height="12" rx="3" />
                    <path d="M5 10a7 7 0 0 0 14 0" />
                    <line x1="12" y1="17" x2="12" y2="21" />
                    <line x1="8" y1="21" x2="16" y2="21" />
                  </svg>
                )}
                {(voiceLoading || voiceActive) && (
                  <span className="minimal-mic-label">
                    {voiceLoading ? "Se încarcă…" : "Ascult"}
                  </span>
                )}
                <span className="mic-beta-tag">BETA</span>
              </button>

              {voiceActive && (
                <div
                  className="voice-words-pill"
                  role="status"
                  aria-label="Comenzi vocale disponibile în română"
                >
                  <span className="voice-live-dot" aria-hidden="true" />
                  <span className="voice-words-prefix">În română:</span>
                  <div className="voice-words-list">
                    {VOICE_WORDS_GUIDE.map((w) => (
                      <span
                        key={w.id}
                        className={`voice-word-chip${voiceHeardCmd === w.id ? " is-heard" : ""}`}
                      >
                        {w.label}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {voiceError && (
                <div className="stage-voice-error" role="alert">
                  {voiceError}
                </div>
              )}

              {voiceLoading && (
                <div
                  className="centered-stage-popup is-loading-card"
                  role="status"
                  aria-live="polite"
                >
                  <span className="mic-spinner is-large-spinner" aria-hidden="true" />
                  <div className="centered-popup-text">
                    <strong>Pregătesc microfonul…</strong>
                    <span>Pornesc motorul vocal și verific semnalul audio.</span>
                  </div>
                </div>
              )}

              {voiceNeedsResumeTap && !voiceLoading && !voiceActive && (
                <div
                  className="centered-stage-popup"
                  role="dialog"
                  aria-label="Activează ascultarea"
                >
                  <div className="centered-popup-text">
                    <strong>Microfonul este pregătit</strong>
                    <span>
                      Apasă mai jos ca să pornești ascultarea pentru „Pas”, „Stop”, „Șezi”,
                      „Culcat” și „Bravo”.
                    </span>
                  </div>
                  <div className="centered-popup-actions">
                    <button
                      type="button"
                      data-voice-trigger="true"
                      className="advisor-dismiss-btn is-forest"
                      onClick={() => void handleToggleVoice()}
                    >
                      Începe ascultarea
                    </button>
                  </div>
                </div>
              )}

              {showBrowserBreakout && (() => {
                const cleanUrl = `${window.location.origin}${window.location.pathname}`;
                const shortHost = window.location.host + (window.location.pathname === "/" ? "" : window.location.pathname);
                return (
                  <div
                    className="centered-stage-popup"
                    role="dialog"
                    aria-modal="true"
                    aria-label="Deschide într-un browser nou"
                  >
                    <div className="centered-popup-text">
                      <strong>
                        {copiedLink
                          ? "Am pus linkul în clipboard!"
                          : "Deschide linkul într-un browser nou"}
                      </strong>
                      <span>
                        {copiedLink
                          ? `Fereastra internă din LinkedIn / WhatsApp blochează microfonul. Deschide te rog Safari sau Chrome și dă Paste la ${shortHost}.`
                          : `Fereastra internă din LinkedIn / WhatsApp blochează microfonul. Apasă mai jos ca să-ți copiem ${shortHost} în clipboard, apoi deschide-l într-un browser nou.`}
                      </span>
                    </div>
                    <div className="centered-popup-actions">
                      <button
                        type="button"
                        className={`advisor-dismiss-btn popup-link-btn${copiedLink ? " is-forest" : ""}`}
                        onClick={() => {
                          void copyUrlToClipboard(cleanUrl).then((ok) => {
                            if (ok) setCopiedLink(true);
                          });
                        }}
                      >
                        {copiedLink
                          ? `✓ Copiat în clipboard (${shortHost})`
                          : `Copiază linkul (${shortHost})`}
                      </button>
                      <button
                        type="button"
                        className="popup-secondary-btn"
                        onClick={() => setShowBrowserBreakout(false)}
                      >
                        Continuă aici fără voce
                      </button>
                    </div>
                  </div>
                );
              })()}

              <button
                type="button"
                className="minimal-menu-btn"
                onClick={() => setMobileSheetOpen(true)}
                aria-label="Deschide reglaje și comenzi"
                aria-expanded={mobileSheetOpen}
                title="Reglaje"
              >
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <circle cx="5" cy="12" r="1.5" fill="currentColor" />
                  <circle cx="12" cy="12" r="1.5" fill="currentColor" />
                  <circle cx="19" cy="12" r="1.5" fill="currentColor" />
                </svg>
              </button>

              {isMobilePortrait &&
                !portraitBannerDismissed &&
                !voiceActive &&
                !voiceLoading &&
                !voiceNeedsResumeTap &&
                !showBrowserBreakout && (
                <div className="landscape-advisor" role="status">
                  <svg
                    className="rotate-phone-icon"
                    width="28"
                    height="28"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <rect x="6" y="3" width="12" height="18" rx="2.5" />
                    <path d="M12 18h.01" />
                  </svg>
                  <div className="landscape-advisor-text">
                    <strong>Rotește telefonul în Landscape</strong>
                    <span>Pe orizontală ai toată pista deschisă în fața lui Alf pentru luring.</span>
                  </div>
                  <button
                    type="button"
                    className="advisor-dismiss-btn"
                    onClick={() => setPortraitBannerDismissed(true)}
                  >
                    OK
                  </button>
                </div>
              )}
            </>
          )}
        </section>

        <aside className="control-sidebar" aria-label="Panou de comenzi dresor">
          {controlsContent}
        </aside>
      </main>

      {mobileSheetOpen && (
        <div
          className="sheet-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Reglaje și comenzi"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMobileSheetOpen(false);
          }}
        >
          <div className="sheet-drawer">
            <div className="sheet-header">
              <strong>Comenzi &amp; Reglaje Motor</strong>
              <div className="sheet-header-actions">
                <a
                  href="/povestea"
                  className="top-pill-btn story-pill-link"
                  onClick={(e) => {
                    e.preventDefault();
                    navigateTo("story");
                  }}
                >
                  Povestea
                </a>
                {gestureOnlyPreview && (
                  <button
                    type="button"
                    className="top-pill-btn"
                    onClick={() => {
                      setGestureOnlyPreview(false);
                      setMobileSheetOpen(false);
                    }}
                  >
                    Mod Studio
                  </button>
                )}
                <button
                  type="button"
                  className="top-pill-btn"
                  onClick={() => setMobileSheetOpen(false)}
                >
                  Închide
                </button>
              </div>
            </div>
            <div className="sheet-body">{controlsContent}</div>
          </div>
        </div>
      )}
    </div>
  );
}
