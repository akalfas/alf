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
import { ReviewStoryPage } from "./story/ReviewStoryPage";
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

const STAGE_COMMANDS: { id: CommandId; label: string }[] = [
  { id: "la_pas", label: "La pas" },
  { id: "sezi", label: "Șezi" },
  { id: "culcat", label: "Culcat" },
  { id: "stop", label: "Stop" },
];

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

type AppView = "stage" | "story" | "review" | "voice";

function isStoryPath(pathname: string): boolean {
  const clean = pathname.replace(/\/+$/, "").toLowerCase();
  return clean === "/povestea" || clean === "/story";
}

function isReviewPath(pathname: string): boolean {
  const clean = pathname.replace(/\/+$/, "").toLowerCase();
  return (
    clean === "/sub-capota" ||
    clean === "/under-the-hood" ||
    clean === "/story-review" ||
    clean === "/review"
  );
}

function isVoiceLabPath(pathname: string): boolean {
  const clean = pathname.replace(/\/+$/, "").toLowerCase();
  return clean === "/voice-lab" || clean === "/voice";
}

function detectInitialView(): AppView {
  if (isVoiceLabPath(window.location.pathname)) return "voice";
  if (isReviewPath(window.location.pathname)) return "review";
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
  return clean === "/story" || clean === "/under-the-hood" || clean === "/story-review"
    ? "en"
    : "ro";
}

export function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sparkCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameBoxRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<AlfInteractiveEngine | null>(null);
  const voiceEngineRef = useRef<AlfVoiceEngine | null>(null);
  const voiceToastTimerRef = useRef<number | null>(null);
  const lastVoiceActivityMsRef = useRef<number>(0);

  const [view, setView] = useState<AppView>(detectInitialView);
  const [storyLang, setStoryLang] = useState<StoryLang>(detectStoryLangFromLocation);
  const [bundleData, setBundleData] = useState<RawRigBundle | null>(null);
  const [ready, setReady] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>({
    fps: 60,
    command: "sezi",
    posture: "sit",
    facing: 1,
    autoTrainer: false,
  });

  const [walkSpeed, setWalkSpeed] = useState(1.0);
  const [springIntensity, setSpringIntensity] = useState(1.0);
  const [showXRay, setShowXRay] = useState(false);
  const [autoTrainer, setAutoTrainer] = useState(false);
  const [farStyle, setFarStyle] = useState<FarPlaneStyle>("white_uniform");
  const [tactileOn, setTactileOn] = useState(true);
  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);
  const [isDevMode] = useState<boolean>(
    () => new URLSearchParams(window.location.search).get("dev") === "1"
  );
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
  const [effortTooltip, setEffortTooltip] = useState<string>(
    "Timp real de calcul (scară logaritmică): ~35 ms/s (96% în repaus)"
  );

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

  useEffect(() => {
    if (view === "story") {
      document.title =
        storyLang === "en"
          ? "Alf, Part 1: Turning a street clip into a live 2D dog"
          : "Alf, Partea 1: De la o filmare pe stradă la un desen viu";
    } else if (view === "review") {
      document.title =
        storyLang === "en"
          ? "Part 2 of Alf: Four pixels vs. four megabytes"
          : "Alf, Partea 2: Patru pixeli pe labă vs. patru megabytes";
    } else if (view === "voice") {
      document.title = "Alf — Voice Lab (Cot la Cot)";
    } else {
      document.title = "Alf — Dresaj interactiv 2D (Cot la Cot)";
    }
  }, [view, storyLang]);

  const navigateTo = useCallback(
    (target: AppView, explicitLang?: StoryLang) => {
      const nextLang = explicitLang ?? storyLang;
      const nextUrl =
        target === "voice"
          ? "/voice-lab"
          : target === "review"
            ? nextLang === "en"
              ? "/under-the-hood"
              : "/sub-capota"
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

  const handleSwitchStoryLang = useCallback(
    (nextLang: StoryLang) => {
      setStoryLang(nextLang);
      const nextUrl =
        view === "review"
          ? nextLang === "en"
            ? "/under-the-hood"
            : "/sub-capota"
          : nextLang === "en"
            ? "/story"
            : "/povestea";
      if (window.location.pathname !== nextUrl) {
        window.history.replaceState({}, "", nextUrl);
      }
    },
    [view]
  );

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
      else if (k === "2" || k === "s") sendCommand("sezi");
      else if (k === "3" || k === "d") sendCommand("culcat");
      else if (k === "4" || k === " ") {
        e.preventDefault();
        sendCommand("stop");
      } else if (k === "f" || k === "arrowleft" || k === "arrowright") handleFlip();
      else if (k === "r") handleTreat();
      else if (isDevMode && k === "x") handleToggleXRay();
      else if (isDevMode && k === "v") cycleFarStyle();
      else if (k === "escape") setMobileSheetOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [view, isDevMode, sendCommand, handleFlip, handleTreat, handleToggleXRay, cycleFarStyle]);

  useEffect(() => {
    if (!ready || view !== "stage") return;
    let rafId = 0;
    let lastTs = performance.now();
    let uiTick = 0;

    // 36-sample sliding timeseries (200 ms per sample = 7.2s history) on a log10 scale [0.5%..100%]
    const SPARK_LEN = 36;
    const LOG_MIN = Math.log10(0.005); // 0.5% floor -> 0.0
    const LOG_SPAN = -LOG_MIN; // log10(1.0) - log10(0.005) = 2.30103 decades
    const sparkHistory = new Float32Array(SPARK_LEN);
    sparkHistory.fill(0.032);
    let sparkHead = 0;
    let bucketStartMs = performance.now();
    let bucketRenderWorkMs = 0;
    let summaryTick = 0;

    const toLogNorm = (duty: number): number => {
      const clamped = Math.max(0.005, Math.min(1.0, duty));
      return (Math.log10(clamped) - LOG_MIN) / LOG_SPAN;
    };

    const dutyToColors = (duty: number): { stroke: string; fill: string } => {
      // Smooth green (<15%) -> amber (~32%) -> red (>=55%) color ramp
      const lerp = (a: number, b: number, t: number) => Math.round(a + (b - a) * t);
      let r: number;
      let g: number;
      let b: number;
      if (duty <= 0.15) {
        const t = Math.max(0, duty / 0.15) * 0.25;
        r = lerp(45, 72, t);
        g = lerp(125, 132, t);
        b = lerp(74, 64, t);
      } else if (duty <= 0.35) {
        const t = (duty - 0.15) / 0.20;
        r = lerp(58, 198, t);
        g = lerp(128, 125, t);
        b = lerp(68, 28, t);
      } else {
        const t = Math.min(1, (duty - 0.35) / 0.25);
        r = lerp(198, 196, t);
        g = lerp(125, 52, t);
        b = lerp(28, 40, t);
      }
      return {
        stroke: `rgb(${r}, ${g}, ${b})`,
        fill: `rgba(${r}, ${g}, ${b}, 0.16)`,
      };
    };

    const drawSparkline = () => {
      const sc = sparkCanvasRef.current;
      if (!sc) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = 74;
      const h = 20;
      if (sc.width !== Math.round(w * dpr) || sc.height !== Math.round(h * dpr)) {
        sc.width = Math.round(w * dpr);
        sc.height = Math.round(h * dpr);
      }
      const sctx = sc.getContext("2d");
      if (!sctx) return;

      sctx.save();
      sctx.scale(dpr, dpr);
      sctx.clearRect(0, 0, w, h);

      // Faint log10 reference hairlines at 10% and 50% load
      sctx.strokeStyle = "rgba(140, 128, 110, 0.20)";
      sctx.lineWidth = 1;
      sctx.setLineDash([2, 2]);
      for (const refDuty of [0.1, 0.5]) {
        const ry = h - 2 - toLogNorm(refDuty) * (h - 4);
        sctx.beginPath();
        sctx.moveTo(0, ry);
        sctx.lineTo(w, ry);
        sctx.stroke();
      }
      sctx.setLineDash([]);

      // Color reflects recent 4-bucket mean load (green -> amber -> red)
      let recentMean = 0;
      for (let k = 0; k < 4; k++) {
        recentMean += sparkHistory[(sparkHead - 1 - k + SPARK_LEN) % SPARK_LEN];
      }
      recentMean *= 0.25;
      const palette = dutyToColors(recentMean);

      const stepX = (w - 4) / (SPARK_LEN - 1);
      let lastPx = 0;
      let lastPy = h - 2;
      sctx.beginPath();
      for (let i = 0; i < SPARK_LEN; i++) {
        const val = sparkHistory[(sparkHead + i) % SPARK_LEN];
        const norm = toLogNorm(val);
        const px = 1.5 + i * stepX;
        const py = h - 2 - norm * (h - 4);
        if (i === 0) sctx.moveTo(px, py);
        else sctx.lineTo(px, py);
        lastPx = px;
        lastPy = py;
      }

      sctx.strokeStyle = palette.stroke;
      sctx.lineWidth = 1.5;
      sctx.lineJoin = "round";
      sctx.lineCap = "round";
      sctx.stroke();

      // Soft area tint down to baseline
      sctx.lineTo(lastPx, h);
      sctx.lineTo(1.5, h);
      sctx.closePath();
      sctx.fillStyle = palette.fill;
      sctx.fill();

      // Crisp leading-edge point ("now") on the right end of the sliding trace
      sctx.beginPath();
      sctx.arc(lastPx, lastPy, 1.8, 0, Math.PI * 2);
      sctx.fillStyle = palette.stroke;
      sctx.fill();
      sctx.restore();
    };

    drawSparkline();

    const loop = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;

      const eng = engineRef.current;
      const canvas = canvasRef.current;
      const box = frameBoxRef.current;
      if (eng && canvas && box) {
        const tWork0 = performance.now();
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
        bucketRenderWorkMs += performance.now() - tWork0;

        const bucketElapsed = now - bucketStartMs;
        if (bucketElapsed >= 200) {
          const workerMs = voiceEngineRef.current?.consumeAccumulatedWorkMs() ?? 0;
          const totalWorkMs = bucketRenderWorkMs + workerMs;
          const dutyRatio = Math.min(1, totalWorkMs / Math.max(1, bucketElapsed));
          sparkHistory[sparkHead] = dutyRatio;
          sparkHead = (sparkHead + 1) % SPARK_LEN;
          bucketStartMs = now;
          bucketRenderWorkMs = 0;
          drawSparkline();

          summaryTick += 1;
          if (summaryTick % 5 === 0) {
            let avgDuty = 0;
            for (let i = 0; i < 5; i++) {
              avgDuty += sparkHistory[(sparkHead - 1 - i + SPARK_LEN) % SPARK_LEN];
            }
            avgDuty *= 0.2;
            const msPerSec = Math.max(1, Math.round(avgDuty * 1000));
            const idlePct = Math.max(0, Math.min(99, Math.round((1 - avgDuty) * 100)));
            setEffortTooltip(
              `Scară logaritmică · ~${msPerSec} ms lucrați/s (${idlePct}% din timp în repaus)`
            );
          }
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
        onOpenPart2={() => navigateTo("review")}
      />
    );
  }

  if (view === "review") {
    return (
      <ReviewStoryPage
        bundle={bundleData}
        lang={storyLang}
        onSwitchLang={handleSwitchStoryLang}
        onOpenStage={() => navigateTo("stage")}
        onOpenPart1={() => navigateTo("story")}
      />
    );
  }

  const controlsContent = (
    <>
      <section className="panel-card">
        <h2 className="panel-heading">Comenzi în română</h2>
        <div className="commands-grid">
          {STAGE_COMMANDS.map((btn) => {
            const active = telemetry.command === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                className={`cmd-btn${active ? " is-active" : ""}`}
                onClick={() => {
                  sendCommand(btn.id);
                  setMobileSheetOpen(false);
                }}
              >
                <span>{btn.label}</span>
              </button>
            );
          })}
        </div>

        <div className="utility-row">
          <button type="button" className="action-btn" onClick={handleFlip}>
            <span>Întoarce ({telemetry.facing === 1 ? "→" : "←"})</span>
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
          </button>
        </div>

        <p className="school-credit-note">
          Alf a învățat comenzile în română la{" "}
          <a href="https://academia-canina.ro" target="_blank" rel="noreferrer">
            Academia Canină
          </a>
          .
        </p>
      </section>

      {isDevMode && (
        <section className="panel-card">
          <h2 className="panel-heading">Dev Lab (?dev=1)</h2>
          <div className="toggles-stack">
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
              <kbd className="kbd-tag">V</kbd>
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
        </section>
      )}
    </>
  );

  return (
    <div className={`studio-shell${isDevMode ? " is-dev-mode" : ""}`}>
      <header className="studio-header">
        <div className="brand-block">
          <h1 className="brand-title">Alf</h1>
          <span className="brand-subtitle">
            Ghidează-l cu mouse-ul pe potecă sau prin voce în română · școlit la{" "}
            <a href="https://academia-canina.ro" target="_blank" rel="noreferrer">
              Academia Canină
            </a>
          </span>
        </div>

        <div className="telemetry-strip">
          {isDevMode && (
            <>
              <span className="metric-pill">
                DEV · <strong>{telemetry.fps} FPS</strong>
              </span>
              <a
                href="/voice-lab"
                className="top-pill-btn story-pill-link"
                onClick={(e) => {
                  e.preventDefault();
                  navigateTo("voice");
                }}
              >
                Voice Lab
              </a>
            </>
          )}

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

              <a
                href="/povestea"
                className="mobile-story-link"
                onClick={(e) => {
                  e.preventDefault();
                  navigateTo("story");
                }}
              >
                Povestea
              </a>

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

              <div
                className="effort-spark-pill"
                title={effortTooltip}
                aria-label={effortTooltip}
              >
                <canvas
                  ref={sparkCanvasRef}
                  className="effort-spark-canvas"
                  aria-hidden="true"
                />
              </div>

              <div className="stage-command-dock" role="toolbar" aria-label="Comenzi rapide">
                {STAGE_COMMANDS.map((cmd) => (
                  <button
                    key={cmd.id}
                    type="button"
                    className={`dock-btn${telemetry.command === cmd.id ? " is-active" : ""}`}
                    onClick={() => sendCommand(cmd.id)}
                  >
                    {cmd.label}
                  </button>
                ))}
                <span className="dock-sep" aria-hidden="true" />
                <button
                  type="button"
                  className="dock-btn"
                  onClick={handleFlip}
                  title="Întoarce direcția (F)"
                >
                  Întoarce {telemetry.facing === 1 ? "→" : "←"}
                </button>
                <button
                  type="button"
                  className="dock-btn is-treat-dock"
                  onClick={handleTreat}
                  title="Oferă o recompensă (R)"
                >
                  Recompensă
                </button>
              </div>

              {isDevMode && (
                <button
                  type="button"
                  className="minimal-menu-btn"
                  onClick={() => setMobileSheetOpen(true)}
                  aria-label="Deschide Dev Lab"
                  aria-expanded={mobileSheetOpen}
                  title="Dev Lab"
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
              )}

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
      </main>

      {isDevMode && mobileSheetOpen && (
        <div
          className="sheet-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Comenzi pentru Alf"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMobileSheetOpen(false);
          }}
        >
          <div className="sheet-drawer">
            <div className="sheet-header">
              <strong>{isDevMode ? "Comenzi & Dev Lab" : "Comenzi pentru Alf"}</strong>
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
