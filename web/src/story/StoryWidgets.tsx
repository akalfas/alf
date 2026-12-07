import {
  PointerEvent as ReactPointerEvent,
  useEffect,
  useRef,
  useState,
} from "react";
import { AlfInteractiveEngine, CommandId, RawRigBundle } from "../engine/alfEngine";

type PinchMode = "compare" | "lbs" | "dqs";

export type StoryLang = "ro" | "en";

/**
 * Viewport-aware looping story video: reserves intrinsic aspect ratio up front so
 * layout never shifts, waits until the card approaches within 350 px of the viewport
 * before downloading the MP4 stream, and pauses decoding whenever scrolled out of view
 * or when the browser tab goes into the background.
 */
export function StoryVideo({
  src,
  width,
  height,
}: {
  src: string;
  width: number;
  height: number;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [shouldLoad, setShouldLoad] = useState(
    () => typeof window !== "undefined" && typeof IntersectionObserver === "undefined"
  );
  const inViewRef = useRef(false);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;

    const loadObserver = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setShouldLoad(true);
          loadObserver.disconnect();
        }
      },
      { rootMargin: "350px 0px" }
    );
    loadObserver.observe(el);

    const playObserver = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        inViewRef.current = entry.isIntersecting;
        if (entry.isIntersecting && !document.hidden) {
          void el.play().catch(() => {});
        } else {
          el.pause();
        }
      },
      { rootMargin: "80px 0px" }
    );
    playObserver.observe(el);

    const onVisibility = () => {
      if (document.hidden) {
        el.pause();
      } else if (inViewRef.current) {
        void el.play().catch(() => {});
      }
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      loadObserver.disconnect();
      playObserver.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, []);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !shouldLoad) return;
    if (inViewRef.current && !document.hidden) {
      void el.play().catch(() => {});
    }
  }, [shouldLoad]);

  return (
    <video
      ref={videoRef}
      className="story-video"
      src={shouldLoad ? src : undefined}
      preload={shouldLoad ? "auto" : "none"}
      width={width}
      height={height}
      style={{ aspectRatio: `${width} / ${height}` }}
      loop
      muted
      playsInline
    />
  );
}

/**
 * Interactive Widget #1: Real-time visual comparison of classic bone-blending
 * volume collapse at hock flexion ("skinny legs") vs. 2D anti-pinch compensation.
 */
export function AntiPinchWidget({ lang = "ro" }: { lang?: StoryLang }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const [bendDeg, setBendDeg] = useState(128);
  const [mode, setMode] = useState<PinchMode>("compare");
  const isEn = lang === "en";

  useEffect(() => {
    const canvas = canvasRef.current;
    const box = boxRef.current;
    if (!canvas || !box) return;

    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = box.clientWidth;
      const H = 260;
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, W, H);

      // Warm paper background
      ctx.fillStyle = "rgb(248, 245, 236)";
      ctx.fillRect(0, 0, W, H);

      // Subtle technical notebook grid
      ctx.strokeStyle = "rgba(182, 173, 156, 0.25)";
      ctx.lineWidth = 1;
      for (let gx = 28; gx < W; gx += 28) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, H);
        ctx.stroke();
      }
      for (let gy = 28; gy < H; gy += 28) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(W, gy);
        ctx.stroke();
      }

      // Two bones at rest (straight horizontal line: thigh/tibia -> metatarsus)
      const L0 = Math.min(106, W * 0.22);
      const jointX = W * 0.50;
      const jointY = H * 0.46;

      // Bone 0: enters from top-left toward the hock joint at ~-18°
      const ang0Rest = 0;
      const ang1Rest = 0;
      const baseAng = -0.32;
      const radBend = (bendDeg * Math.PI) / 180;

      const a0x = jointX - Math.cos(baseAng) * L0;
      const a0y = jointY - Math.sin(baseAng) * L0;
      const u0x = Math.cos(baseAng);
      const u0y = Math.sin(baseAng);
      const n0x = -u0y;
      const n0y = u0x;

      const ang1 = baseAng + radBend;
      const u1x = Math.cos(ang1);
      const u1y = Math.sin(ang1);
      const n1x = -u1y;
      const n1y = u1x;
      const b1x = jointX + u1x * (L0 * 0.92);
      const b1y = jointY + u1y * (L0 * 0.92);

      // Deform two vertex chains (upper and lower contour of the limb)
      const N = 44;
      const deformChain = (useAntiPinch: boolean, sideSign: 1 | -1): [number, number][] => {
        const pts: [number, number][] = [];
        for (let i = 0; i <= N; i++) {
          const s = (i / N) * 2 - 1; // -1 (bone 0 start) .. 0 (joint) .. +1 (bone 1 end)
          // Anatomical thickness: wider on the upper leg, sturdy at the hock, tapered toward the paw
          const halfThick = 25 - 7.5 * ((s + 1) * 0.5);
          const xRest = s * L0;
          const yRest = sideSign * halfThick;

          // Smooth C1 blend weight between the two bones across [-0.42, +0.42]
          const tRaw = Math.max(0, Math.min(1, (s + 0.42) / 0.84));
          const w1 = tRaw * tRaw * (3 - 2 * tRaw);
          const w0 = 1 - w1;

          // Rest-pose local coordinates (both bones lie along the X axis at rest: ang0Rest = ang1Rest = 0)
          const along0 = xRest + L0;
          const perp0 = yRest;
          const along1 = xRest;
          const perp1 = yRest;

          let invGamma = 1.0;
          if (useAntiPinch) {
            const dt0 = baseAng - ang0Rest;
            const dt1 = ang1 - ang1Rest;
            const zx = w0 * Math.cos(dt0) + w1 * Math.cos(dt1);
            const zy = w0 * Math.sin(dt0) + w1 * Math.sin(dt1);
            const gamma = Math.hypot(zx, zy);
            invGamma = Math.min(1.52, Math.max(1.0, 1.0 / Math.max(gamma, 0.66)));
          }

          const p0x = a0x + along0 * u0x + perp0 * invGamma * n0x;
          const p0y = a0y + along0 * u0y + perp0 * invGamma * n0y;
          const p1x = jointX + along1 * u1x + perp1 * invGamma * n1x;
          const p1y = jointY + along1 * u1y + perp1 * invGamma * n1y;

          pts.push([w0 * p0x + w1 * p1x, w0 * p0y + w1 * p1y]);
        }
        return pts;
      };

      const drawLimbShape = (
        useAntiPinch: boolean,
        fill: string,
        stroke: string,
        dashed: boolean,
        lineW: number
      ) => {
        const topPts = deformChain(useAntiPinch, -1);
        const botPts = deformChain(useAntiPinch, 1);

        ctx.save();
        if (dashed) ctx.setLineDash([5, 4]);
        ctx.fillStyle = fill;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lineW;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        ctx.beginPath();
        ctx.moveTo(topPts[0][0], topPts[0][1]);
        for (let i = 1; i < topPts.length; i++) ctx.lineTo(topPts[i][0], topPts[i][1]);
        for (let i = botPts.length - 1; i >= 0; i--) ctx.lineTo(botPts[i][0], botPts[i][1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      };

      if (mode === "lbs") {
        drawLimbShape(false, "rgb(249, 246, 238)", "rgb(184, 74, 39)", false, 3.0);
      } else if (mode === "dqs") {
        drawLimbShape(true, "rgb(249, 246, 238)", "rgb(38, 35, 32)", false, 3.2);
      } else {
        // Side-by-side overlay mode: draw the solid corrected shape + dashed pinched LBS contour inside!
        drawLimbShape(true, "rgb(249, 246, 238)", "rgb(38, 35, 32)", false, 3.2);
        drawLimbShape(false, "rgba(200, 90, 48, 0.14)", "rgb(194, 82, 43)", true, 2.2);
      }

      // Draw the 2 bones and the joint pivot
      ctx.strokeStyle = "rgb(31, 111, 235)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(a0x, a0y);
      ctx.lineTo(jointX, jointY);
      ctx.lineTo(b1x, b1y);
      ctx.stroke();

      for (const [jx, jy, r] of [
        [a0x, a0y, 4.5],
        [jointX, jointY, 6],
        [b1x, b1y, 4.5],
      ]) {
        ctx.fillStyle = "rgb(255, 255, 255)";
        ctx.strokeStyle = "rgb(31, 111, 235)";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(jx, jy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      // Subtle readout in the top-left corner (readable on narrow phones too)
      const pinchFactor = Math.cos(radBend * 0.5);
      const lostPct = Math.round((1 - pinchFactor) * 100);
      const fontPx = Math.max(12, Math.min(13.5, Math.floor(W * 0.036)));
      ctx.font = `600 ${fontPx}px "JetBrains Mono", monospace`;
      ctx.fillStyle = "rgb(92, 84, 73)";
      ctx.fillText(
        isEn
          ? `Without fix: -${lostPct}% width at ${bendDeg}°`
        : `Fără corecție: -${lostPct}% din grosime la ${bendDeg}°`,
        12,
        24
      );
      if (mode === "compare") {
        ctx.fillStyle = "rgb(184, 74, 39)";
        ctx.fillText(
          isEn
            ? `--- orange: the "shrunk in the wash" version`
            : `--- portocaliu: varianta „intrată la apă”`,
          12,
          44
        );
      }

      ctx.restore();
    };

    draw();
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [bendDeg, mode, isEn]);

  return (
    <figure className="story-lab-card">
      <div className="story-lab-header">
        <span className="story-lab-kicker">
          {isEn ? "Try it yourself · 01" : "Încearcă singur · 01"}
        </span>
        <strong>
          {isEn
            ? "Bend the joint to see why the back legs were shrinking"
            : "Îndoaie încheietura ca să vezi de ce se subțiau picioarele"}
        </strong>
      </div>

      <div className="story-lab-canvas-wrap" ref={boxRef}>
        <canvas ref={canvasRef} className="story-lab-canvas" />
      </div>

      <div className="story-lab-controls">
        <div className="story-slider-row">
          <label htmlFor="hock-bend-slider">
            {isEn
              ? "How tightly the leg folds (like in Sit)"
              : "Cât de strâns se îndoaie piciorul (ca în „Șezi”)"}
          </label>
          <span className="story-mono-val">{bendDeg}°</span>
        </div>
        <input
          id="hock-bend-slider"
          className="range-input"
          type="range"
          min={10}
          max={145}
          step={1}
          value={bendDeg}
          onChange={(e) => setBendDeg(Number(e.target.value))}
        />

        <div
          className="seg-group"
          role="group"
          aria-label={isEn ? "Joint display mode" : "Mod afișare articulație"}
        >
          {(
            [
              ["compare", isEn ? "Overlay (both)" : "Comparație suprapusă"],
              ["lbs", isEn ? "Without fix (shrunk)" : "Fără corecție (subțiat)"],
              ["dqs", isEn ? "Width preserved" : "Cu păstrarea grosimii"],
            ] as [PinchMode, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`seg-btn${mode === id ? " is-selected" : ""}`}
              onClick={() => setMode(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
    </figure>
  );
}

/**
 * Interactive Widget #2: Alf's live 24-bone skeleton + secondary spring physics
 * on his tail, ears, and chest fur (Chapter 4).
 */
export function LiveAlfEmbed({
  bundle,
  defaultXRay = true,
  lang = "ro",
}: {
  bundle: RawRigBundle | null;
  defaultXRay?: boolean;
  lang?: StoryLang;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<AlfInteractiveEngine | null>(null);

  const [xRay, setXRay] = useState(defaultXRay);
  const [springVal, setSpringVal] = useState(1.0);
  const [activeCmd, setActiveCmd] = useState<CommandId>("sezi");
  const isEn = lang === "en";

  useEffect(() => {
    if (engineRef.current) {
      engineRef.current.lang = lang;
    }
  }, [lang]);

  useEffect(() => {
    if (!bundle) return;
    const eng = new AlfInteractiveEngine(bundle);
    eng.showXRay = defaultXRay;
    eng.onboardingEnabled = false;
    eng.lang = lang;
    eng.springIntensity = 1.0;
    eng.haptics.enabled = false;
    engineRef.current = eng;

    let raf = 0;
    let running = false;
    let inViewport = typeof IntersectionObserver === "undefined";
    let last = performance.now();

    const drawOnce = (dt: number) => {
      const canvas = canvasRef.current;
      const box = boxRef.current;
      if (!canvas || !box) return;
      const snap = eng.step(dt);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = box.clientWidth;
      const ch = box.clientHeight;
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.save();
        ctx.scale(dpr, dpr);
        eng.renderToCanvas(ctx, cw, ch);
        ctx.restore();
      }
      setActiveCmd(snap.command);
    };

    const tick = (now: number) => {
      if (!running) return;
      const dt = (now - last) / 1000;
      last = now;
      drawOnce(dt);
      raf = requestAnimationFrame(tick);
    };

    const syncRunState = () => {
      const shouldRun = inViewport && !document.hidden;
      if (shouldRun && !running) {
        running = true;
        last = performance.now();
        raf = requestAnimationFrame(tick);
      } else if (!shouldRun && running) {
        running = false;
        cancelAnimationFrame(raf);
      }
    };

    // Paint one crisp initial frame even before scrolling down to Chapter 4
    drawOnce(1 / 60);

    const boxEl = boxRef.current;
    const observer =
      boxEl && typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            (entries) => {
              const entry = entries[0];
              if (!entry) return;
              inViewport = entry.isIntersecting;
              syncRunState();
            },
            { rootMargin: "140px 0px" }
          )
        : null;
    if (observer && boxEl) observer.observe(boxEl);

    document.addEventListener("visibilitychange", syncRunState);
    syncRunState();

    return () => {
      running = false;
      cancelAnimationFrame(raf);
      observer?.disconnect();
      document.removeEventListener("visibilitychange", syncRunState);
    };
  }, [bundle, defaultXRay]);

  const toLocal = (e: ReactPointerEvent<HTMLCanvasElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };

  return (
    <figure className="story-lab-card">
      <div className="story-lab-header">
        <span className="story-lab-kicker">
          {isEn ? "Try it yourself · 02" : "Încearcă singur · 02"}
        </span>
        <strong>
          {isEn
            ? "The hidden 24-bone skeleton and the springs on his tail, ears, and chest"
            : "Scheletul invizibil (24 de oase) și arcurile de pe coadă, urechi și piept"}
        </strong>
      </div>

      <div ref={boxRef} className="story-embed-stage">
        {!bundle ? (
          <div className="loading-box">
            {isEn ? "Loading Alf's vector character…" : "Se încarcă rig-ul vectorial al lui Alf…"}
          </div>
        ) : (
          <canvas
            ref={canvasRef}
            className="alf-canvas"
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              const [px, py] = toLocal(e);
              engineRef.current?.handlePointerDown(px, py);
            }}
            onPointerMove={(e) => {
              const [px, py] = toLocal(e);
              engineRef.current?.handlePointerMove(px, py);
            }}
            onPointerUp={(e) => {
              const [px, py] = toLocal(e);
              engineRef.current?.handlePointerUp(px, py);
            }}
            onPointerCancel={(e) => {
              const [px, py] = toLocal(e);
              engineRef.current?.handlePointerUp(px, py);
            }}
          />
        )}
      </div>

      <div className="story-lab-controls">
        <div className="story-inline-btns">
          {(
            [
              ["la_pas", isEn ? "Walk" : "La pas"],
              ["sezi", isEn ? "Sit" : "Șezi"],
              ["culcat", isEn ? "Lie down" : "Culcat"],
              ["stop", "Stop"],
            ] as [CommandId, string][]
          ).map(([cmd, lbl]) => (
            <button
              key={cmd}
              type="button"
              className={`seg-btn${activeCmd === cmd ? " is-selected" : ""}`}
              onClick={() => {
                engineRef.current?.issueCommand(cmd, false, true);
                setActiveCmd(cmd);
              }}
            >
              {lbl}
            </button>
          ))}
          <button
            type="button"
            className="seg-btn"
            onClick={() => engineRef.current?.giveTreat()}
          >
            {isEn ? "Treat" : "Recompensă"}
          </button>
          <button
            type="button"
            className={`seg-btn${xRay ? " is-selected" : ""}`}
            onClick={() => {
              const next = !xRay;
              setXRay(next);
              if (engineRef.current) engineRef.current.showXRay = next;
            }}
          >
            {isEn
              ? xRay
                ? "Show bones: ON"
                : "Show bones: OFF"
              : xRay
                ? "Oase vizibile: DA"
                : "Oase vizibile: NU"}
          </button>
        </div>

        <div className="story-slider-row">
          <label htmlFor="story-spring-slider">
            {isEn
              ? "How bouncy the tail and ears feel (0 = stiff, 1.8 = very bouncy)"
              : "Cât de elastice sunt coada și urechile (0 = țeapăn, 1.8 = foarte săltăreț)"}
          </label>
          <span className="story-mono-val">{springVal.toFixed(2)}x</span>
        </div>
        <input
          id="story-spring-slider"
          className="range-input"
          type="range"
          min={0}
          max={1.8}
          step={0.05}
          value={springVal}
          onChange={(e) => {
            const v = Number(e.target.value);
            setSpringVal(v);
            if (engineRef.current) engineRef.current.springIntensity = v;
          }}
        />
      </div>
    </figure>
  );
}
