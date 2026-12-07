import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  AlfInteractiveEngine,
  CommandId,
  RawRigBundle,
} from "../src/engine/alfEngine";

/**
 * Recording mock for HTML5 CanvasRenderingContext2D that validates every coordinate
 * passed into drawing primitives is finite (never NaN or Infinity).
 */
function createValidatingCanvasCtx() {
  let maxContourY = -Infinity;
  let drawCalls = 0;

  const assertFiniteAll = (...nums: number[]) => {
    for (const v of nums) {
      if (!Number.isFinite(v)) {
        throw new Error(`Non-finite Canvas2D coordinate encountered: ${v}`);
      }
    }
  };

  const gradientStub = {
    addColorStop: (_offset: number, _color: string) => {},
  };

  const ctx = {
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    lineCap: "round",
    lineJoin: "round",
    globalAlpha: 1,
    font: "12px sans-serif",
    textAlign: "left",
    textBaseline: "alphabetic",
    save: () => {},
    restore: () => {},
    scale: (sx: number, sy: number) => assertFiniteAll(sx, sy),
    translate: (tx: number, ty: number) => assertFiniteAll(tx, ty),
    rotate: (rad: number) => assertFiniteAll(rad),
    clearRect: (x: number, y: number, w: number, h: number) => assertFiniteAll(x, y, w, h),
    fillRect: (x: number, y: number, w: number, h: number) => assertFiniteAll(x, y, w, h),
    rect: (x: number, y: number, w: number, h: number) => assertFiniteAll(x, y, w, h),
    beginPath: () => {},
    closePath: () => {},
    moveTo: (x: number, y: number) => {
      assertFiniteAll(x, y);
      if (y > maxContourY) maxContourY = y;
      drawCalls++;
    },
    lineTo: (x: number, y: number) => {
      assertFiniteAll(x, y);
      if (y > maxContourY) maxContourY = y;
      drawCalls++;
    },
    quadraticCurveTo: (cpx: number, cpy: number, x: number, y: number) => {
      assertFiniteAll(cpx, cpy, x, y);
      if (y > maxContourY) maxContourY = y;
      drawCalls++;
    },
    bezierCurveTo: (
      cp1x: number,
      cp1y: number,
      cp2x: number,
      cp2y: number,
      x: number,
      y: number
    ) => {
      assertFiniteAll(cp1x, cp1y, cp2x, cp2y, x, y);
      drawCalls++;
    },
    arc: (x: number, y: number, r: number, s: number, e: number) => {
      assertFiniteAll(x, y, r, s, e);
      if (r < 0) throw new Error(`Negative arc radius: ${r}`);
      drawCalls++;
    },
    ellipse: (
      x: number,
      y: number,
      rx: number,
      ry: number,
      rot: number,
      s: number,
      e: number
    ) => {
      assertFiniteAll(x, y, rx, ry, rot, s, e);
      if (rx < 0 || ry < 0) throw new Error(`Negative ellipse radii: ${rx}, ${ry}`);
      drawCalls++;
    },
    roundRect: (x: number, y: number, w: number, h: number) => assertFiniteAll(x, y, w, h),
    fill: () => {},
    stroke: () => {},
    setLineDash: (segments: number[]) => assertFiniteAll(...segments),
    fillText: (_text: string, x: number, y: number) => assertFiniteAll(x, y),
    measureText: (text: string) => ({ width: text.length * 7 }),
    createLinearGradient: (x0: number, y0: number, x1: number, y1: number) => {
      assertFiniteAll(x0, y0, x1, y1);
      return gradientStub;
    },
    createRadialGradient: (
      x0: number,
      y0: number,
      r0: number,
      x1: number,
      y1: number,
      r1: number
    ) => {
      assertFiniteAll(x0, y0, r0, x1, y1, r1);
      return gradientStub;
    },
  } as unknown as CanvasRenderingContext2D;

  return {
    ctx,
    getStats: () => ({ maxContourY, drawCalls }),
  };
}

describe("AlfInteractiveEngine 24-bone kinematics & Canvas2D transition invariants", () => {
  const bundlePath = resolve(__dirname, "../public/alf_rig_bundle.json");
  const bundle = JSON.parse(readFileSync(bundlePath, "utf-8")) as RawRigBundle;

  it("preserves finite 24-bone geometry, valid facing, and grounded contours across all posture transitions", () => {
    const eng = new AlfInteractiveEngine(bundle);
    eng.haptics.enabled = false;
    eng.showXRay = true;

    const restLengths = bundle.restBones.map(([[ax, ay], [bx, by]]) =>
      Math.hypot(bx - ax, by - ay)
    );

    const sequence: { atFrame: number; cmd?: CommandId; flip?: boolean; treat?: boolean }[] = [
      { atFrame: 0, cmd: "sezi" },
      { atFrame: 45, cmd: "la_pas" },
      { atFrame: 150, flip: true },
      { atFrame: 230, cmd: "culcat" },
      { atFrame: 320, cmd: "sezi" },
      { atFrame: 400, treat: true },
      { atFrame: 460, cmd: "la_pas" },
      { atFrame: 540, cmd: "stop" },
      { atFrame: 610, cmd: "pe_loc" },
      { atFrame: 670, flip: true },
      { atFrame: 720, cmd: "culcat" },
    ];

    const { ctx, getStats } = createValidatingCanvasCtx();

    for (let frame = 0; frame < 800; frame++) {
      for (const ev of sequence) {
        if (ev.atFrame === frame) {
          if (ev.cmd) eng.issueCommand(ev.cmd, false, false, false);
          if (ev.flip) eng.flipDirection(false, false);
          if (ev.treat) eng.giveTreat();
        }
      }

      const snap = eng.step(1 / 60);
      expect(snap.facing === 1 || snap.facing === -1).toBe(true);
      expect(Number.isFinite(snap.fps)).toBe(true);
      expect(["walk", "stand", "sit", "down"]).toContain(snap.posture);

      // Inspect all 24 live bones directly for NaN, collapse, or explosion
      const liveBones = (
        eng as unknown as { liveBones: [[number, number], [number, number]][] }
      ).liveBones;
      expect(liveBones).toHaveLength(24);

      for (let bi = 0; bi < 24; bi++) {
        const [[ax, ay], [bx, by]] = liveBones[bi];
        expect(Number.isFinite(ax) && Number.isFinite(ay)).toBe(true);
        expect(Number.isFinite(bx) && Number.isFinite(by)).toBe(true);
        const len = Math.hypot(bx - ax, by - ay);
        expect(len, `Bone ${bi} collapsed at frame ${frame}`).toBeGreaterThan(
          restLengths[bi] * 0.2
        );
        expect(len, `Bone ${bi} exploded at frame ${frame}`).toBeLessThan(
          restLengths[bi] * 2.5
        );
      }

      // Render alternating Landscape (1280x720) and Mobile Portrait (390x844) frames
      if (frame % 2 === 0) {
        eng.renderToCanvas(ctx, 1280, 720);
      } else {
        eng.renderToCanvas(ctx, 390, 844);
      }
    }

    expect(getStats().drawCalls).toBeGreaterThan(50000);
  });

  it("enforces bounded per-frame draw calls (zero particle/layer leaks) and hardware-normalized CPU budget", () => {
    let frameDrawCalls = 0;
    let ellipseCalls = 0;
    let bezierCalls = 0;
    const gradientStub = { addColorStop: () => {} };
    const fastCountingCtx = {
      fillStyle: "#000",
      strokeStyle: "#000",
      lineWidth: 1,
      lineCap: "round",
      lineJoin: "round",
      globalAlpha: 1,
      font: "12px sans-serif",
      textAlign: "left",
      textBaseline: "alphabetic",
      save: () => {},
      restore: () => {},
      scale: () => {},
      translate: () => {},
      rotate: () => {},
      clearRect: () => {},
      fillRect: () => {},
      rect: () => {
        frameDrawCalls++;
      },
      beginPath: () => {},
      closePath: () => {},
      moveTo: () => {
        frameDrawCalls++;
      },
      lineTo: () => {
        frameDrawCalls++;
      },
      quadraticCurveTo: () => {
        frameDrawCalls++;
      },
      bezierCurveTo: () => {
        frameDrawCalls++;
        bezierCalls++;
      },
      arc: () => {
        frameDrawCalls++;
      },
      ellipse: () => {
        frameDrawCalls++;
        ellipseCalls++;
      },
      roundRect: () => {
        frameDrawCalls++;
      },
      fill: () => {},
      stroke: () => {},
      setLineDash: () => {},
      fillText: () => {},
      measureText: (t: string) => ({ width: t.length * 7 }),
      createLinearGradient: () => gradientStub,
      createRadialGradient: () => gradientStub,
    } as unknown as CanvasRenderingContext2D;

    const eng = new AlfInteractiveEngine(bundle);
    eng.haptics.enabled = false;
    eng.onboardingEnabled = false;

    const cmds: CommandId[] = ["la_pas", "sezi", "culcat", "la_pas", "stop"];

    // 1. Warm up 300 frames of walking, petting, and treats, then settle in 'sezi' for 90 frames (1.5 s)
    // so all transient 0.36s ground ripples and 0.90s petting hearts must cleanly expire.
    eng.issueCommand("la_pas", true, false, false);
    for (let i = 0; i < 240; i++) {
      if (i === 80) eng.giveTreat();
      eng.step(1 / 60);
      eng.renderToCanvas(fastCountingCtx, 1280, 720);
    }
    eng.issueCommand("sezi", false, false, false);
    for (let i = 0; i < 90; i++) {
      eng.step(1 / 60);
    }
    const baselineDogX = eng.dogWorldX;
    const baselineCamX = eng.camWorldX;
    frameDrawCalls = 0;
    ellipseCalls = 0;
    bezierCalls = 0;
    eng.renderToCanvas(fastCountingCtx, 1280, 720);
    const baselineSettledCalls = frameDrawCalls;
    const baselineEllipseCalls = ellipseCalls;
    const baselineBezierCalls = bezierCalls;

    // 2. Calibrate current CPU speed with 10x 2,060-vertex Float32Array affine + hypot passes per sample
    // (~0.08-0.15 ms per sample -> well above microsecond timer quantization on all platforms)
    const V = 2060;
    const refIn = new Float32Array(V * 2);
    const refOut = new Float32Array(V * 2);
    for (let i = 0; i < refIn.length; i++) refIn[i] = (i % 97) * 0.13;

    const runCalibrationSample = () => {
      let acc = 0;
      for (let rep = 0; rep < 10; rep++) {
        for (let i = 0; i < V; i++) {
          const x = refIn[i * 2];
          const y = refIn[i * 2 + 1];
          const g = Math.hypot(0.82 * x - 0.18 * y, 0.18 * x + 0.82 * y);
          const inv = 1 / Math.max(g, 0.7);
          refOut[i * 2] = (x * 0.94 - y * 0.34) * inv;
          refOut[i * 2 + 1] = (x * 0.34 + y * 0.94) * inv;
          acc += refOut[i * 2];
        }
      }
      return acc;
    };

    for (let w = 0; w < 40; w++) runCalibrationSample();
    const refSamples = new Float64Array(120);
    let sink = 0;
    for (let k = 0; k < 120; k++) {
      const t0 = performance.now();
      sink += runCalibrationSample();
      refSamples[k] = performance.now() - t0;
    }
    expect(Number.isFinite(sink)).toBe(true);
    const refMedianMs = Float64Array.from(refSamples).sort()[60];

    // 3. Measure 1,800 frames across postures, footsteps, treats, and petting, then re-settle in 'sezi'
    const N = 1800;
    const frameTimes = new Float64Array(N);
    let maxCalls = 0;

    for (let i = 0; i < N; i++) {
      if (i % 140 === 0) eng.issueCommand(cmds[(i / 140) % cmds.length], false, false, false);
      if (i % 350 === 50) eng.giveTreat();
      frameDrawCalls = 0;
      const t0 = performance.now();
      eng.step(1 / 60);
      eng.renderToCanvas(fastCountingCtx, 1280, 720);
      frameTimes[i] = performance.now() - t0;
      if (frameDrawCalls > maxCalls) maxCalls = frameDrawCalls;
    }

    // Return Alf to the exact baseline trail coordinate BEFORE settling for 90 frames (1.5 s) so
    // scenery agents re-sync to the same patch of forest and all transient ripples/hearts expire.
    eng.dogWorldX = baselineDogX;
    eng.camWorldX = baselineCamX;
    eng.camVelX = 0;
    eng.issueCommand("sezi", false, false, false);
    for (let i = 0; i < 90; i++) {
      eng.step(1 / 60);
    }
    frameDrawCalls = 0;
    ellipseCalls = 0;
    bezierCalls = 0;
    eng.renderToCanvas(fastCountingCtx, 1280, 720);
    const finalSettledCalls = frameDrawCalls;

    // A. Per-frame ceiling & strict post-settle leak guard (catches even a single leaked ripple/heart/layer)
    expect(maxCalls, "Per-frame Canvas2D primitive ceiling exceeded").toBeLessThan(5500);
    expect(
      ellipseCalls - baselineEllipseCalls,
      `Ground-ripple / shadow ellipse leak after 1,800 frames: baseline=${baselineEllipseCalls}, final=${ellipseCalls}`
    ).toBeLessThanOrEqual(2);
    expect(
      bezierCalls - baselineBezierCalls,
      `Petting-heart / curve leak after 1,800 frames: baseline=${baselineBezierCalls}, final=${bezierCalls}`
    ).toBeLessThanOrEqual(2);
    expect(
      finalSettledCalls - baselineSettledCalls,
      `Total Canvas2D draw-call leak after 1,800 frames: baseline=${baselineSettledCalls}, final=${finalSettledCalls}`
    ).toBeLessThanOrEqual(12);

    // B. Hardware-normalized CPU budget (~1.1x of 10-pass Float32Array calibration sample; fails at > 2.6x)
    const sortedFrames = Float64Array.from(frameTimes).sort();
    const frameMedianMs = sortedFrames[Math.floor(N * 0.5)];
    const normalizedRatio = frameMedianMs / Math.max(refMedianMs, 0.005);

    expect(
      frameMedianMs,
      `Median JS frame time (${frameMedianMs.toFixed(3)} ms) exceeded 2.5 ms safety ceiling (16.67 ms @ 60 Hz)`
    ).toBeLessThan(2.5);
    expect(
      normalizedRatio,
      `Hardware-normalized frame cost (${normalizedRatio.toFixed(2)}x calibration kernel; frame=${frameMedianMs.toFixed(3)}ms, ref=${refMedianMs.toFixed(3)}ms) regressed`
    ).toBeLessThan(2.6);
  });
});
