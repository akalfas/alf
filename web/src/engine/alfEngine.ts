/**
 * `AlfInteractiveEngine` animates and renders Alf's 24-bone 2D vector rig on HTML5 Canvas 2D.
 *
 * Why precomputed 2D skinning + Canvas 2D instead of WebGL or pre-rendered video?
 * - Pre-rendered video clips cannot react in real time to finger luring, gaze tracking, or voice.
 * - On macOS and iOS, WebGL clamps `gl.lineWidth` to 1 px, so round-capped 3-5 px ink contours
 *   would require rebuilding triangle strips every frame; Canvas 2D strokes quadratic Bezier paths
 *   natively in ~0.6 ms/frame with zero GPU context-loss issues when switching mobile tabs.
 *
 * Scope & honest trade-offs:
 * - Built for a single side-view character (~2,060 contour points, top-3 bone weights per vertex).
 * - Only the 88-frame walking cycle comes from real street footage (`alf_street_8s.mp4`); `stand`,
 *   `sit`, and `down` are procedural reference postures blended in polar angle space (`blendBonesPolar`)
 *   with dual-quaternion-style perpendicular scaling (`invGamma`) so tight hock bends do not pinch thin.
 */
import { TactileFeedback } from "./haptics";
import { NordicParkScenery } from "./nordicScenery";

export type CommandId = "la_pas" | "stop" | "sezi" | "culcat" | "pe_loc";
export type PostureId = "walk" | "stand" | "sit" | "down";
export type FarPlaneStyle = "shaded" | "white_soft" | "white_uniform";

export interface RawContourData {
  closed: boolean;
  strokeWidthMul: number;
  strokeHex: string;
  fillHex: string | null;
  groundYLimit: number | null;
  openSeamMask: boolean[] | null;
  numVerts: number;
  boneIdx: number[][];
  weights: number[][];
  alpha: number[][];
  beta: number[][];
}

export interface RawRigBundle {
  schema: string;
  sourceSvg: string;
  boneNames: string[];
  restBones: number[][][];
  restLengths: number[];
  restSpineLen: number;
  charHeightSvg: number;
  groundNearY: number;
  groundFarY: number;
  bodyCenterX: number;
  layers: { id: string; contours: RawContourData[] }[];
  motion: {
    fps: number;
    walkStrideSpeedSvg: number;
    walkLoopBones: number[][][][];
    walkLoopLifts: number[][];
    poses: Record<"stand" | "sit" | "down", number[][][]>;
  };
}

export interface FastContour {
  closed: boolean;
  strokeWidthMul: number;
  strokeHex: string;
  fillHex: string | null;
  groundYLimit: number | null;
  openSeamMask: Uint8Array | null;
  numVerts: number;
  boneIdx: Int32Array; // M * 3
  weights: Float32Array; // M * 3
  alpha: Float32Array; // M * 3
  beta: Float32Array; // M * 3
  panelXY: Float32Array; // M * 2 pre-allocated screen buffer (zero per-frame allocations)
}

export type BonePair = [[number, number], [number, number]];

export interface TelemetrySnapshot {
  fps: number;
  command: CommandId;
  posture: PostureId;
  facing: 1 | -1;
  autoTrainer: boolean;
}

const CHAIN_PARENT: Record<number, number> = {
  1: 0,
  3: 1,
  4: 3,
  9: 8,
  10: 9,
  11: 10,
  13: 12,
  14: 13,
  15: 14,
  17: 16,
  18: 17,
  19: 18,
  21: 20,
  22: 21,
  23: 22,
};

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-5)));
  return t * t * (3 - 2 * t);
}

function rotVec(vx: number, vy: number, deg: number): [number, number] {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  return [c * vx - s * vy, s * vx + c * vy];
}

function cloneBones(bones: BonePair[]): BonePair[] {
  return bones.map(([[ax, ay], [bx, by]]) => [
    [ax, ay],
    [bx, by],
  ]);
}

function toBonePairs(raw: number[][][]): BonePair[] {
  return raw.map((b) => [
    [b[0][0], b[0][1]],
    [b[1][0], b[1][1]],
  ]);
}

function blendBonesPolar(
  bA: BonePair[],
  bB: BonePair[],
  tBody: number,
  tFore?: number,
  tHind?: number
): BonePair[] {
  const tf = tFore ?? tBody;
  const th = tHind ?? tBody;
  const out: BonePair[] = new Array(bA.length);

  for (let k = 0; k < bA.length; k++) {
    const tk = k >= 8 && k <= 15 ? tf : k >= 16 && k <= 23 ? th : tBody;
    const [[ax0, ay0], [bx0, by0]] = bA[k];
    const [[ax1, ay1], [bx1, by1]] = bB[k];
    const vx0 = bx0 - ax0;
    const vy0 = by0 - ay0;
    const vx1 = bx1 - ax1;
    const vy1 = by1 - ay1;
    const L0 = Math.hypot(vx0, vy0);
    const L1 = Math.hypot(vx1, vy1);
    const a0 = Math.atan2(vy0, vx0);
    const a1 = Math.atan2(vy1, vx1);
    let da = (a1 - a0 + Math.PI) % (2 * Math.PI);
    if (da < 0) da += 2 * Math.PI;
    da -= Math.PI;
    const ang = a0 + tk * da;
    const L = (1 - tk) * L0 + tk * L1;
    const dx = Math.cos(ang) * L;
    const dy = Math.sin(ang) * L;

    let sx: number;
    let sy: number;
    if (k in CHAIN_PARENT) {
      const pEnd = out[CHAIN_PARENT[k]][1];
      sx = pEnd[0];
      sy = pEnd[1];
    } else if (k === 2) {
      sx = out[1][1][0];
      sy = out[1][1][1];
    } else if (k === 7) {
      sx = out[0][0][0];
      sy = out[0][0][1];
    } else {
      sx = (1 - tk) * ax0 + tk * ax1;
      sy = (1 - tk) * ay0 + tk * ay1;
    }
    out[k] = [
      [sx, sy],
      [sx + dx, sy + dy],
    ];
  }
  return out;
}

class SpringDamper {
  pos = 0;
  vel = 0;
  constructor(
    public omegaN: number,
    public zeta: number,
    public gainDeg: number,
    public maxDeg: number
  ) {}

  step(drivingAccel: number, dt: number, userMul = 1): number {
    const force = -drivingAccel * this.gainDeg * userMul;
    const acc = force - 2 * this.zeta * this.omegaN * this.vel - this.omegaN * this.omegaN * this.pos;
    this.vel += acc * dt;
    this.pos += this.vel * dt;
    if (this.pos > this.maxDeg * userMul) {
      this.pos = this.maxDeg * userMul;
      this.vel *= 0.5;
    } else if (this.pos < -this.maxDeg * userMul) {
      this.pos = -this.maxDeg * userMul;
      this.vel *= 0.5;
    }
    return this.pos;
  }
}

interface FlyingTreat {
  active: boolean;
  t: number;
  dur: number;
  startXWorld: number;
  startYSvg: number;
  caughtFlash: number;
}

export class AlfInteractiveEngine {
  readonly bundle: RawRigBundle;
  readonly layers: { id: string; contours: FastContour[] }[];
  readonly restBones: BonePair[];
  readonly restLengths: Float32Array;
  readonly walkLoopBones: BonePair[][];
  readonly walkLoopLifts: number[][];
  readonly poses: Record<"stand" | "sit" | "down", BonePair[]>;

  readonly haptics = new TactileFeedback();
  readonly scenery = new NordicParkScenery();

  // UI-controlled interactive parameters
  walkSpeedMul = 1.0;
  springIntensity = 1.0;
  showXRay = false;
  handheldCamera = true;
  autoTrainer = false;
  onboardingEnabled = true;
  lang: "ro" | "en" = "ro";
  farPlaneStyle: FarPlaneStyle = "white_uniform";

  // 3-step interactive visual guide ("Monument Valley / Alto" style), permanently dismissed once completed
  private tutorialStep: 0 | 1 | 2 | 3 = 0; // 0: Heel, 1: Sit, 2: Down, 3: Complete!
  private tutorialWalkTimer = 0;
  private tutorialStepFade = 1;
  private tutorialCongratsTimer = 0;
  private tutorialTapPulse = 0;
  private ghostTargetPx: [number, number] = [480, 260];
  private ghostActive = false;

  // "Handler's Hand" interactive state (touch / mouse luring, swipe gestures, petting)
  private pointerDown = false;
  private pointerStartX = 0;
  private pointerStartY = 0;
  private pointerX = 0;
  private pointerY = 0;
  private pointerDownSimTime = 0;
  private pointerTravel = 0;
  private startedOnAlf = false;
  private isPetting = false;
  private lureWalkActive = false;
  private lureAnchorY = 0;
  private lureLatchedZone: "none" | "sit" | "down" = "none";
  private lureLatchedX = 0;
  private lastLureCmdTime = -10;
  private lastFlipTime = -10;
  private petPleasure = 0;
  private customGazeDeg = 0;
  private hasCustomGaze = false;
  private petHearts: { x: number; y: number; life: number }[] = [];
  private groundRipples: { worldX: number; ySvg: number; life: number; maxR: number }[] = [];

  // Last screen-projected geometry (for accurate hit-testing on Alf and luring!)
  private lastCanvasW = 800;
  private lastScale = 0.5;
  private lastDogCxPx = 300;
  private lastGroundNearPxY = 400;
  private lastHeadPx: [number, number] = [340, 260];
  private lastAlfBoundsPx: [number, number, number, number] = [220, 200, 420, 400];

  // Biomechanical event detectors for synchronized haptic feedback
  private wasForePawAirborne = false;
  private settleFiredForCmd = true;

  // Live internal state
  command: CommandId = "sezi";
  postureBefore: PostureId = "sit";
  postureAfter: PostureId = "sit";
  facing: 1 | -1 = 1;

  simTime = 0;
  cmdStartTime = -2;
  walkPhase = 0;
  dogWorldX = 0;

  camWorldX = 0;
  camVelX = 0;
  private smoothTargetVelX = 0;

  private snapshotBones: BonePair[];
  private prevAnchorBones: BonePair[];
  liveBones: BonePair[];
  pawLifts: [number, number, number, number] = [0, 0, 0, 0];

  // Causal finite-difference derivatives for secondary physics
  private prevNeckH = 0;
  private prevVelNeckH = 0;
  private prevTailH = 0;
  private prevVelTailH = 0;
  private prevDogX = 0;
  private prevVelDogX = 0;

  private tailSpring = new SpringDamper(13.5, 0.29, 0.48, 11.5);
  private ruffSpring = new SpringDamper(16.5, 0.35, 0.38, 7.5);
  private earSpring = new SpringDamper(18.5, 0.31, 0.44, 8.5);
  private happyWagTimer = 0;

  private treat: FlyingTreat & { customStartPx?: [number, number] } = {
    active: false,
    t: 0,
    dur: 0.62,
    startXWorld: 0,
    startYSvg: 320,
    caughtFlash: 0,
  };

  private nextAutoCmdTime = 2.8;
  private fpsSmooth = 60;

  // Pre-allocated buffers for the 24 bones in the render loop (zero GC!)
  private boneU0 = new Float32Array(48);
  private boneA1 = new Float32Array(48);
  private boneU1 = new Float32Array(48);
  private boneN1 = new Float32Array(48);
  private boneL1 = new Float32Array(24);
  private boneSPerp = new Float32Array(24);
  private boneCosDt = new Float32Array(24);
  private boneSinDt = new Float32Array(24);

  // Rest-pose vectors for head and ears
  private restEarFOffset: [number, number];
  private restEarFVec: [number, number];
  private restEarNOffset: [number, number];
  private restEarNVec: [number, number];
  private restHeadDeg: number;

  constructor(bundle: RawRigBundle) {
    this.bundle = bundle;
    this.restBones = toBonePairs(bundle.restBones);
    this.restLengths = new Float32Array(bundle.restLengths);
    for (let bi = 0; bi < 24; bi++) {
      const [[ax, ay], [bx, by]] = this.restBones[bi];
      const L0 = Math.max(Math.hypot(bx - ax, by - ay), 1e-4);
      this.boneU0[bi * 2] = (bx - ax) / L0;
      this.boneU0[bi * 2 + 1] = (by - ay) / L0;
    }
    this.walkLoopBones = bundle.motion.walkLoopBones.map(toBonePairs);
    this.walkLoopLifts = bundle.motion.walkLoopLifts;
    this.poses = {
      stand: toBonePairs(bundle.motion.poses.stand),
      sit: toBonePairs(bundle.motion.poses.sit),
      down: toBonePairs(bundle.motion.poses.down),
    };

    this.layers = bundle.layers.map((layer) => ({
      id: layer.id,
      contours: layer.contours.map((c) => {
        const m = c.numVerts;
        const bIdx = new Int32Array(m * 3);
        const w = new Float32Array(m * 3);
        const a = new Float32Array(m * 3);
        const b = new Float32Array(m * 3);
        for (let i = 0; i < m; i++) {
          for (let j = 0; j < 3; j++) {
            bIdx[i * 3 + j] = c.boneIdx[i][j];
            w[i * 3 + j] = c.weights[i][j];
            a[i * 3 + j] = c.alpha[i][j];
            b[i * 3 + j] = c.beta[i][j];
          }
        }
        return {
          closed: c.closed,
          strokeWidthMul: c.strokeWidthMul,
          strokeHex: c.strokeHex,
          fillHex: c.fillHex,
          groundYLimit: c.groundYLimit,
          openSeamMask: c.openSeamMask ? Uint8Array.from(c.openSeamMask.map((v) => (v ? 1 : 0))) : null,
          numVerts: m,
          boneIdx: bIdx,
          weights: w,
          alpha: a,
          beta: b,
          panelXY: new Float32Array(m * 2),
        };
      }),
    }));

    const rb = this.restBones;
    this.restEarFOffset = [rb[5][0][0] - rb[4][0][0], rb[5][0][1] - rb[4][0][1]];
    this.restEarFVec = [rb[5][1][0] - rb[5][0][0], rb[5][1][1] - rb[5][0][1]];
    this.restEarNOffset = [rb[6][0][0] - rb[4][0][0], rb[6][0][1] - rb[4][0][1]];
    this.restEarNVec = [rb[6][1][0] - rb[6][0][0], rb[6][1][1] - rb[6][0][1]];
    this.restHeadDeg =
      (Math.atan2(rb[4][1][1] - rb[4][0][1], rb[4][1][0] - rb[4][0][0]) * 180) / Math.PI;

    this.snapshotBones = cloneBones(this.poses.sit);
    this.prevAnchorBones = cloneBones(this.poses.sit);
    this.liveBones = cloneBones(this.poses.sit);
    this.prevNeckH = bundle.groundNearY - this.liveBones[1][1][1];
    this.prevTailH = bundle.groundNearY - this.liveBones[0][0][1];
  }

  issueCommand(
    cmd: CommandId,
    fromAuto = false,
    fromDirectGesture = false,
    silentCue = false
  ): void {
    if (!fromAuto && this.autoTrainer) {
      this.autoTrainer = false;
    }
    const prevPosture = this.postureAfter;
    this.snapshotBones = cloneBones(this.prevAnchorBones);
    this.postureBefore = this.postureAfter;
    this.command = cmd;
    this.cmdStartTime = this.simTime;

    if (cmd === "la_pas") {
      this.postureAfter = "walk";
    } else if (cmd === "stop") {
      this.postureAfter = "stand";
    } else if (cmd === "sezi") {
      this.postureAfter = "sit";
    } else if (cmd === "culcat") {
      this.postureAfter = "down";
    } else {
      this.postureAfter = this.postureBefore === "walk" ? "stand" : this.postureBefore;
    }

    this.settleFiredForCmd =
      this.postureAfter === prevPosture ||
      (this.postureAfter !== "sit" && this.postureAfter !== "down");
    if (!silentCue && this.postureAfter !== prevPosture) {
      this.haptics.cueCommand(fromDirectGesture);
    } else if (!silentCue && fromDirectGesture) {
      this.haptics.cueCommand(true);
    }
  }

  flipDirection(fromDirectGesture = false, silentCue = false): void {
    this.facing = this.facing === 1 ? -1 : 1;
    this.earSpring.vel += 65;
    this.ruffSpring.vel -= 55;
    this.tailSpring.vel += 70;
    this.lastFlipTime = this.simTime;
    if (!silentCue) {
      this.haptics.cueCommand(fromDirectGesture);
    }
  }

  giveTreat(customStartPx?: [number, number]): void {
    this.treat = {
      active: true,
      t: 0,
      dur: 0.56,
      startXWorld: this.dogWorldX + this.facing * 430,
      startYSvg: 210,
      caughtFlash: 0,
      customStartPx,
    };
    this.happyWagTimer = 1.65;
    this.haptics.cueCommand(Boolean(customStartPx));
  }

  /**
   * Stage 1 (<50 ms) acoustic orienting reflex: perks Alf's ears forward and gently
   * sways his tail/ruff as soon as human voice onset is detected in the AudioWorklet.
   */
  triggerAttentionReflex(intensity = 1.0): void {
    const clamped = Math.max(0.4, Math.min(1.8, intensity));
    this.earSpring.vel += 44 * clamped;
    this.ruffSpring.vel -= 18 * clamped;
    this.tailSpring.vel += 22 * clamped;
  }

  /** Shares the active microphone `AudioContext` with `TactileFeedback` on iOS Safari. */
  setVoiceCaptureContext(active: boolean, sharedCtx: AudioContext | null = null): void {
    this.haptics.setVoiceCaptureMode(active, sharedCtx);
  }

  /** Hides the touch-luring onboarding pill when hands-free voice mode is active. */
  dismissOnboarding(): void {
    this.tutorialStep = 3;
    this.tutorialCongratsTimer = 0;
  }

  private hitTestAlf(px: number, py: number): boolean {
    const [x1, y1, x2, y2] = this.lastAlfBoundsPx;
    return px >= x1 && px <= x2 && py >= y1 && py <= y2;
  }

  handlePointerDown(px: number, py: number): void {
    this.haptics.unlockFromUserGesture(true);
    this.pointerDown = true;
    this.pointerStartX = px;
    this.pointerStartY = py;
    this.pointerX = px;
    this.pointerY = py;
    this.lureAnchorY = py;
    this.lureLatchedZone = "none";
    this.lureLatchedX = px;
    this.pointerDownSimTime = this.simTime;
    this.pointerTravel = 0;
    this.startedOnAlf = this.hitTestAlf(px, py);
    this.isPetting = false;
    this.lureWalkActive = false;
    if (this.autoTrainer) this.autoTrainer = false;
  }

  handlePointerMove(px: number, py: number): void {
    if (!this.pointerDown) return;
    const segDist = Math.hypot(px - this.pointerX, py - this.pointerY);
    this.pointerTravel += segDist;
    this.pointerX = px;
    this.pointerY = py;

    // Petting starts ONLY when the touch began directly on Alf's body
    // (never during external luring, preventing jitter near his head!)
    if (this.startedOnAlf && !this.lureWalkActive && this.hitTestAlf(px, py) && this.pointerTravel > 22) {
      this.isPetting = true;
      this.petPleasure = Math.min(1, this.petPleasure + 0.22);
      this.happyWagTimer = Math.max(this.happyWagTimer, 0.85);
      this.haptics.petStroke(false);
      if (Math.random() < 0.26) {
        this.petHearts.push({
          x: px + (Math.random() - 0.5) * 28,
          y: py - 12,
          life: 0.9,
        });
      }
    }
  }

  handlePointerUp(px: number, py: number): void {
    if (!this.pointerDown) return;
    this.pointerDown = false;
    const holdDur = this.simTime - this.pointerDownSimTime;
    const dx = px - this.pointerStartX;
    const dy = py - this.pointerStartY;
    const dist = Math.hypot(dx, dy);

    this.hasCustomGaze = false;
    this.lureLatchedZone = "none";

    if (this.isPetting) {
      this.isPetting = false;
      return;
    }

    if (this.lureWalkActive) {
      this.lureWalkActive = false;
      if (this.postureAfter === "walk") {
        this.issueCommand("stop", false, true);
      }
      return;
    }

    // 1. Quick gesture (under 0.34s): Hand cues / Treat toss!
    if (holdDur < 0.34) {
      const vel = dist / Math.max(holdDur, 0.03);
      const distToHeadEnd = Math.hypot(px - this.lastHeadPx[0], py - this.lastHeadPx[1]);
      const distToHeadStart = Math.hypot(
        this.pointerStartX - this.lastHeadPx[0],
        this.pointerStartY - this.lastHeadPx[1]
      );

      // Direct tap on Alf -> give him a treat!
      if (dist < 16 && this.startedOnAlf) {
        this.giveTreat([px, py - 55]);
        return;
      }

      // Quick flick toward Alf's head -> toss a treat from the finger!
      if (dist > 34 && vel > 460 && distToHeadEnd < distToHeadStart - 25 && distToHeadEnd < 240) {
        this.giveTreat([this.pointerStartX, this.pointerStartY]);
        return;
      }

      // Short upward swipe -> SIT cue!
      if (dy < -34 && Math.abs(dy) > 1.2 * Math.abs(dx)) {
        this.issueCommand("sezi", false, true);
        this.advanceTutorialOnAction("sit");
        return;
      }

      // Short downward swipe -> DOWN cue!
      if (dy > 34 && Math.abs(dy) > 1.2 * Math.abs(dx)) {
        this.issueCommand("culcat", false, true);
        this.advanceTutorialOnAction("down");
        return;
      }

      // Lateral LEFT / RIGHT swipe -> HEEL cue in that direction!
      if (Math.abs(dx) > 40 && Math.abs(dx) > 1.2 * Math.abs(dy)) {
        const wantFacing: 1 | -1 = dx >= 0 ? 1 : -1;
        if (this.facing !== wantFacing) {
          this.facing = wantFacing;
        }
        this.issueCommand("la_pas", false, true);
        return;
      }

      // Short tap in open space -> STOP (if walking) or lively ear/tail perk + guide pulse!
      if (dist < 16) {
        if (this.postureAfter === "walk") {
          this.issueCommand("stop", false, true);
        } else {
          this.earSpring.vel += 34;
          this.tailSpring.vel += 26;
          this.tutorialTapPulse = 1.0;
          this.issueCommand("pe_loc", false, true);
        }
      }
    }
  }

  private advanceTutorialOnAction(achieved: "walk" | "sit" | "down"): void {
    if (!this.onboardingEnabled || this.tutorialStep >= 3) return;
    if (this.tutorialStep === 0 && achieved === "walk") {
      this.tutorialStep = 1;
      this.tutorialStepFade = 0;
    } else if (this.tutorialStep === 1 && achieved === "sit") {
      this.tutorialStep = 2;
      this.tutorialStepFade = 0;
    } else if (this.tutorialStep === 2 && achieved === "down") {
      this.tutorialStep = 3;
      this.tutorialCongratsTimer = 2.1;
    }
  }

  private updateDirectTouchLuring(dt: number): void {
    if (this.autoTrainer && this.tutorialStep < 3) {
      this.tutorialStep = 3;
    }
    if (this.tutorialStepFade < 1) {
      this.tutorialStepFade = Math.min(1, this.tutorialStepFade + dt * 3.2);
    }
    if (this.tutorialCongratsTimer > 0) {
      this.tutorialCongratsTimer = Math.max(0, this.tutorialCongratsTimer - dt);
    }
    if (this.tutorialTapPulse > 0) {
      this.tutorialTapPulse = Math.max(0, this.tutorialTapPulse - dt * 1.8);
    }

    // Once the user keeps Alf walking at heel >0.65s in Step 1, smoothly advance to Step 2 (Sit)!
    if (this.onboardingEnabled && this.tutorialStep === 0 && this.postureAfter === "walk") {
      this.tutorialWalkTimer += dt;
      if (this.tutorialWalkTimer >= 0.65) {
        this.advanceTutorialOnAction("walk");
      }
    }

    if (!this.isPetting && this.petPleasure > 0) {
      this.petPleasure = Math.max(0, this.petPleasure - dt * 1.25);
    }
    for (let i = this.petHearts.length - 1; i >= 0; i--) {
      this.petHearts[i].y -= 34 * dt;
      this.petHearts[i].life -= dt;
      if (this.petHearts[i].life <= 0) this.petHearts.splice(i, 1);
    }
    for (let i = this.groundRipples.length - 1; i >= 0; i--) {
      this.groundRipples[i].life -= dt;
      if (this.groundRipples[i].life <= 0) this.groundRipples.splice(i, 1);
    }

    if (!this.pointerDown || this.isPetting) {
      // While the visual guide is active and the screen isn't touched, Alf curiously tracks the animated target!
      if (this.onboardingEnabled && this.tutorialStep < 3 && this.ghostActive) {
        const dxG = (this.ghostTargetPx[0] - this.lastHeadPx[0]) * this.facing;
        const dyG = this.ghostTargetPx[1] - this.lastHeadPx[1];
        const angG = (Math.atan2(dyG, Math.max(55, dxG + 70)) * 180) / Math.PI;
        const clampG = Math.max(-18, Math.min(18, angG * 0.72));
        this.customGazeDeg = this.hasCustomGaze
          ? 0.9 * this.customGazeDeg + 0.1 * clampG
          : clampG;
        this.hasCustomGaze = true;
      } else {
        this.hasCustomGaze = false;
      }
      return;
    }

    // 1. Alf tracks the finger position in real time with his head and gaze!
    const dxHead = (this.pointerX - this.lastHeadPx[0]) * this.facing;
    const dyHead = this.pointerY - this.lastHeadPx[1];
    const targetAng = (Math.atan2(dyHead, Math.max(45, dxHead + 65)) * 180) / Math.PI;
    const clampedGaze = Math.max(-26, Math.min(24, targetAng));
    this.customGazeDeg = this.hasCustomGaze
      ? 0.84 * this.customGazeDeg + 0.16 * clampedGaze
      : clampedGaze;
    this.hasCustomGaze = true;

    // 2. Continuous luring engages after holding the finger down for 0.10s
    const holdDur = this.simTime - this.pointerDownSimTime;
    if (holdDur < 0.10) return;

    const spinePx = Math.max(120, this.bundle.restSpineLen * this.lastScale);
    const dxDogSigned = (this.pointerX - this.lastDogCxPx) * this.facing;
    const aheadOfNose = (this.pointerX - this.lastHeadPx[0]) * this.facing;
    const distToFloor = this.lastGroundNearPxY - this.pointerY;

    // Anti-oscillation cooldown: minimum 0.65s between consecutive posture transitions while luring!
    const canSwitchPosture = this.simTime - this.lastLureCmdTime >= 0.65;

    // A. Move the hand clearly behind Alf's rump -> turn to follow the hand (0.85s cooldown)
    if (dxDogSigned < -Math.max(145, 0.88 * spinePx) && this.simTime - this.lastFlipTime >= 0.85) {
      this.flipDirection(false, true);
      this.lureAnchorY = this.pointerY;
      this.lureLatchedZone = "none";
      return;
    }

    // Vertical thresholds proportional to Alf's height (effective at ANY distance ahead of him!)
    const downEnterDist = Math.max(52, 0.34 * spinePx);
    const downExitDist = downEnterDist + 36;
    const sitEnterDist = Math.max(150, 0.98 * spinePx);
    const sitExitDist = sitEnterDist - 38;

    const liftedUpDelta = this.lureAnchorY - this.pointerY;
    const loweredDownDelta = this.pointerY - this.lureAnchorY;

    // Wide hysteresis unlatching (Schmitt trigger):
    // once latched into SIT or DOWN via luring, holding the hand steady won't accidentally exit!
    if (this.lureLatchedZone === "sit") {
      const movedForwardAgain = (this.pointerX - this.lureLatchedX) * this.facing > 48;
      if (distToFloor < downEnterDist || loweredDownDelta > 52) {
        this.lureLatchedZone = "none";
      } else if (distToFloor < sitExitDist && movedForwardAgain) {
        this.lureLatchedZone = "none";
      }
    } else if (this.lureLatchedZone === "down") {
      const movedForwardAgain = (this.pointerX - this.lureLatchedX) * this.facing > 54;
      if (liftedUpDelta > 44 || distToFloor > sitEnterDist) {
        this.lureLatchedZone = "none";
      } else if (distToFloor > downExitDist && movedForwardAgain && liftedUpDelta > 24) {
        this.lureLatchedZone = "none";
      }
    }

    // B. Lure DOWN toward the ground anywhere ahead of Alf -> slide into DOWN!
    const wantDown =
      dxDogSigned > -55 &&
      (distToFloor < downEnterDist ||
        (loweredDownDelta > 50 && distToFloor < Math.max(96, 0.60 * spinePx)));

    if (wantDown) {
      if (this.postureAfter !== "down" && canSwitchPosture) {
        this.lureWalkActive = false;
        this.lastLureCmdTime = this.simTime;
        this.lureAnchorY = this.pointerY;
        this.lureLatchedZone = "down";
        this.lureLatchedX = this.pointerX;
        this.issueCommand("culcat", false, false, true);
        this.advanceTutorialOnAction("down");
      }
      return;
    }

    // C. Lure UP anywhere ahead of Alf (no need to reach back over his skull!) -> SIT!
    // Triggers either by entering the upper zone or by lifting the hand >42px from walk/stand/down!
    const wantSit =
      dxDogSigned > -55 &&
      (distToFloor > sitEnterDist ||
        (liftedUpDelta > 42 && distToFloor > Math.max(98, 0.62 * spinePx)));

    if (wantSit && this.lureLatchedZone !== "sit") {
      if (this.postureAfter !== "sit" && canSwitchPosture) {
        this.lureWalkActive = false;
        this.lastLureCmdTime = this.simTime;
        this.lureAnchorY = this.pointerY;
        this.lureLatchedZone = "sit";
        this.lureLatchedX = this.pointerX;
        this.issueCommand("sezi", false, false, true);
        this.advanceTutorialOnAction("sit");
      } else if (this.postureAfter === "sit") {
        this.lureLatchedZone = "sit";
        this.lureLatchedX = this.pointerX;
        this.lureAnchorY = this.pointerY;
      }
      return;
    }

    // Stay settled in SIT or DOWN while the hand remains steady in a latched lure zone!
    if (this.lureLatchedZone === "sit" || this.lureLatchedZone === "down") {
      return;
    }

    // Slowly adapt the vertical anchor while moving the hand horizontally along the mid corridor
    this.lureAnchorY += (this.pointerY - this.lureAnchorY) * Math.min(1, dt * 2.4);

    // D. Lure FORWARD in the mid corridor (wide hysteresis: starts > 98px, stops < 42px)
    if (aheadOfNose > 98 && distToFloor >= downEnterDist && distToFloor <= sitEnterDist) {
      this.lureWalkActive = true;
      this.walkSpeedMul = Math.max(0.74, Math.min(1.32, aheadOfNose / 165));
      if (this.postureAfter !== "walk" && canSwitchPosture) {
        this.lastLureCmdTime = this.simTime;
        this.issueCommand("la_pas", false, false, true);
      }
    } else if (this.lureWalkActive && aheadOfNose < 42 && this.postureAfter === "walk") {
      this.lureWalkActive = false;
      this.lastLureCmdTime = this.simTime;
      this.lureAnchorY = this.pointerY;
      this.issueCommand("stop", false, false, true);
    }
  }

  private stepAutoTrainer(): void {
    if (!this.autoTrainer || this.simTime < this.nextAutoCmdTime) return;

    const p = this.postureAfter;
    let nextCmd: CommandId = "sezi";
    const r = Math.random();

    if (p === "walk") {
      nextCmd = r < 0.66 ? "stop" : r < 0.86 ? "sezi" : "culcat";
    } else if (p === "stand") {
      nextCmd = r < 0.42 ? "sezi" : r < 0.72 ? "culcat" : r < 0.85 ? "pe_loc" : "la_pas";
    } else if (p === "sit") {
      nextCmd = r < 0.42 ? "culcat" : r < 0.70 ? "la_pas" : "pe_loc";
    } else {
      nextCmd = r < 0.46 ? "sezi" : r < 0.74 ? "pe_loc" : "la_pas";
    }

    if (nextCmd === "pe_loc" && this.command === "pe_loc") {
      nextCmd = p === "down" ? "sezi" : "la_pas";
    }

    this.issueCommand(nextCmd, true);
    const dur =
      nextCmd === "la_pas"
        ? 3.6 + Math.random() * 2.4
        : nextCmd === "pe_loc"
          ? 3.4 + Math.random() * 2.2
          : nextCmd === "stop"
            ? 1.5 + Math.random() * 0.8
            : 2.1 + Math.random() * 0.9;
    this.nextAutoCmdTime = this.simTime + dur;
  }

  private sampleWalkLoop(phaseFrames: number): [BonePair[], [number, number, number, number]] {
    const n = this.walkLoopBones.length;
    let fMod = phaseFrames % n;
    if (fMod < 0) fMod += n;
    const i0 = Math.floor(fMod) % n;
    const i1 = (i0 + 1) % n;
    const frac = fMod - Math.floor(fMod);
    if (frac < 1e-4) {
      const l = this.walkLoopLifts[i0];
      return [cloneBones(this.walkLoopBones[i0]), [l[0], l[1], l[2], l[3]]];
    }
    const b = blendBonesPolar(this.walkLoopBones[i0], this.walkLoopBones[i1], frac);
    const l0 = this.walkLoopLifts[i0];
    const l1 = this.walkLoopLifts[i1];
    return [
      b,
      [
        (1 - frac) * l0[0] + frac * l1[0],
        (1 - frac) * l0[1] + frac * l1[1],
        (1 - frac) * l0[2] + frac * l1[2],
        (1 - frac) * l0[3] + frac * l1[3],
      ],
    ];
  }

  step(rawDt: number): TelemetrySnapshot {
    const dt = Math.min(0.05, Math.max(0.001, rawDt));
    const instFps = 1 / dt;
    this.fpsSmooth = 0.92 * this.fpsSmooth + 0.08 * instFps;
    this.simTime += dt;

    this.stepAutoTrainer();
    this.updateDirectTouchLuring(dt);

    const localT = this.simTime - this.cmdStartTime;
    const reactionDelay = 0.14;
    const effT = Math.max(0, localT - reactionDelay);
    const frameRateRef = this.bundle.motion.fps; // 30 Hz walk-cycle reference rate
    const prevWorldXForCam = this.dogWorldX;

    let bones: BonePair[];
    let lifts: [number, number, number, number] = [0, 0, 0, 0];

    if (this.postureAfter === "walk") {
      const wWalk = smoothstep(0, 0.36, effT);
      const curSpd = this.walkSpeedMul * wWalk;
      this.walkPhase += curSpd * dt * frameRateRef;
      const [wBones, wLifts] = this.sampleWalkLoop(this.walkPhase);
      if (wWalk < 0.999) {
        bones = blendBonesPolar(this.snapshotBones, wBones, wWalk);
        lifts = [
          wLifts[0] * wWalk,
          wLifts[1] * wWalk,
          wLifts[2] * wWalk + 14 * Math.sin(Math.PI * wWalk),
          wLifts[3] * wWalk,
        ];
      } else {
        bones = wBones;
        lifts = wLifts;
      }
      const dxSvg = this.bundle.motion.walkStrideSpeedSvg * curSpd * (dt * frameRateRef);
      this.dogWorldX += this.facing * dxSvg;
    } else if (this.postureBefore === "walk") {
      const transDur =
        this.postureAfter === "stand" ? 0.36 : this.postureAfter === "sit" ? 0.54 : 0.68;
      const u = smoothstep(0, transDur, effT);
      const remSpd = this.walkSpeedMul * (1 - u);
      this.walkPhase += remSpd * 0.65 * dt * frameRateRef;
      const [wBones, wLifts] = this.sampleWalkLoop(this.walkPhase);
      const targetB = this.poses[this.postureAfter];
      bones = blendBonesPolar(wBones, targetB, u);
      lifts = [
        wLifts[0] * (1 - u),
        wLifts[1] * (1 - u),
        wLifts[2] * (1 - u),
        wLifts[3] * (1 - u),
      ];
      const dxSvg = this.bundle.motion.walkStrideSpeedSvg * remSpd * 0.65 * (dt * frameRateRef);
      this.dogWorldX += this.facing * dxSvg;
    } else if (this.postureBefore !== this.postureAfter) {
      const p0 = this.postureBefore;
      const p1 = this.postureAfter;
      const targetB = this.poses[p1];
      let anchorKind: "hind" | "fore" = "hind";

      if (p0 === "sit" && p1 === "down") {
        const dur = 0.64;
        const uFore = smoothstep(0, dur * 0.88, effT);
        const uBody = smoothstep(dur * 0.08, dur, effT);
        const uHind = smoothstep(0, dur * 0.92, effT);
        bones = blendBonesPolar(this.snapshotBones, targetB, uBody, uFore, uHind);
        lifts = [10 * Math.sin(Math.PI * uFore), 0, 14 * Math.sin(Math.PI * uFore), 0];
        anchorKind = "hind";
      } else if (p0 === "down" && p1 === "sit") {
        const dur = 0.60;
        const uBody = smoothstep(0, dur * 0.90, effT);
        const uFore = smoothstep(dur * 0.08, dur, effT);
        const uHind = smoothstep(0, dur * 0.90, effT);
        bones = blendBonesPolar(this.snapshotBones, targetB, uBody, uFore, uHind);
        lifts = [10 * Math.sin(Math.PI * uFore), 0, 14 * Math.sin(Math.PI * uFore), 0];
        anchorKind = "hind";
      } else if ((p0 === "stand" && p1 === "sit") || (p0 === "sit" && p1 === "stand")) {
        const dur = 0.52;
        const u = smoothstep(0, dur, effT);
        bones = blendBonesPolar(this.snapshotBones, targetB, u);
        lifts = [0, 10 * Math.sin(Math.PI * u), 0, 14 * Math.sin(Math.PI * u)];
        anchorKind = "fore";
      } else {
        const dur = 0.68;
        const uBody = smoothstep(0, dur, effT);
        const uFore = smoothstep(0.05 * dur, dur, effT);
        bones = blendBonesPolar(this.snapshotBones, targetB, uBody, uFore, uBody);
        lifts = [8 * Math.sin(Math.PI * uFore), 0, 10 * Math.sin(Math.PI * uFore), 0];
        anchorKind = "hind";
      }

      const ancIdx = anchorKind === "hind" ? 18 : 10;
      const dxAnc = bones[ancIdx][1][0] - this.prevAnchorBones[ancIdx][1][0];
      this.dogWorldX -= this.facing * dxAnc;
    } else {
      bones = cloneBones(this.poses[this.postureAfter]);
      lifts = [0, 0, 0, 0];
    }

    this.prevAnchorBones = cloneBones(bones);

    // Haptic triggers synchronized with ground paw touchdowns and body settling!
    if (this.postureAfter === "walk") {
      if (lifts[2] > 14) {
        this.wasForePawAirborne = true;
      } else if (this.wasForePawAirborne && lifts[2] < 4) {
        this.wasForePawAirborne = false;
        this.haptics.pawStep();
        const ankSvgX = 0.5 * (bones[10][1][0] + bones[11][1][0]);
        this.groundRipples.push({
          worldX: this.dogWorldX + this.facing * (ankSvgX - 485),
          ySvg: this.bundle.groundNearY,
          life: 0.36,
          maxR: 28,
        });
      }
    } else {
      this.wasForePawAirborne = false;
      if (
        !this.settleFiredForCmd &&
        (this.postureAfter === "sit" || this.postureAfter === "down") &&
        effT >= 0.44
      ) {
        this.settleFiredForCmd = true;
        this.haptics.bodySettle();
        this.groundRipples.push({
          worldX: this.dogWorldX - this.facing * 60,
          ySvg: this.bundle.groundNearY,
          life: 0.48,
          maxR: 62,
        });
      }
    }

    // 2. Subtle chest breathing + gaze toward handler / treat + ear perking
    const isStationary = this.postureAfter !== "walk";
    const breath = Math.sin(2 * Math.PI * 0.38 * this.simTime) * (isStationary ? 2.6 : 1.0);
    bones[0][1][1] -= 0.55 * breath;
    bones[1][0][1] = bones[0][1][1];
    bones[1][1][1] -= 0.35 * breath;
    bones[2][0][1] = bones[1][1][1];
    bones[2][1][0] += 0.35 * breath;
    bones[2][1][1] += 0.85 * breath;

    // Update airborne treat
    let treatLookBoost = 0;
    if (this.treat.active) {
      this.treat.t += dt;
      const uT = Math.min(1, this.treat.t / this.treat.dur);
      treatLookBoost = 12 * Math.sin(Math.PI * uT);
      if (this.treat.t >= this.treat.dur) {
        this.treat.active = false;
        this.treat.caughtFlash = 0.55;
        this.earSpring.vel -= 95;
        this.tailSpring.vel += 120;
        this.haptics.treatCatch();
      }
    }
    if (this.treat.caughtFlash > 0) {
      this.treat.caughtFlash = Math.max(0, this.treat.caughtFlash - dt);
    }
    if (this.happyWagTimer > 0) {
      this.happyWagTimer = Math.max(0, this.happyWagTimer - dt);
    }

    const lookUpWeight =
      this.command === "pe_loc" ? 0.92 : this.postureAfter === "walk" ? 0.42 : 0.76;
    const cmdCuePulse = localT >= 0.01 ? Math.exp(-Math.max(0, localT - 0.02) / 0.22) : 0;
    let gazeUpDeg = -(
      lookUpWeight * 9.5 +
      4.2 * cmdCuePulse +
      treatLookBoost +
      this.petPleasure * 8.5 +
      1.8 * Math.sin(2 * Math.PI * 0.21 * this.simTime + 0.7)
    );
    if (this.hasCustomGaze) {
      gazeUpDeg = this.customGazeDeg;
    }

    const neckStart: [number, number] = [bones[1][1][0], bones[1][1][1]];
    const [nvx, nvy] = rotVec(
      bones[3][1][0] - bones[3][0][0],
      bones[3][1][1] - bones[3][0][1],
      0.42 * gazeUpDeg
    );
    const headPiv: [number, number] = [neckStart[0] + nvx, neckStart[1] + nvy];
    bones[3] = [neckStart, headPiv];

    const [hvx, hvy] = rotVec(
      bones[4][1][0] - bones[4][0][0],
      bones[4][1][1] - bones[4][0][1],
      0.65 * gazeUpDeg
    );
    bones[4] = [headPiv, [headPiv[0] + hvx, headPiv[1] + hvy]];

    const headDegNow = (Math.atan2(hvy, hvx) * 180) / Math.PI - this.restHeadDeg;
    const earAlertDeg =
      -6.5 * cmdCuePulse +
      this.petPleasure * 11.0 -
      2.2 * Math.max(0, Math.sin(2 * Math.PI * 0.31 * this.simTime));

    // 3. Causal secondary physics (driven by real-time spine accelerations!)
    const neckH = this.bundle.groundNearY - bones[1][1][1];
    const tailH = this.bundle.groundNearY - bones[0][0][1];
    const velNeckH = (neckH - this.prevNeckH) / dt;
    const velTailH = (tailH - this.prevTailH) / dt;
    const velDogX = ((this.dogWorldX - this.prevDogX) * this.facing) / dt;

    const spScale = Math.max(this.bundle.restSpineLen, 1);
    const accNeckY = Math.max(-80, Math.min(80, (velNeckH - this.prevVelNeckH) / dt / spScale));
    const accTailY = Math.max(-80, Math.min(80, (velTailH - this.prevVelTailH) / dt / spScale));
    const accFwdX = Math.max(-80, Math.min(80, (velDogX - this.prevVelDogX) / dt / spScale));

    this.prevNeckH = neckH;
    this.prevVelNeckH = velNeckH;
    this.prevTailH = tailH;
    this.prevVelTailH = velTailH;
    this.prevDogX = this.dogWorldX;
    this.prevVelDogX = velDogX;

    let tailDeg = this.tailSpring.step(accTailY + 0.55 * accFwdX, dt, this.springIntensity);
    const ruffDeg = this.ruffSpring.step(accNeckY + 0.45 * accFwdX, dt, this.springIntensity);
    const earDeg = this.earSpring.step(accNeckY - 0.40 * accFwdX, dt, this.springIntensity);

    if (this.happyWagTimer > 0) {
      const env = Math.min(1, this.happyWagTimer / 0.4);
      tailDeg += 9.5 * env * Math.sin(2 * Math.PI * 4.6 * this.simTime);
    }

    const [efbx, efby] = rotVec(this.restEarFOffset[0], this.restEarFOffset[1], headDegNow);
    const [eftx, efty] = rotVec(
      this.restEarFVec[0],
      this.restEarFVec[1],
      0.45 * headDegNow + 0.8 * earAlertDeg + 0.85 * earDeg
    );
    bones[5] = [
      [headPiv[0] + efbx, headPiv[1] + efby],
      [headPiv[0] + efbx + eftx, headPiv[1] + efby + efty],
    ];

    const [enbx, enby] = rotVec(this.restEarNOffset[0], this.restEarNOffset[1], headDegNow);
    const [entx, enty] = rotVec(
      this.restEarNVec[0],
      this.restEarNVec[1],
      0.45 * headDegNow + earAlertDeg + earDeg
    );
    bones[6] = [
      [headPiv[0] + enbx, headPiv[1] + enby],
      [headPiv[0] + enbx + entx, headPiv[1] + enby + enty],
    ];

    const [tvx, tvy] = rotVec(
      bones[7][1][0] - bones[7][0][0],
      bones[7][1][1] - bones[7][0][1],
      tailDeg
    );
    bones[7] = [
      [bones[0][0][0], bones[0][0][1]],
      [bones[0][0][0] + tvx, bones[0][0][1] + tvy],
    ];

    const [rvx, rvy] = rotVec(
      bones[2][1][0] - bones[2][0][0],
      bones[2][1][1] - bones[2][0][1],
      ruffDeg
    );
    bones[2] = [
      [bones[1][1][0], bones[1][1][1]],
      [bones[1][1][0] + rvx, bones[1][1][1] + rvy],
    ];

    this.liveBones = bones;
    this.pawLifts = lifts;

    // 4. Smooth camera tracking with velocity feedforward (zero lag while walking!)
    // + cinematic look-room ahead of Alf's muzzle in the direction of travel!
    const rawDogVelWorld = (this.dogWorldX - prevWorldXForCam) / dt;
    const alphaVel = 1 - Math.exp(-dt / 0.12);
    this.smoothTargetVelX += alphaVel * (rawDogVelWorld - this.smoothTargetVelX);

    const lookAheadSvg = this.postureAfter === "walk" ? 145 : 35;
    const targetCam = this.dogWorldX + this.facing * lookAheadSvg;
    const omegaC = 8.5;
    const zetaC = 0.96;
    const accCam =
      omegaC * omegaC * (targetCam - this.camWorldX) +
      2 * zetaC * omegaC * (this.smoothTargetVelX - this.camVelX);
    this.camVelX += accCam * dt;
    this.camWorldX += this.camVelX * dt;

    // Tight guard around targetCam so Alf never drifts near the screen edge
    const errToTarget = targetCam - this.camWorldX;
    const maxErrSvg = 95;
    if (errToTarget > maxErrSvg) {
      this.camWorldX = targetCam - maxErrSvg;
      this.camVelX = Math.max(this.camVelX, this.smoothTargetVelX);
    } else if (errToTarget < -maxErrSvg) {
      this.camWorldX = targetCam + maxErrSvg;
      this.camVelX = Math.min(this.camVelX, this.smoothTargetVelX);
    }

    // 5. Step Nordic scenery (startled birds, curious butterflies, drifting leaves)
    const invSc = 1 / Math.max(this.lastScale, 0.15);
    const ptrWorldX = this.camWorldX + (this.pointerX - 0.5 * this.lastCanvasW) * invSc;
    const ptrSvgY = this.bundle.groundNearY + (this.pointerY - this.lastGroundNearPxY) * invSc;
    this.scenery.step({
      dt,
      simTime: this.simTime,
      dogWorldX: this.dogWorldX,
      dogSpeedAbs: Math.abs(this.smoothTargetVelX),
      camWorldX: this.camWorldX,
      pointerDown: this.pointerDown && !this.isPetting,
      pointerWorldX: ptrWorldX,
      pointerSvgY: ptrSvgY,
      groundNearSvgY: this.bundle.groundNearY,
    });
    const earPerk = this.scenery.consumeEarPerkImpulse();
    if (earPerk > 0) {
      this.earSpring.vel += earPerk;
    }

    return {
      fps: Math.round(this.fpsSmooth),
      command: this.command,
      posture: this.postureAfter,
      facing: this.facing,
      autoTrainer: this.autoTrainer,
    };
  }

  renderToCanvas(ctx: CanvasRenderingContext2D, cssWidth: number, cssHeight: number): void {
    const W = cssWidth;
    const H = cssHeight;
    if (W < 10 || H < 10) return;

    const swayMul = this.handheldCamera ? 1 : 0;
    const swayX =
      swayMul *
      (3.6 * Math.sin(2 * Math.PI * 0.23 * this.simTime) +
        1.8 * Math.sin(2 * Math.PI * 0.51 * this.simTime + 1.3));
    const swayY =
      swayMul *
      (2.2 * Math.sin(2 * Math.PI * 0.29 * this.simTime + 0.4) +
        1.2 * Math.sin(2 * Math.PI * 0.63 * this.simTime + 2.1));
    const camZoom = 1 + swayMul * 0.01 * Math.sin(2 * Math.PI * 0.11 * this.simTime + 0.8);

    const isPortrait = W < H * 0.92;
    const charHeight = Math.max(this.bundle.charHeightSvg, 400);
    const charWidth = 700;
    const baseScale = isPortrait
      ? Math.min((0.46 * H) / charHeight, (0.64 * W) / charWidth)
      : Math.min((0.52 * H) / charHeight, (0.40 * W) / charWidth);
    const sc = baseScale * camZoom;
    const gNearSvg = this.bundle.groundNearY;
    const gFarSvg = this.bundle.groundFarY;

    const panelGroundNearY = (isPortrait ? 0.70 : 0.855) * H + swayY;
    const panelGroundFarY = panelGroundNearY - (gNearSvg - gFarSvg) * sc;
    const horizonY = panelGroundFarY - 26 * sc;
    const dogCxPx = 0.50 * W + (this.dogWorldX - this.camWorldX) * sc + swayX;
    this.lastCanvasW = W;

    // 1. Illustrated Nordic parallax scenery (mountains, spruces, birches, trail, birds & butterflies)
    const sceneryRenderArgs = {
      ctx,
      W,
      H,
      sc,
      simTime: this.simTime,
      camWorldX: this.camWorldX,
      dogWorldX: this.dogWorldX,
      dogSpeedAbs: Math.abs(this.smoothTargetVelX),
      swayX,
      horizonY,
      panelGroundNearY,
    };
    this.scenery.renderBackground(sceneryRenderArgs);

    // 2. Compute transforms for all 24 bones prior to LBS contour deformation
    for (let bi = 0; bi < 24; bi++) {
      const [[ax, ay], [bx, by]] = this.liveBones[bi];
      this.boneA1[bi * 2] = ax;
      this.boneA1[bi * 2 + 1] = ay;
      const vx = bx - ax;
      const vy = by - ay;
      const L1 = Math.max(Math.hypot(vx, vy), 1e-4);
      this.boneL1[bi] = L1;
      const ux = vx / L1;
      const uy = vy / L1;
      this.boneU1[bi * 2] = ux;
      this.boneU1[bi * 2 + 1] = uy;
      this.boneN1[bi * 2] = -uy;
      this.boneN1[bi * 2 + 1] = ux;

      const stretch = Math.max(0.86, Math.min(1.0, L1 / Math.max(this.restLengths[bi], 1e-4)));
      this.boneSPerp[bi] = 1 / Math.sqrt(stretch);

      const u0x = this.boneU0[bi * 2];
      const u0y = this.boneU0[bi * 2 + 1];
      this.boneCosDt[bi] = u0x * ux + u0y * uy;
      this.boneSinDt[bi] = u0x * uy - u0y * ux;
    }

    // Visual center of the full silhouette (tail 160 .. muzzle tip 844 -> ~485)
    // ensures symmetric framing and look-room ahead of the muzzle in both directions!
    const cxSvg = 485;
    const flipX = this.facing;
    const toPanelX = (xSvg: number) => dogCxPx + flipX * (xSvg - cxSvg) * sc;
    const toPanelY = (ySvg: number) => panelGroundNearY + (ySvg - gNearSvg) * sc;

    // Store screen-projected landmarks for accurate torso/head hit-testing (petting vs. luring!)
    this.lastScale = sc;
    this.lastDogCxPx = dogCxPx;
    this.lastGroundNearPxY = panelGroundNearY;
    const noseNow = this.liveBones[4][1];
    const headMidX = 0.5 * (this.liveBones[4][0][0] + noseNow[0]);
    const headMidY = 0.5 * (this.liveBones[4][0][1] + noseNow[1]);
    this.lastHeadPx = [toPanelX(headMidX), toPanelY(headMidY)];
    const xRumpPx = toPanelX(215);
    const xMuzzlePx = toPanelX(820);
    const topBodySvgY = Math.min(this.liveBones[4][0][1], this.liveBones[1][1][1]) - 35;
    this.lastAlfBoundsPx = [
      Math.min(xRumpPx, xMuzzlePx),
      toPanelY(topBodySvgY),
      Math.max(xRumpPx, xMuzzlePx),
      toPanelY(455),
    ];

    // 3. Dynamic ground contact shadows
    const b = this.liveBones;
    const pawSpecs: [number, number, number][] = [
      [0.5 * (b[14][1][0] + b[15][1][0]), gFarSvg, this.pawLifts[0]],
      [0.5 * (b[22][1][0] + b[23][1][0]), gFarSvg, this.pawLifts[1]],
      [0.5 * (b[10][1][0] + b[11][1][0]), gNearSvg, this.pawLifts[2]],
      [0.5 * (b[18][1][0] + b[19][1][0]), gNearSvg, this.pawLifts[3]],
    ];

    for (const [soleX, gY, liftS] of pawSpecs) {
      const px = toPanelX(soleX);
      const py = toPanelY(gY);
      const ck = Math.max(0.25, Math.min(1, 1 - liftS / (0.28 * this.bundle.restSpineLen)));
      const rx = 0.072 * this.bundle.restSpineLen * ck * sc;
      const ry = 0.019 * this.bundle.restSpineLen * ck * sc;
      ctx.fillStyle = `rgba(128, 118, 102, ${(0.42 * Math.pow(ck, 1.4)).toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(px, py, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // Subtle tactile ground ripple on paw touchdown and body settle
    if (this.groundRipples.length > 0) {
      ctx.save();
      for (const rp of this.groundRipples) {
        const uR = 1 - rp.life / (rp.maxR > 40 ? 0.48 : 0.36);
        const rx = (10 + rp.maxR * uR) * sc * 1.4;
        const ry = rx * 0.24;
        const rpx = dogCxPx + (rp.worldX - this.dogWorldX) * sc;
        const rpy = toPanelY(rp.ySvg);
        ctx.strokeStyle = `rgba(185, 92, 46, ${(0.52 * (1 - uR)).toFixed(3)})`;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.ellipse(rpx, rpy, rx, ry, 0, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    const bodyLow = Math.max(0, Math.min(1, (b[1][1][1] - 320) / 175));
    if (bodyLow > 0.05) {
      const bx = toPanelX(0.5 * (b[0][0][0] + b[1][1][0]) + 35);
      const by = toPanelY(gNearSvg);
      ctx.fillStyle = `rgba(122, 112, 96, ${(0.30 * bodyLow).toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(bx, by, 210 * sc * (0.55 + 0.45 * bodyLow), 10 * sc, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Real-time LBS deformation + smooth quadratic-curve rendering across all 6 layers!
    const baseSw = Math.max(1.9, 4.4 * sc);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const layer of this.layers) {
      const isFarLayer = layer.id === "far_hind" || layer.id === "far_fore";
      for (const c of layer.contours) {
        this.deformAndProject(c, toPanelX, toPanelY);

        if (c.fillHex) {
          let effFill = c.fillHex;
          if (isFarLayer) {
            effFill = this.farPlaneStyle === "shaded" ? "#E8E1D0" : "#F9F6EE";
          }
          ctx.fillStyle = this.showXRay ? "rgba(249, 246, 238, 0.72)" : effFill;
          ctx.beginPath();
          this.traceSmoothPath(ctx, c.panelXY, c.numVerts, c.closed);
          ctx.fill();
        }

        if (c.strokeWidthMul <= 0.01) continue;

        if (isFarLayer) {
          if (this.farPlaneStyle === "shaded") {
            ctx.strokeStyle = "#6E6A63";
            ctx.lineWidth = baseSw * c.strokeWidthMul;
          } else if (this.farPlaneStyle === "white_soft") {
            ctx.strokeStyle = "#78726A";
            ctx.lineWidth = baseSw * (c.strokeWidthMul * 0.90);
          } else {
            ctx.strokeStyle = "#262320";
            ctx.lineWidth = baseSw * 1.04;
          }
        } else {
          ctx.strokeStyle = c.strokeHex;
          ctx.lineWidth = baseSw * c.strokeWidthMul;
        }

        if (!c.openSeamMask) {
          ctx.beginPath();
          this.traceSmoothPath(ctx, c.panelXY, c.numVerts, c.closed);
          ctx.stroke();
        } else {
          this.strokeOpenMaskedPath(ctx, c.panelXY, c.openSeamMask, c.numVerts, c.closed);
        }
      }
    }

    // 5. Drifting foreground leaves + Treat / Handler's Hand + 3-step visual onboarding guide
    this.scenery.renderForegroundWhisper(sceneryRenderArgs);
    this.drawTreatAndBravo(ctx, toPanelX, toPanelY, dogCxPx, sc);
    this.drawOnboardingGuide(ctx, W, H, toPanelX, toPanelY, sc);

    // 6. Optional: X-Ray overlay of the 24 live bones (real-time technical view!)
    if (this.showXRay) {
      this.drawXRaySkeleton(ctx, toPanelX, toPanelY, sc);
    }
  }

  private deformAndProject(
    c: FastContour,
    toPanelX: (x: number) => number,
    toPanelY: (y: number) => number
  ): void {
    const m = c.numVerts;
    const bIdx = c.boneIdx;
    const wArr = c.weights;
    const aArr = c.alpha;
    const bArr = c.beta;
    const panel = c.panelXY;
    const gLim = c.groundYLimit;

    for (let i = 0; i < m; i++) {
      let ox = 0;
      let oy = 0;
      const base = i * 3;

      // 2D Dual-Quaternion anti-pinch compensation so limbs preserve volume under deep joint flexion!
      let zx = 0;
      let zy = 0;
      for (let j = 0; j < 3; j++) {
        const w = wArr[base + j];
        if (w < 1e-5) continue;
        const bi = bIdx[base + j];
        zx += w * this.boneCosDt[bi];
        zy += w * this.boneSinDt[bi];
      }
      const gamma = Math.hypot(zx, zy);
      const invGamma = Math.min(1.42, Math.max(1.0, 1.0 / Math.max(gamma, 0.70)));

      for (let j = 0; j < 3; j++) {
        const w = wArr[base + j];
        if (w < 1e-5) continue;
        const bi = bIdx[base + j];
        const ax = this.boneA1[bi * 2];
        const ay = this.boneA1[bi * 2 + 1];
        const ux = this.boneU1[bi * 2];
        const uy = this.boneU1[bi * 2 + 1];
        const nx = this.boneN1[bi * 2];
        const ny = this.boneN1[bi * 2 + 1];
        const along = aArr[base + j] * this.boneL1[bi];
        const perp = bArr[base + j] * this.boneSPerp[bi] * invGamma;

        ox += w * (ax + along * ux + perp * nx);
        oy += w * (ay + along * uy + perp * ny);
      }

      if (gLim !== null) {
        const cushion = 9;
        const excess = oy - (gLim - cushion);
        if (excess > 0) {
          oy = gLim - cushion + (cushion + 1.5) * (1 - Math.exp(-excess / (cushion + 1.5)));
        }
      }

      panel[i * 2] = toPanelX(ox);
      panel[i * 2 + 1] = toPanelY(oy);
    }
  }

  private traceSmoothPath(
    ctx: CanvasRenderingContext2D,
    pts: Float32Array,
    m: number,
    closed: boolean
  ): void {
    if (m < 3) {
      ctx.moveTo(pts[0], pts[1]);
      for (let i = 1; i < m; i++) ctx.lineTo(pts[i * 2], pts[i * 2 + 1]);
      if (closed) ctx.closePath();
      return;
    }

    if (closed) {
      const mx0 = 0.5 * (pts[(m - 1) * 2] + pts[0]);
      const my0 = 0.5 * (pts[(m - 1) * 2 + 1] + pts[1]);
      ctx.moveTo(mx0, my0);
      for (let i = 0; i < m; i++) {
        const next = (i + 1) % m;
        const cx = pts[i * 2];
        const cy = pts[i * 2 + 1];
        const mx = 0.5 * (cx + pts[next * 2]);
        const my = 0.5 * (cy + pts[next * 2 + 1]);
        ctx.quadraticCurveTo(cx, cy, mx, my);
      }
      ctx.closePath();
    } else {
      ctx.moveTo(pts[0], pts[1]);
      for (let i = 1; i < m - 1; i++) {
        const cx = pts[i * 2];
        const cy = pts[i * 2 + 1];
        const mx = 0.5 * (cx + pts[(i + 1) * 2]);
        const my = 0.5 * (cy + pts[(i + 1) * 2 + 1]);
        ctx.quadraticCurveTo(cx, cy, mx, my);
      }
      ctx.lineTo(pts[(m - 1) * 2], pts[(m - 1) * 2 + 1]);
    }
  }

  private strokeOpenMaskedPath(
    ctx: CanvasRenderingContext2D,
    pts: Float32Array,
    mask: Uint8Array,
    m: number,
    closed: boolean
  ): void {
    ctx.beginPath();
    let inSeg = false;
    const total = m + (closed ? 1 : 0);
    for (let k = 0; k < total; k++) {
      const idx = k % m;
      if (mask[idx]) {
        const px = pts[idx * 2];
        const py = pts[idx * 2 + 1];
        if (!inSeg) {
          ctx.moveTo(px, py);
          inSeg = true;
        } else {
          ctx.lineTo(px, py);
        }
      } else {
        inSeg = false;
      }
    }
    ctx.stroke();
  }

  private drawTreatAndBravo(
    ctx: CanvasRenderingContext2D,
    toPanelX: (x: number) => number,
    toPanelY: (y: number) => number,
    dogCxPx: number,
    sc: number
  ): void {
    const noseSvg = this.liveBones[4][1];
    const nosePxX = toPanelX(noseSvg[0]);
    const nosePxY = toPanelY(noseSvg[1]);

    if (this.treat.active) {
      const u = Math.min(1, this.treat.t / this.treat.dur);
      const startPxX = this.treat.customStartPx
        ? this.treat.customStartPx[0]
        : dogCxPx + (this.treat.startXWorld - this.dogWorldX) * sc;
      const startPxY = this.treat.customStartPx
        ? this.treat.customStartPx[1]
        : toPanelY(this.treat.startYSvg);

      const tx = (1 - u) * startPxX + u * nosePxX;
      const ty = (1 - u) * startPxY + u * nosePxY - 95 * sc * Math.sin(Math.PI * u);

      ctx.save();
      ctx.translate(tx, ty);
      ctx.rotate(u * 5.2 * this.facing);
      ctx.fillStyle = "#C97A42";
      ctx.strokeStyle = "#3A281C";
      ctx.lineWidth = Math.max(1.4, 2.2 * sc);
      const r = Math.max(5, 9 * sc);
      ctx.beginPath();
      ctx.roundRect(-r * 1.2, -r * 0.55, r * 2.4, r * 1.1, r * 0.45);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    if (this.treat.caughtFlash > 0) {
      const a = Math.min(1, this.treat.caughtFlash / 0.35);
      ctx.save();
      ctx.font = `700 ${Math.max(13, Math.round(18 * sc * 2.2))}px "Fraunces", serif`;
      ctx.fillStyle = `rgba(54, 118, 72, ${a.toFixed(3)})`;
      ctx.fillText(
        this.lang === "en" ? "Good boy, Alf!" : "Bravo, Alf!",
        nosePxX - 24,
        nosePxY - 36 * sc - (1 - a) * 18
      );
      ctx.restore();
    }

    // Draw the tactile "Handler's Hand" lure ring while the finger is held on the stage
    if (this.pointerDown && !this.isPetting) {
      ctx.save();
      ctx.strokeStyle = "rgba(200, 96, 46, 0.42)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 5]);
      ctx.beginPath();
      ctx.moveTo(this.pointerX, this.pointerY);
      ctx.lineTo(nosePxX, nosePxY);
      ctx.stroke();
      ctx.setLineDash([]);

      const pulseR = 18 + 3 * Math.sin(this.simTime * 8);
      ctx.strokeStyle = "rgba(200, 96, 46, 0.78)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(this.pointerX, this.pointerY, pulseR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = "#C97A42";
      ctx.beginPath();
      ctx.arc(this.pointerX, this.pointerY, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Minimal ink hearts while petting Alf!
    if (this.petHearts.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#C85A32";
      ctx.lineWidth = 2;
      for (const h of this.petHearts) {
        const a = Math.min(1, h.life / 0.5);
        ctx.globalAlpha = a;
        const s = 6.5;
        ctx.beginPath();
        ctx.moveTo(h.x, h.y + s * 0.6);
        ctx.bezierCurveTo(h.x - s, h.y - s * 0.3, h.x - s * 0.9, h.y - s, h.x, h.y - s * 0.35);
        ctx.bezierCurveTo(h.x + s * 0.9, h.y - s, h.x + s, h.y - s * 0.3, h.x, h.y + s * 0.6);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  /**
   * 3-gesture interactive visual onboarding guide (Monument Valley / Alto's Odyssey style):
   * 0: Press & drag forward -> Heel
   * 1: Lift upward -> Sit
   * 2: Lower toward the ground -> Down
   * 3: Permanently fades out, leaving the stage 100% clean!
   */
  private drawOnboardingGuide(
    ctx: CanvasRenderingContext2D,
    W: number,
    H: number,
    toPanelX: (x: number) => number,
    toPanelY: (y: number) => number,
    sc: number
  ): void {
    if (!this.onboardingEnabled) {
      this.ghostActive = false;
      return;
    }

    // Brief completion message (1.8s) once all 3 gestures succeed, then zero UI permanently!
    if (this.tutorialStep >= 3) {
      this.ghostActive = false;
      if (this.tutorialCongratsTimer <= 0) return;
      const a = Math.min(1, this.tutorialCongratsTimer / 0.55) * Math.min(1, (2.1 - this.tutorialCongratsTimer) / 0.25 + 0.2);
      this.drawGuidePill(
        ctx,
        W,
        0.5 * W,
        Math.max(46, 0.14 * H),
        this.lang === "en"
          ? "Nice! Tap Alf to toss a treat or stroke his back"
          : "Bravo! Atinge-l pe Alf pentru recompensă sau mângâie-l pe spate",
        3,
        a
      );
      return;
    }

    const noseSvg = this.liveBones[4][1];
    const nosePxX = toPanelX(noseSvg[0]);
    const nosePxY = toPanelY(noseSvg[1]);
    const spinePx = Math.max(115, this.bundle.restSpineLen * sc);
    const dir = this.facing;

    // Smooth cycle with a brief pause at the endpoint: u in [0, 1]
    const period = 2.15;
    const rawPhase = (this.simTime % period) / period;
    const movePhase = Math.min(1, rawPhase / 0.76);
    const u = movePhase * movePhase * (3 - 2 * movePhase);
    const endpointFade = rawPhase > 0.84 ? 1 - (rawPhase - 0.84) / 0.16 : 1;
    const alpha = Math.min(1, this.tutorialStepFade) * (0.86 + 0.14 * this.tutorialTapPulse);

    // If the user ALREADY has a finger down (e.g. walking in Step 1 and advancing to Step 2/3),
    // anchor the guide arrow right next to their finger so they can continue in one fluid motion!
    const anchorToFinger = this.pointerDown && !this.isPetting;

    let xStart = 0;
    let yStart = 0;
    let xEnd = 0;
    let yEnd = 0;
    let label = "";

    const safeMarginX = 52;
    const clampX = (x: number) => Math.max(safeMarginX, Math.min(W - safeMarginX, x));
    const clampY = (y: number) => Math.max(54, Math.min(H - 28, y));

    const baseAheadStart = clampX(nosePxX + dir * Math.max(68, 0.44 * spinePx));
    const baseAheadFar = clampX(nosePxX + dir * Math.max(175, 1.12 * spinePx));
    const midCorridorY = clampY(this.lastGroundNearPxY - 0.56 * spinePx);

    if (this.tutorialStep === 0) {
      xStart = baseAheadStart;
      yStart = midCorridorY;
      xEnd = baseAheadFar;
      yEnd = midCorridorY;
      // On narrow portrait screens near the edge, ensure the guide arrow is at least 75px long
      if (Math.abs(xEnd - xStart) < 75) {
        xStart = clampX(xEnd - dir * 85);
      }
      label =
        this.lang === "en"
          ? "Hold and drag forward · Walk"
          : "Ține apăsat și trage înainte · La pas";
    } else if (this.tutorialStep === 1) {
      const refX = anchorToFinger ? clampX(this.pointerX) : clampX(nosePxX + dir * Math.max(125, 0.80 * spinePx));
      const refY = anchorToFinger ? clampY(this.pointerY) : midCorridorY;
      xStart = refX;
      yStart = refY;
      xEnd = refX;
      yEnd = clampY(Math.min(refY - Math.max(76, 0.52 * spinePx), this.lastGroundNearPxY - 1.06 * spinePx));
      if (this.lang === "en") {
        label = anchorToFinger ? "Now lift your finger up · Sit" : "Hold and lift up · Sit";
      } else {
        label = anchorToFinger ? "Acum ridică degetul în sus · Șezi" : "Ține apăsat și ridică în sus · Șezi";
      }
    } else {
      const refX = anchorToFinger ? clampX(this.pointerX) : clampX(nosePxX + dir * Math.max(120, 0.76 * spinePx));
      const refY = anchorToFinger ? clampY(this.pointerY) : midCorridorY - 0.12 * spinePx;
      xStart = refX;
      yStart = refY;
      xEnd = refX;
      yEnd = clampY(this.lastGroundNearPxY - Math.max(24, 0.14 * spinePx));
      if (this.lang === "en") {
        label = anchorToFinger ? "Lower toward the ground · Lie down" : "Hold and lower down · Lie down";
      } else {
        label = anchorToFinger ? "Coboară degetul spre pământ · Culcat" : "Ține apăsat și coboară jos · Culcat";
      }
    }

    const gx = xStart + (xEnd - xStart) * u;
    const gy = yStart + (yEnd - yStart) * u;
    this.ghostTargetPx = [gx, gy];
    this.ghostActive = !anchorToFinger;

    ctx.save();
    ctx.globalAlpha = alpha;

    // 1. Fine dashed trajectory + destination arrowhead
    ctx.strokeStyle = "rgba(196, 92, 44, 0.58)";
    ctx.lineWidth = 2.0;
    ctx.setLineDash([5, 6]);
    ctx.beginPath();
    ctx.moveTo(xStart, yStart);
    ctx.lineTo(xEnd, yEnd);
    ctx.stroke();
    ctx.setLineDash([]);

    const ang = Math.atan2(yEnd - yStart, xEnd - xStart);
    const ah = 8.5;
    ctx.fillStyle = "rgba(196, 92, 44, 0.82)";
    ctx.beginPath();
    ctx.moveTo(xEnd + Math.cos(ang) * 3, yEnd + Math.sin(ang) * 3);
    ctx.lineTo(xEnd - Math.cos(ang - 0.55) * ah, yEnd - Math.sin(ang - 0.55) * ah);
    ctx.lineTo(xEnd - Math.cos(ang + 0.55) * ah, yEnd - Math.sin(ang + 0.55) * ah);
    ctx.closePath();
    ctx.fill();

    // 2. When the user is NOT holding a finger down, draw the animated ghost ring + gaze line toward Alf's nose!
    if (!anchorToFinger) {
      ctx.save();
      ctx.globalAlpha = alpha * endpointFade;

      ctx.strokeStyle = "rgba(200, 96, 46, 0.28)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([3, 5]);
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(nosePxX, nosePxY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Monument Valley-style concentric ripple (invites touch without looking like a button)
      const rippleR = 15 + 14 * rawPhase + 5 * this.tutorialTapPulse;
      ctx.strokeStyle = `rgba(200, 96, 46, ${(0.55 * (1 - rawPhase)).toFixed(3)})`;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(gx, gy, rippleR, 0, Math.PI * 2);
      ctx.stroke();

      // Main tactile ring + warm center dot
      ctx.fillStyle = "rgba(252, 249, 242, 0.86)";
      ctx.strokeStyle = "rgba(200, 96, 46, 0.92)";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(gx, gy, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#C8602E";
      ctx.beginPath();
      ctx.arc(gx, gy, 5.2, 0, Math.PI * 2);
      ctx.fill();

      // Minimalist ink hand/finger silhouette right beneath the ring
      this.drawMinimalHandCursor(ctx, gx + 8, gy + 12);
      ctx.restore();
    }

    // 3. Airy 3-step pill (● ○ ○) in the open sky, never covering Alf's muzzle!
    let pillCenterX = 0.5 * (xStart + xEnd);
    if (dir === 1) {
      pillCenterX = Math.max(pillCenterX, nosePxX + 168);
    } else {
      pillCenterX = Math.min(pillCenterX, nosePxX - 168);
    }
    const topMostY = Math.min(yStart, yEnd);
    const pillY = Math.max(46, Math.min(topMostY - 46, nosePxY - 42));
    this.drawGuidePill(ctx, W, pillCenterX, pillY, label, this.tutorialStep, alpha);

    ctx.restore();
  }

  private drawMinimalHandCursor(ctx: CanvasRenderingContext2D, x: number, y: number): void {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(-0.28);
    ctx.fillStyle = "#FAF7F0";
    ctx.strokeStyle = "#35312C";
    ctx.lineWidth = 1.6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Minimalist illustrated index-finger cursor
    ctx.beginPath();
    ctx.moveTo(-3.5, 4);
    ctx.lineTo(-3.5, -7.5);
    ctx.arc(0, -7.5, 3.5, Math.PI, 0, false);
    ctx.lineTo(3.5, 0.5);
    ctx.quadraticCurveTo(9.5, 1.5, 9.5, 7.5);
    ctx.quadraticCurveTo(9.5, 13.5, 2.5, 14.5);
    ctx.quadraticCurveTo(-5.5, 14.5, -6.5, 7.5);
    ctx.quadraticCurveTo(-6.5, 4.5, -3.5, 4);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  private drawGuidePill(
    ctx: CanvasRenderingContext2D,
    W: number,
    centerX: number,
    centerY: number,
    text: string,
    stepIdx: 0 | 1 | 2 | 3,
    alpha: number
  ): void {
    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.font = `600 13px "Plus Jakarta Sans", system-ui, sans-serif`;
    const textW = ctx.measureText(text).width;
    const dotsW = stepIdx < 3 ? 34 : 0;
    const padX = 15;
    const totalW = dotsW + textW + padX * 2;
    const pillH = 34;

    const leftX = Math.max(14, Math.min(W - totalW - 14, centerX - totalW * 0.5));
    const topY = centerY - pillH * 0.5;

    ctx.fillStyle = "rgba(252, 249, 242, 0.92)";
    ctx.strokeStyle = "rgba(196, 102, 54, 0.55)";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.roundRect(leftX, topY, totalW, pillH, 999);
    ctx.fill();
    ctx.stroke();

    let textStartX = leftX + padX;
    if (stepIdx < 3) {
      for (let d = 0; d < 3; d++) {
        const dx = leftX + padX + 4 + d * 10;
        const dy = centerY;
        ctx.beginPath();
        ctx.arc(dx, dy, 3.2, 0, Math.PI * 2);
        if (d < stepIdx) {
          ctx.fillStyle = "#3E7B52";
          ctx.fill();
        } else if (d === stepIdx) {
          ctx.fillStyle = "#C8602E";
          ctx.fill();
        } else {
          ctx.strokeStyle = "rgba(140, 130, 114, 0.7)";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      }
      textStartX += dotsW;
    }

    ctx.fillStyle = "#2A2622";
    ctx.textBaseline = "middle";
    ctx.fillText(text, textStartX, centerY + 0.5);
    ctx.restore();
  }

  private drawXRaySkeleton(
    ctx: CanvasRenderingContext2D,
    toPanelX: (x: number) => number,
    toPanelY: (y: number) => number,
    sc: number
  ): void {
    ctx.save();
    for (let bi = 0; bi < 24; bi++) {
      const [[ax, ay], [bx, by]] = this.liveBones[bi];
      const x0 = toPanelX(ax);
      const y0 = toPanelY(ay);
      const x1 = toPanelX(bx);
      const y1 = toPanelY(by);

      let col = "#D9822B"; // secondary physics (tail, ears, chest ruff)
      if (bi === 0 || bi === 1 || bi === 3 || bi === 4) col = "#1F6FEB"; // spine + head
      else if (bi >= 8 && bi <= 11) col = "#0E9F6E"; // near forelimb
      else if (bi >= 16 && bi <= 19) col = "#0E9F6E"; // near hindlimb
      else if ((bi >= 12 && bi <= 15) || (bi >= 20 && bi <= 23)) col = "#8B5CF6"; // far limbs

      ctx.strokeStyle = col;
      ctx.lineWidth = Math.max(2.2, 4.2 * sc);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();

      ctx.fillStyle = "#FFFFFF";
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x0, y0, Math.max(3, 4.5 * sc), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(x1, y1, Math.max(2.6, 3.8 * sc), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }
}
