/**
 * Pure 2D touch & mouse gesture state machine ("Handler's Hand") for Alf.
 *
 * Why a Schmitt-trigger hysteresis state machine instead of simple zone rectangles?
 * On a phone screen held in Landscape (~390x844 rotated), a user's thumb naturally drifts
 * 15-25 px vertically while pulling Alf forward along the trail. Without wide asymmetric
 * enter/exit bands (e.g. walk starts > 98 px ahead of nose and only stops < 42 px; sit/down
 * latch until an explicit counter-move or > 48-54 px forward pull), upward Sit and forward
 * Walk constantly fight each other near Alf's head.
 *
 * Real-world limits:
 * - Tuned for Landscape viewports or desktop canvases where `spinePx >= 120`. On narrow
 *   Portrait phones (< 420 px wide), horizontal room ahead of Alf's nose shrinks rapidly,
 *   which is why the main mobile UI prompts rotating to Landscape for comfortable luring.
 */

export type GesturePosture = "stand" | "sit" | "down" | "walk";
export type LatchedLureZone = "none" | "sit" | "down";

export const GESTURE_TUNING = {
  /** Minimum finger travel (px) on Alf's body before classifying touch as petting rather than a tap. */
  PET_MIN_TRAVEL_PX: 22,
  /** Maximum hold duration (s) for discrete taps, swipes, and treat-toss flicks. */
  QUICK_GESTURE_MAX_HOLD_S: 0.34,
  /** Minimum denominator (s) when computing swipe/flick velocity to prevent zero-division spikes. */
  VELOCITY_MIN_DT_S: 0.03,
  /** Maximum pointer displacement (px) for a stationary tap. */
  TAP_MAX_DIST_PX: 16,
  /** Vertical offset (px) above tap point where a direct-tap treat spawns. */
  DIRECT_TREAT_OFFSET_Y_PX: 55,

  /** Minimum travel (px), speed (px/s), head-approach gain (px), and end proximity (px) for a treat flick. */
  FLICK_MIN_DIST_PX: 34,
  FLICK_MIN_VEL_PX_PER_S: 460,
  FLICK_APPROACH_GAIN_PX: 25,
  FLICK_MAX_HEAD_DIST_PX: 240,

  /** Minimum axis displacement (px) and axis-dominance ratio for discrete directional swipes. */
  VERTICAL_SWIPE_MIN_DY_PX: 34,
  LATERAL_SWIPE_MIN_DX_PX: 40,
  SWIPE_AXIS_DOMINANCE_RATIO: 1.2,

  /** Hold duration (s) before continuous hand-luring engages. */
  LURE_ENGAGE_HOLD_S: 0.1,
  /** Floor on projected spine length (px) so thresholds stay usable on compact screens. */
  MIN_SPINE_REF_PX: 120,
  /** Minimum time (s) between consecutive lured posture switches to prevent rapid oscillation. */
  POSTURE_SWITCH_COOLDOWN_S: 0.65,

  /** Distance behind Alf's center (px / spine ratio) and cooldown (s) to trigger an about-face turn. */
  TURN_BEHIND_MIN_PX: 145,
  TURN_BEHIND_SPINE_RATIO: 0.88,
  TURN_COOLDOWN_S: 0.85,

  /** Signed X guard (px relative to dog center) preventing sit/down triggers when hand is behind Alf. */
  LURE_REAR_GUARD_PX: -55,

  /** Lower ground-band Schmitt trigger for `culcat` (Lie down). */
  DOWN_ENTER_MIN_PX: 52,
  DOWN_ENTER_SPINE_RATIO: 0.34,
  DOWN_EXIT_HYSTERESIS_PX: 36,
  DOWN_REL_DROP_TRIGGER_PX: 50,
  DOWN_REL_MAX_FLOOR_MIN_PX: 96,
  DOWN_REL_MAX_FLOOR_SPINE_RATIO: 0.6,

  /** Upper band Schmitt trigger for `sezi` (Sit). */
  SIT_ENTER_MIN_PX: 150,
  SIT_ENTER_SPINE_RATIO: 0.98,
  SIT_EXIT_HYSTERESIS_PX: 38,
  SIT_REL_LIFT_TRIGGER_PX: 42,
  SIT_REL_MIN_FLOOR_MIN_PX: 98,
  SIT_REL_MIN_FLOOR_SPINE_RATIO: 0.62,

  /** Asymmetric unlatch thresholds once latched into `sit` or `down`. */
  SIT_UNLATCH_FORWARD_PX: 48,
  SIT_UNLATCH_DROP_PX: 52,
  DOWN_UNLATCH_FORWARD_PX: 54,
  DOWN_UNLATCH_LIFT_PX: 44,
  DOWN_UNLATCH_FWD_LIFT_PX: 24,

  /** Exponential drift rate (1/s) adapting the vertical anchor during horizontal mid-corridor luring. */
  ANCHOR_DRIFT_RATE_PER_S: 2.4,

  /** Horizontal Schmitt trigger ahead of nose (px) for starting vs. stopping lured walking. */
  WALK_START_AHEAD_PX: 98,
  WALK_STOP_AHEAD_PX: 42,
  WALK_SPEED_REF_AHEAD_PX: 165,
  WALK_SPEED_MIN_MUL: 0.74,
  WALK_SPEED_MAX_MUL: 1.32,
} as const;

export type GestureReleaseAction =
  | { type: "none" }
  | { type: "stop_lure_walk" }
  | { type: "give_treat"; originPx: [number, number] }
  | {
      type: "command";
      command: "sezi" | "culcat" | "stop" | "pe_loc";
      tutorialAchieved?: "sit" | "down";
      perkSprings?: boolean;
    }
  | { type: "heel_direction"; facing: 1 | -1; command: "la_pas" };

export type LureStepAction =
  | { type: "none" }
  | { type: "flip_direction" }
  | {
      type: "command";
      command: "sezi" | "culcat" | "la_pas" | "stop";
      tutorialAchieved?: "sit" | "down";
    };

export interface LureFrameContext {
  restSpineLen: number;
  scale: number;
  dogCxPx: number;
  groundNearPxY: number;
  headPx: [number, number];
  postureAfter: GesturePosture;
  facing: 1 | -1;
  lastFlipTime: number;
}

export interface LureStepResult {
  /** Smoothed head/gaze tracking angle in degrees, or `null` when finger is not actively luring. */
  gazeDeg: number | null;
  /** Updated walk speed multiplier when horizontal luring drives trot speed. */
  walkSpeedMul?: number;
  action: LureStepAction;
}

export class GestureInterpreter {
  pointerDown = false;
  pointerStartX = 0;
  pointerStartY = 0;
  pointerX = 0;
  pointerY = 0;
  pointerDownSimTime = 0;
  pointerTravel = 0;
  startedOnAlf = false;
  isPetting = false;
  lureWalkActive = false;
  lureAnchorY = 0;
  lureLatchedZone: LatchedLureZone = "none";
  lureLatchedX = 0;
  lastLureCmdTime = -10;

  private customGazeDeg = 0;
  private hasCustomGaze = false;

  get isActivelyLuring(): boolean {
    return this.pointerDown && !this.isPetting;
  }

  onPointerDown(px: number, py: number, simTime: number, hitAlf: boolean): void {
    this.pointerDown = true;
    this.pointerStartX = px;
    this.pointerStartY = py;
    this.pointerX = px;
    this.pointerY = py;
    this.lureAnchorY = py;
    this.lureLatchedZone = "none";
    this.lureLatchedX = px;
    this.pointerDownSimTime = simTime;
    this.pointerTravel = 0;
    this.startedOnAlf = hitAlf;
    this.isPetting = false;
    this.lureWalkActive = false;
  }

  onPointerMove(px: number, py: number, hitAlf: boolean): { petStroke: boolean } {
    if (!this.pointerDown) return { petStroke: false };
    const segDist = Math.hypot(px - this.pointerX, py - this.pointerY);
    this.pointerTravel += segDist;
    this.pointerX = px;
    this.pointerY = py;

    if (
      this.startedOnAlf &&
      !this.lureWalkActive &&
      hitAlf &&
      this.pointerTravel > GESTURE_TUNING.PET_MIN_TRAVEL_PX
    ) {
      this.isPetting = true;
      return { petStroke: true };
    }
    return { petStroke: false };
  }

  onPointerUp(
    px: number,
    py: number,
    simTime: number,
    ctx: { headPx: [number, number]; postureAfter: GesturePosture; facing: 1 | -1 }
  ): GestureReleaseAction {
    if (!this.pointerDown) return { type: "none" };
    this.pointerDown = false;
    const holdDur = simTime - this.pointerDownSimTime;
    const dx = px - this.pointerStartX;
    const dy = py - this.pointerStartY;
    const dist = Math.hypot(dx, dy);

    this.hasCustomGaze = false;
    this.lureLatchedZone = "none";

    if (this.isPetting) {
      this.isPetting = false;
      return { type: "none" };
    }

    if (this.lureWalkActive) {
      this.lureWalkActive = false;
      if (ctx.postureAfter === "walk") {
        return { type: "stop_lure_walk" };
      }
      return { type: "none" };
    }

    if (holdDur < GESTURE_TUNING.QUICK_GESTURE_MAX_HOLD_S) {
      const vel = dist / Math.max(holdDur, GESTURE_TUNING.VELOCITY_MIN_DT_S);
      const distToHeadEnd = Math.hypot(px - ctx.headPx[0], py - ctx.headPx[1]);
      const distToHeadStart = Math.hypot(
        this.pointerStartX - ctx.headPx[0],
        this.pointerStartY - ctx.headPx[1]
      );

      if (dist < GESTURE_TUNING.TAP_MAX_DIST_PX && this.startedOnAlf) {
        return {
          type: "give_treat",
          originPx: [px, py - GESTURE_TUNING.DIRECT_TREAT_OFFSET_Y_PX],
        };
      }

      if (
        dist > GESTURE_TUNING.FLICK_MIN_DIST_PX &&
        vel > GESTURE_TUNING.FLICK_MIN_VEL_PX_PER_S &&
        distToHeadEnd < distToHeadStart - GESTURE_TUNING.FLICK_APPROACH_GAIN_PX &&
        distToHeadEnd < GESTURE_TUNING.FLICK_MAX_HEAD_DIST_PX
      ) {
        return {
          type: "give_treat",
          originPx: [this.pointerStartX, this.pointerStartY],
        };
      }

      if (
        dy < -GESTURE_TUNING.VERTICAL_SWIPE_MIN_DY_PX &&
        Math.abs(dy) > GESTURE_TUNING.SWIPE_AXIS_DOMINANCE_RATIO * Math.abs(dx)
      ) {
        return { type: "command", command: "sezi", tutorialAchieved: "sit" };
      }

      if (
        dy > GESTURE_TUNING.VERTICAL_SWIPE_MIN_DY_PX &&
        Math.abs(dy) > GESTURE_TUNING.SWIPE_AXIS_DOMINANCE_RATIO * Math.abs(dx)
      ) {
        return { type: "command", command: "culcat", tutorialAchieved: "down" };
      }

      if (
        Math.abs(dx) > GESTURE_TUNING.LATERAL_SWIPE_MIN_DX_PX &&
        Math.abs(dx) > GESTURE_TUNING.SWIPE_AXIS_DOMINANCE_RATIO * Math.abs(dy)
      ) {
        const wantFacing: 1 | -1 = dx >= 0 ? 1 : -1;
        return { type: "heel_direction", facing: wantFacing, command: "la_pas" };
      }

      if (dist < GESTURE_TUNING.TAP_MAX_DIST_PX) {
        if (ctx.postureAfter === "walk") {
          return { type: "command", command: "stop" };
        }
        return { type: "command", command: "pe_loc", perkSprings: true };
      }
    }

    return { type: "none" };
  }

  stepLuring(dt: number, simTime: number, ctx: LureFrameContext): LureStepResult {
    if (!this.pointerDown || this.isPetting) {
      this.hasCustomGaze = false;
      return { gazeDeg: null, action: { type: "none" } };
    }

    const dxHead = (this.pointerX - ctx.headPx[0]) * ctx.facing;
    const dyHead = this.pointerY - ctx.headPx[1];
    const targetAng = (Math.atan2(dyHead, Math.max(45, dxHead + 65)) * 180) / Math.PI;
    const clampedGaze = Math.max(-26, Math.min(24, targetAng));
    this.customGazeDeg = this.hasCustomGaze
      ? 0.84 * this.customGazeDeg + 0.16 * clampedGaze
      : clampedGaze;
    this.hasCustomGaze = true;

    const holdDur = simTime - this.pointerDownSimTime;
    if (holdDur < GESTURE_TUNING.LURE_ENGAGE_HOLD_S) {
      return { gazeDeg: this.customGazeDeg, action: { type: "none" } };
    }

    const spinePx = Math.max(GESTURE_TUNING.MIN_SPINE_REF_PX, ctx.restSpineLen * ctx.scale);
    const dxDogSigned = (this.pointerX - ctx.dogCxPx) * ctx.facing;
    const aheadOfNose = (this.pointerX - ctx.headPx[0]) * ctx.facing;
    const distToFloor = ctx.groundNearPxY - this.pointerY;

    const canSwitchPosture =
      simTime - this.lastLureCmdTime >= GESTURE_TUNING.POSTURE_SWITCH_COOLDOWN_S;

    // A. Hand moved clearly behind Alf's rump -> turn around to face the hand
    if (
      dxDogSigned <
        -Math.max(
          GESTURE_TUNING.TURN_BEHIND_MIN_PX,
          GESTURE_TUNING.TURN_BEHIND_SPINE_RATIO * spinePx
        ) &&
      simTime - ctx.lastFlipTime >= GESTURE_TUNING.TURN_COOLDOWN_S
    ) {
      this.lureAnchorY = this.pointerY;
      this.lureLatchedZone = "none";
      return { gazeDeg: this.customGazeDeg, action: { type: "flip_direction" } };
    }

    const downEnterDist = Math.max(
      GESTURE_TUNING.DOWN_ENTER_MIN_PX,
      GESTURE_TUNING.DOWN_ENTER_SPINE_RATIO * spinePx
    );
    const downExitDist = downEnterDist + GESTURE_TUNING.DOWN_EXIT_HYSTERESIS_PX;
    const sitEnterDist = Math.max(
      GESTURE_TUNING.SIT_ENTER_MIN_PX,
      GESTURE_TUNING.SIT_ENTER_SPINE_RATIO * spinePx
    );
    const sitExitDist = sitEnterDist - GESTURE_TUNING.SIT_EXIT_HYSTERESIS_PX;

    const liftedUpDelta = this.lureAnchorY - this.pointerY;
    const loweredDownDelta = this.pointerY - this.lureAnchorY;

    // Schmitt-trigger unlatching
    if (this.lureLatchedZone === "sit") {
      const movedForwardAgain =
        (this.pointerX - this.lureLatchedX) * ctx.facing >
        GESTURE_TUNING.SIT_UNLATCH_FORWARD_PX;
      if (
        distToFloor < downEnterDist ||
        loweredDownDelta > GESTURE_TUNING.SIT_UNLATCH_DROP_PX
      ) {
        this.lureLatchedZone = "none";
      } else if (distToFloor < sitExitDist && movedForwardAgain) {
        this.lureLatchedZone = "none";
      }
    } else if (this.lureLatchedZone === "down") {
      const movedForwardAgain =
        (this.pointerX - this.lureLatchedX) * ctx.facing >
        GESTURE_TUNING.DOWN_UNLATCH_FORWARD_PX;
      if (
        liftedUpDelta > GESTURE_TUNING.DOWN_UNLATCH_LIFT_PX ||
        distToFloor > sitEnterDist
      ) {
        this.lureLatchedZone = "none";
      } else if (
        distToFloor > downExitDist &&
        movedForwardAgain &&
        liftedUpDelta > GESTURE_TUNING.DOWN_UNLATCH_FWD_LIFT_PX
      ) {
        this.lureLatchedZone = "none";
      }
    }

    // B. Lure DOWN toward ground ahead of Alf -> CULCAT
    const wantDown =
      dxDogSigned > GESTURE_TUNING.LURE_REAR_GUARD_PX &&
      (distToFloor < downEnterDist ||
        (loweredDownDelta > GESTURE_TUNING.DOWN_REL_DROP_TRIGGER_PX &&
          distToFloor <
            Math.max(
              GESTURE_TUNING.DOWN_REL_MAX_FLOOR_MIN_PX,
              GESTURE_TUNING.DOWN_REL_MAX_FLOOR_SPINE_RATIO * spinePx
            )));

    if (wantDown) {
      if (ctx.postureAfter !== "down" && canSwitchPosture) {
        this.lureWalkActive = false;
        this.lastLureCmdTime = simTime;
        this.lureAnchorY = this.pointerY;
        this.lureLatchedZone = "down";
        this.lureLatchedX = this.pointerX;
        return {
          gazeDeg: this.customGazeDeg,
          action: { type: "command", command: "culcat", tutorialAchieved: "down" },
        };
      }
      return { gazeDeg: this.customGazeDeg, action: { type: "none" } };
    }

    // C. Lure UP ahead of Alf -> SEZI
    const wantSit =
      dxDogSigned > GESTURE_TUNING.LURE_REAR_GUARD_PX &&
      (distToFloor > sitEnterDist ||
        (liftedUpDelta > GESTURE_TUNING.SIT_REL_LIFT_TRIGGER_PX &&
          distToFloor >
            Math.max(
              GESTURE_TUNING.SIT_REL_MIN_FLOOR_MIN_PX,
              GESTURE_TUNING.SIT_REL_MIN_FLOOR_SPINE_RATIO * spinePx
            )));

    if (wantSit && this.lureLatchedZone !== "sit") {
      if (ctx.postureAfter !== "sit" && canSwitchPosture) {
        this.lureWalkActive = false;
        this.lastLureCmdTime = simTime;
        this.lureAnchorY = this.pointerY;
        this.lureLatchedZone = "sit";
        this.lureLatchedX = this.pointerX;
        return {
          gazeDeg: this.customGazeDeg,
          action: { type: "command", command: "sezi", tutorialAchieved: "sit" },
        };
      } else if (ctx.postureAfter === "sit") {
        this.lureLatchedZone = "sit";
        this.lureLatchedX = this.pointerX;
        this.lureAnchorY = this.pointerY;
      }
      return { gazeDeg: this.customGazeDeg, action: { type: "none" } };
    }

    if (this.lureLatchedZone === "sit" || this.lureLatchedZone === "down") {
      return { gazeDeg: this.customGazeDeg, action: { type: "none" } };
    }

    this.lureAnchorY +=
      (this.pointerY - this.lureAnchorY) *
      Math.min(1, dt * GESTURE_TUNING.ANCHOR_DRIFT_RATE_PER_S);

    // D. Lure FORWARD in mid-corridor -> LA PAS / STOP
    if (
      aheadOfNose > GESTURE_TUNING.WALK_START_AHEAD_PX &&
      distToFloor >= downEnterDist &&
      distToFloor <= sitEnterDist
    ) {
      this.lureWalkActive = true;
      const walkSpeedMul = Math.max(
        GESTURE_TUNING.WALK_SPEED_MIN_MUL,
        Math.min(
          GESTURE_TUNING.WALK_SPEED_MAX_MUL,
          aheadOfNose / GESTURE_TUNING.WALK_SPEED_REF_AHEAD_PX
        )
      );
      if (ctx.postureAfter !== "walk" && canSwitchPosture) {
        this.lastLureCmdTime = simTime;
        return {
          gazeDeg: this.customGazeDeg,
          walkSpeedMul,
          action: { type: "command", command: "la_pas" },
        };
      }
      return { gazeDeg: this.customGazeDeg, walkSpeedMul, action: { type: "none" } };
    } else if (
      this.lureWalkActive &&
      aheadOfNose < GESTURE_TUNING.WALK_STOP_AHEAD_PX &&
      ctx.postureAfter === "walk"
    ) {
      this.lureWalkActive = false;
      this.lastLureCmdTime = simTime;
      this.lureAnchorY = this.pointerY;
      return {
        gazeDeg: this.customGazeDeg,
        action: { type: "command", command: "stop" },
      };
    }

    return { gazeDeg: this.customGazeDeg, action: { type: "none" } };
  }
}
