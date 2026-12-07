import { describe, expect, it } from "vitest";
import {
  GESTURE_TUNING,
  GestureInterpreter,
  GestureReleaseAction,
  LureFrameContext,
} from "../src/engine/gestureInterpreter";

function makeCtx(overrides: Partial<LureFrameContext> = {}): LureFrameContext {
  return {
    restSpineLen: 360,
    scale: 0.45, // spinePx = 162 -> downEnter = 55.08, sitEnter = 158.76
    dogCxPx: 300,
    groundNearPxY: 360,
    headPx: [365, 250],
    postureAfter: "stand",
    facing: 1,
    lastFlipTime: -10,
    ...overrides,
  };
}

describe("GestureInterpreter (discrete swipes, taps, petting, and Schmitt-trigger luring)", () => {
  it("classifies discrete quick gestures via table-driven pointer trajectories", () => {
    const cases: {
      name: string;
      start: [number, number];
      end: [number, number];
      holdS: number;
      hitAlf: boolean;
      postureAfter: "stand" | "sit" | "down" | "walk";
      expected: GestureReleaseAction;
    }[] = [
      {
        name: "direct tap on Alf spawns a treat above finger",
        start: [310, 290],
        end: [312, 289],
        holdS: 0.09,
        hitAlf: true,
        postureAfter: "sit",
        expected: {
          type: "give_treat",
          originPx: [312, 289 - GESTURE_TUNING.DIRECT_TREAT_OFFSET_Y_PX],
        },
      },
      {
        name: "quick flick toward Alf's head tosses a treat from start point",
        start: [520, 290],
        end: [410, 255],
        holdS: 0.12,
        hitAlf: false,
        postureAfter: "sit",
        expected: { type: "give_treat", originPx: [520, 290] },
      },
      {
        name: "short upward swipe triggers sezi (sit)",
        start: [470, 290],
        end: [474, 232],
        holdS: 0.15,
        hitAlf: false,
        postureAfter: "stand",
        expected: { type: "command", command: "sezi", tutorialAchieved: "sit" },
      },
      {
        name: "short downward swipe triggers culcat (lie down)",
        start: [470, 220],
        end: [468, 282],
        holdS: 0.16,
        hitAlf: false,
        postureAfter: "sit",
        expected: { type: "command", command: "culcat", tutorialAchieved: "down" },
      },
      {
        name: "lateral left swipe flips heel direction to -1 and issues la_pas",
        start: [470, 260],
        end: [395, 265],
        holdS: 0.18,
        hitAlf: false,
        postureAfter: "sit",
        expected: { type: "heel_direction", facing: -1, command: "la_pas" },
      },
      {
        name: "open-space tap while walking issues stop",
        start: [510, 260],
        end: [512, 260],
        holdS: 0.08,
        hitAlf: false,
        postureAfter: "walk",
        expected: { type: "command", command: "stop" },
      },
      {
        name: "open-space tap while stationary perks ears/tail in place",
        start: [510, 260],
        end: [511, 261],
        holdS: 0.08,
        hitAlf: false,
        postureAfter: "sit",
        expected: { type: "command", command: "pe_loc", perkSprings: true },
      },
    ];

    for (const tc of cases) {
      const gi = new GestureInterpreter();
      gi.onPointerDown(tc.start[0], tc.start[1], 1.0, tc.hitAlf);
      gi.onPointerMove(tc.end[0], tc.end[1], tc.hitAlf);
      const res = gi.onPointerUp(tc.end[0], tc.end[1], 1.0 + tc.holdS, {
        headPx: [365, 250],
        postureAfter: tc.postureAfter,
        facing: 1,
      });
      expect(res, tc.name).toEqual(tc.expected);
    }
  });

  it("distinguishes petting strokes on Alf from external hand-luring", () => {
    const gi = new GestureInterpreter();
    gi.onPointerDown(305, 285, 0, true);
    expect(gi.onPointerMove(315, 285, true).petStroke).toBe(false); // 10 px <= 22 px
    expect(gi.onPointerMove(332, 285, true).petStroke).toBe(true); // 27 px > 22 px
    expect(gi.isPetting).toBe(true);
    expect(gi.isActivelyLuring).toBe(false);

    // Releasing after petting must NOT fire an accidental treat tap or swipe command
    const release = gi.onPointerUp(332, 285, 0.2, {
      headPx: [365, 250],
      postureAfter: "sit",
      facing: 1,
    });
    expect(release).toEqual({ type: "none" });
  });

  it("enforces wide horizontal Schmitt-trigger hysteresis (98 px start vs. 42 px stop) during walk luring", () => {
    const gi = new GestureInterpreter();
    let ctx = makeCtx({ postureAfter: "sit" });

    // Hold in mid-corridor (distToFloor = 360 - 255 = 105 px, safely between 55 and 159)
    // Start 80 px ahead of nose (365 + 80 = 445 < 98 px): should NOT start walking yet
    gi.onPointerDown(445, 255, 1.0, false);
    expect(gi.stepLuring(1 / 60, 1.15, ctx).action).toEqual({ type: "none" });

    // Pull forward to 120 px ahead of nose (365 + 120 = 485 > 98 px): starts walking!
    gi.onPointerMove(485, 255, false);
    const startStep = gi.stepLuring(1 / 60, 1.2, ctx);
    expect(startStep.action).toEqual({ type: "command", command: "la_pas" });
    expect(gi.lureWalkActive).toBe(true);

    // Dog catches up partway so hand is now 65 px ahead of nose (between 42 and 98 hysteresis band):
    // must KEEP walking without stuttering or flipping back to stop!
    ctx = makeCtx({ postureAfter: "walk", headPx: [420, 250] }); // aheadOfNose = 485 - 420 = 65 px
    expect(gi.stepLuring(1 / 60, 1.9, ctx).action).toEqual({ type: "none" });
    expect(gi.lureWalkActive).toBe(true);

    // Dog reaches the hand (< 42 px ahead of nose): smoothly issues stop
    ctx = makeCtx({ postureAfter: "walk", headPx: [452, 250] }); // aheadOfNose = 33 px < 42 px
    expect(gi.stepLuring(1 / 60, 2.0, ctx).action).toEqual({
      type: "command",
      command: "stop",
    });
    expect(gi.lureWalkActive).toBe(false);
  });

  it("latches SIT against vertical thumb drift and unlatches cleanly on forward pull or downward drop", () => {
    const gi = new GestureInterpreter();
    let ctx = makeCtx({ postureAfter: "walk" });

    // Start in mid-corridor ahead of nose (y = 255), then lift by 50 px to y = 205
    // (liftedUpDelta = 50 > 42, distToFloor = 155 > 100.44 -> triggers relative-lift Sit!)
    gi.onPointerDown(490, 255, 1.0, false);
    gi.onPointerMove(490, 205, false);
    const sitRes = gi.stepLuring(1 / 60, 1.2, ctx);
    expect(sitRes.action).toEqual({
      type: "command",
      command: "sezi",
      tutorialAchieved: "sit",
    });
    expect(gi.lureLatchedZone).toBe("sit");

    // Thumb drifts down 40 px into mid-corridor (y = 245 -> loweredDownDelta = 40 <= 52,
    // distToFloor = 115 < sitExitDist 120.76) WITHOUT pulling forward (< 48 px):
    // must stay latched in Sit instead of fighting Walk!
    ctx = makeCtx({ postureAfter: "sit" });
    gi.onPointerMove(505, 245, false); // dx = +15 px <= 48 px, dy = +40 px <= 52 px
    const driftRes = gi.stepLuring(1 / 60, 2.0, ctx);
    expect(driftRes.action).toEqual({ type: "none" });
    expect(gi.lureLatchedZone).toBe("sit");

    // Pulling clearly forward (> 48 px from latch X=490 -> X=545) in mid-corridor unlatches Sit and resumes Walk!
    gi.onPointerMove(545, 245, false); // aheadOfNose = 545 - 365 = 180 > 98
    const resumeWalk = gi.stepLuring(1 / 60, 2.1, ctx);
    expect(gi.lureLatchedZone).toBe("none");
    expect(resumeWalk.action).toEqual({ type: "command", command: "la_pas" });
  });

  it("scales posture thresholds safely on compact mobile viewports and flips direction when hand moves behind Alf", () => {
    const gi = new GestureInterpreter();
    // Compact mobile scale where restSpineLen * scale < 120 -> clamped to MIN_SPINE_REF_PX (120)
    const mobileCtx = makeCtx({
      scale: 0.25,
      dogCxPx: 220,
      headPx: [265, 220],
      groundNearPxY: 280,
      postureAfter: "sit",
    });

    // Move hand behind Alf's rump (x = 50 -> dxDogSigned = -170 < -145) -> triggers about-face turn
    gi.onPointerDown(50, 210, 2.0, false);
    const turnRes = gi.stepLuring(1 / 60, 2.15, mobileCtx);
    expect(turnRes.action).toEqual({ type: "flip_direction" });

    // Lowering near floor ahead of Alf (y = 245 -> distToFloor = 35 < downEnter 52) triggers culcat
    const gi2 = new GestureInterpreter();
    gi2.onPointerDown(330, 245, 3.0, false);
    const downRes = gi2.stepLuring(1 / 60, 3.15, mobileCtx);
    expect(downRes.action).toEqual({
      type: "command",
      command: "culcat",
      tutorialAchieved: "down",
    });
  });
});
