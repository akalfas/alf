import { describe, expect, it } from "vitest";
import {
  evaluateRightAlignedAudioGate,
  KWS_GATE_TUNING,
  KwsDecisionTracker,
} from "../src/voice/worker/kwsGating";

function makeActiveRightWindow(): Float32Array {
  // Quiet ambient floor (0..7200) + clear voice burst in rightmost 550 ms (10000..15000)
  const buf = new Float32Array(16000);
  for (let i = 0; i < 16000; i++) {
    buf[i] = 0.0004 * Math.sin(i * 0.17);
  }
  for (let i = 10500; i < 14800; i++) {
    buf[i] = 0.14 * Math.sin(i * 0.31);
  }
  return buf;
}

describe("KWS right-aligned audio gating & KwsDecisionTracker", () => {
  it("blocks pure silence and uniform room hum below the 1.45x ambient-floor ratio", () => {
    const silence = new Float32Array(16000);
    expect(evaluateRightAlignedAudioGate(silence)).toBe(false);

    // Uniform stationary fan hum across all 10 blocks -> rightRms === minBlockRms (< 1.45x)
    const stationaryHum = new Float32Array(16000);
    for (let i = 0; i < 16000; i++) {
      stationaryHum[i] = 0.02 * Math.sin((2 * Math.PI * 120 * i) / 16000);
    }
    expect(evaluateRightAlignedAudioGate(stationaryHum)).toBe(false);
  });

  it("blocks stale left-edge speech ~750 ms after finishing 'Pas' (preventing phantom 'Bravo' triggers)", () => {
    // Regression test for the real circular-buffer bug:
    // After speaking 'Pas', ~750 ms of silence pushes the remaining syllable into samples[0..4200]
    // while the rightmost 550 ms (samples[7200..16000]) has returned to quiet room tone.
    const staleLeft = new Float32Array(16000);
    for (let i = 0; i < 16000; i++) {
      staleLeft[i] = 0.002 * Math.sin(i * 0.19); // quiet room tone above MIN_RIGHT_PEAK
    }
    for (let i = 400; i < 4200; i++) {
      staleLeft[i] = 0.22 * Math.sin(i * 0.29); // leftover 'Pas' energy exiting far-left edge
    }

    expect(evaluateRightAlignedAudioGate(staleLeft)).toBe(false);

    // Even if the CNN produces high 'bravo' logits on that truncated left-edge fragment,
    // KwsDecisionTracker must suppress detection!
    const tracker = new KwsDecisionTracker();
    const phantomBravoLogits = [-2, -2, -2, -2, 6.5, -3, -3]; // >98% softmax on 'bravo' (idx 4)
    const res = tracker.evaluateLogits(phantomBravoLogits, staleLeft, 1000);
    expect(res.detected).toBeNull();
  });

  it("detects valid right-aligned commands, enforces global (420 ms) and same-command (650 ms) cooldowns, and resets smoothing history", () => {
    const tracker = new KwsDecisionTracker();
    const activeAudio = makeActiveRightWindow();
    const pasLogits = [-3, -3, 5.2, -2, -3, -3, -3]; // strong 'pas' (idx 2, monosyllable)
    const seziLogits = [5.5, -3, -3, -3, -3, -3, -3]; // strong 'sezi' (idx 0, disyllable)

    // First utterance at t = 1000 ms fires 'pas'
    const first = tracker.evaluateLogits(pasLogits, activeAudio, 1000);
    expect(first.detected?.command).toBe("pas");
    expect(first.detected?.confidence).toBeGreaterThan(0.95);

    // Immediate repeat of 'pas' 300 ms later is blocked by cooldown
    const tooSoonSame = tracker.evaluateLogits(pasLogits, activeAudio, 1300);
    expect(tooSoonSame.detected).toBeNull();

    // Different command ('sezi') at +350 ms (< 420 ms global cooldown) is also blocked
    const tooSoonDifferent = tracker.evaluateLogits(seziLogits, activeAudio, 1350);
    expect(tooSoonDifferent.detected).toBeNull();

    // Disyllables ('sezi') require 3-frame smoothing (~105 ms) to cross 0.84 after a prior 'pas' frame:
    // frame 2 of 'sezi' at +430 ms averages [pas, sezi, sezi] (~0.66 < 0.84), then frame 3 at +465 ms fires!
    const warmingDisyllable = tracker.evaluateLogits(
      seziLogits,
      activeAudio,
      1000 + KWS_GATE_TUNING.GLOBAL_ANY_CMD_COOLDOWN_MS + 10
    );
    expect(warmingDisyllable.detected).toBeNull();

    const validDifferent = tracker.evaluateLogits(
      seziLogits,
      activeAudio,
      1000 + KWS_GATE_TUNING.GLOBAL_ANY_CMD_COOLDOWN_MS + 45
    );
    expect(validDifferent.detected?.command).toBe("sezi");
  });

  it("rejects commands when 'unknown' confuser probability or 'noise' probability exceeds 0.30", () => {
    const tracker = new KwsDecisionTracker();
    tracker.updateConfig({ commandThreshold: 0.55 });
    const activeAudio = makeActiveRightWindow();

    // 'culcat' = ~0.62, 'unknown' (călcat/mâncat confuser) = ~0.36 >= 0.30 -> must reject!
    const ambiguousConfuserLogits = [-4, 2.2, -4, -4, -4, 1.66, -4];
    const res = tracker.evaluateLogits(ambiguousConfuserLogits, activeAudio, 2000);
    expect(res.rawProbs.culcat).toBeGreaterThan(0.55);
    expect(res.rawProbs.unknown).toBeGreaterThan(0.3);
    expect(res.detected).toBeNull();
  });
});
