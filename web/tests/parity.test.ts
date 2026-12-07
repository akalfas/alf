/**
 * Offline numerical parity check between Python (`pipeline/kws/dsp.py` + PyTorch) and
 * the browser runtime (`LogMelExtractor` + `onnxruntime-web` WASM).
 *
 * Why this test matters:
 * Small keyword-spotting CNNs are sensitive to subtle STFT/Mel differences (window centering,
 * power vs. magnitude, float32 vs. float64 log epsilon). Verifying `< 1e-5` feature error and
 * `< 1e-4` end-to-end logit error ensures the browser classifies words identically to training.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import * as ort from "onnxruntime-web";
import { describe, expect, it } from "vitest";
import { LogMelExtractor, MelFilterbankConfig } from "../src/voice/dsp/logMel";

interface ParityCase {
  name: string;
  waveform: number[];
  expected_log_mel: number[][];
  expected_pytorch_logits: number[];
  expected_onnx_logits: number[];
  expected_probs: number[];
}

interface ParityFixture {
  classes: string[];
  sample_rate: number;
  window_samples: number;
  n_mels: number;
  num_frames: number;
  cases: ParityCase[];
}

describe("Python <-> TypeScript Log-Mel & ONNX Runtime Web WASM Parity", () => {
  const modelsDir = resolve(__dirname, "../public/models");
  const fixturesDir = resolve(__dirname, "./fixtures");

  const filterbank = JSON.parse(
    readFileSync(resolve(modelsDir, "mel_filterbank.json"), "utf-8")
  ) as MelFilterbankConfig;

  const parityFixture = JSON.parse(
    readFileSync(resolve(fixturesDir, "parity_fixture.json"), "utf-8")
  ) as ParityFixture;

  const adversarialFixture = JSON.parse(
    readFileSync(resolve(fixturesDir, "adversarial_dsp_fixture.json"), "utf-8")
  ) as { window_samples: number; cases: { name: string; expected_log_mel: number[][] }[] };

  const extractor = new LogMelExtractor(filterbank);

  it("matches Python Log-Mel within < 1e-5 on adversarial signals (silence, DC offset, clipping, impulse, Nyquist)", () => {
    const n = adversarialFixture.window_samples;
    const signals: Record<string, Float32Array> = {
      all_zeros_silence: new Float32Array(n),
      dc_offset_plus_05: new Float32Array(n).fill(0.5),
      full_scale_clipped_square: Float32Array.from({ length: n }, (_, i) =>
        i % 64 < 32 ? 1.0 : -1.0
      ),
      single_sample_impulse_8000: (() => {
        const b = new Float32Array(n);
        b[8000] = 1.0;
        return b;
      })(),
      nyquist_alternating_05: Float32Array.from({ length: n }, (_, i) =>
        i % 2 === 0 ? 0.5 : -0.5
      ),
    };

    for (const testCase of adversarialFixture.cases) {
      const wav = signals[testCase.name];
      expect(wav, `Missing generator for ${testCase.name}`).toBeDefined();
      const actualMel = extractor.extract(wav);

      let maxDiff = 0;
      for (let m = 0; m < parityFixture.n_mels; m++) {
        for (let t = 0; t < parityFixture.num_frames; t++) {
          const actual = actualMel[m * parityFixture.num_frames + t];
          expect(Number.isFinite(actual)).toBe(true);
          const expected = testCase.expected_log_mel[m][t];
          const diff = Math.abs(actual - expected);
          if (diff > maxDiff) maxDiff = diff;
        }
      }

      expect(maxDiff, `Adversarial Log-Mel mismatch on "${testCase.name}"`).toBeLessThan(1e-5);
    }
  });

  it("matches Python Log-Mel spectrogram within < 1e-5 max absolute error across all fixtures", () => {
    for (const testCase of parityFixture.cases) {
      const wav = Float32Array.from(testCase.waveform);
      const actualMel = extractor.extract(wav);

      let maxDiff = 0;
      for (let m = 0; m < parityFixture.n_mels; m++) {
        for (let t = 0; t < parityFixture.num_frames; t++) {
          const expected = testCase.expected_log_mel[m][t];
          const actual = actualMel[m * parityFixture.num_frames + t];
          const diff = Math.abs(actual - expected);
          if (diff > maxDiff) maxDiff = diff;
        }
      }

      expect(maxDiff, `Log-Mel mismatch on case "${testCase.name}"`).toBeLessThan(1e-5);
    }
  });

  it("matches PyTorch end-to-end logits within < 1e-4 through onnxruntime-web WASM", async () => {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    const onnxBytes = readFileSync(resolve(modelsDir, "alf_kws_ro.onnx"));
    const session = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    for (const testCase of parityFixture.cases) {
      const wav = Float32Array.from(testCase.waveform);
      const actualMel = extractor.extract(wav);

      const inputTensor = new ort.Tensor("float32", actualMel, [
        1,
        parityFixture.n_mels,
        parityFixture.num_frames,
      ]);
      const outputs = await session.run({ log_mel: inputTensor });
      const actualLogits = outputs.logits.data as Float32Array;

      let maxDiffPt = 0;
      for (let c = 0; c < parityFixture.classes.length; c++) {
        const diff = Math.abs(actualLogits[c] - testCase.expected_pytorch_logits[c]);
        if (diff > maxDiffPt) maxDiffPt = diff;
      }

      expect(
        maxDiffPt,
        `PyTorch <-> onnxruntime-web WASM logit diff on "${testCase.name}": ${maxDiffPt}`
      ).toBeLessThan(1e-4);
    }
  });
});
