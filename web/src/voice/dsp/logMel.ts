/**
 * Zero-dependency, zero-GC-allocation causal Log-Mel spectrogram extractor.
 *
 * Matches `pipeline/kws/dsp.py` (`extract_log_mel_np`) to IEEE-754 float32 precision
 * (`< 1e-5` max spectrogram & ONNX logit difference).
 */

export interface MelFilterbankConfig {
  sample_rate: number;
  window_samples: number;
  n_fft: number;
  n_freq_bins: number;
  win_length: number;
  hop_length: number;
  num_frames: number;
  n_mels: number;
  f_min: number;
  f_max: number;
  mel_eps: number;
  norm_std_floor: number;
  hann_window: number[];
  mel_basis: number[][];
}

export class LogMelExtractor {
  readonly sampleRate: number;
  readonly windowSamples: number;
  readonly nFft: number;
  readonly nFreqBins: number;
  readonly winLength: number;
  readonly hopLength: number;
  readonly numFrames: number;
  readonly nMels: number;
  readonly melEps: number;
  readonly normStdFloor: number;

  private readonly hannWindow: Float32Array;
  private readonly melBasisFlat: Float32Array;
  private readonly bitRev: Uint16Array;
  private readonly cosTable: Float64Array;
  private readonly sinTable: Float64Array;

  // Preallocated scratch buffers so `extractInto` triggers zero GC allocations per frame
  private readonly reBuf: Float64Array;
  private readonly imBuf: Float64Array;
  private readonly powerFrame: Float32Array;
  private readonly rawLogMel: Float32Array;

  constructor(config: MelFilterbankConfig) {
    this.sampleRate = config.sample_rate;
    this.windowSamples = config.window_samples;
    this.nFft = config.n_fft;
    this.nFreqBins = config.n_freq_bins;
    this.winLength = config.win_length;
    this.hopLength = config.hop_length;
    this.numFrames = config.num_frames;
    this.nMels = config.n_mels;
    this.melEps = config.mel_eps;
    this.normStdFloor = config.norm_std_floor;

    if ((this.nFft & (this.nFft - 1)) !== 0) {
      throw new Error(`n_fft must be a power of 2, got ${this.nFft}`);
    }

    this.hannWindow = Float32Array.from(config.hann_window);
    this.melBasisFlat = new Float32Array(this.nMels * this.nFreqBins);
    for (let m = 0; m < this.nMels; m++) {
      const row = config.mel_basis[m];
      const rowOffset = m * this.nFreqBins;
      for (let k = 0; k < this.nFreqBins; k++) {
        this.melBasisFlat[rowOffset + k] = row[k];
      }
    }

    // Precompute Radix-2 bit-reversal permutation and butterfly twiddle tables
    const bits = Math.round(Math.log2(this.nFft));
    this.bitRev = new Uint16Array(this.nFft);
    for (let i = 0; i < this.nFft; i++) {
      let rev = 0;
      let val = i;
      for (let b = 0; b < bits; b++) {
        rev = (rev << 1) | (val & 1);
        val >>= 1;
      }
      this.bitRev[i] = rev;
    }

    const halfN = this.nFft >> 1;
    this.cosTable = new Float64Array(halfN);
    this.sinTable = new Float64Array(halfN);
    for (let k = 0; k < halfN; k++) {
      const angle = (-2.0 * Math.PI * k) / this.nFft;
      this.cosTable[k] = Math.cos(angle);
      this.sinTable[k] = Math.sin(angle);
    }

    this.reBuf = new Float64Array(this.nFft);
    this.imBuf = new Float64Array(this.nFft);
    this.powerFrame = new Float32Array(this.nFreqBins);
    this.rawLogMel = new Float32Array(this.nMels * this.numFrames);
  }

  /**
   * Compute normalized `[nMels, numFrames]` (`[40, 73]`, row-major) Log-Mel spectrogram
   * into `out` (`length = 2920`) with zero heap allocations.
   */
  extractInto(waveform: Float32Array, out: Float32Array): Float32Array {
    if (waveform.length !== this.windowSamples) {
      throw new Error(`Expected ${this.windowSamples} samples, got ${waveform.length}`);
    }
    const totalBins = this.nMels * this.numFrames;
    if (out.length !== totalBins) {
      throw new Error(`Expected output buffer of length ${totalBins}, got ${out.length}`);
    }

    const nFft = this.nFft;
    const winLen = this.winLength;
    const hopLen = this.hopLength;
    const nFreqs = this.nFreqBins;
    const nMels = this.nMels;
    const numFrames = this.numFrames;
    const epsF32 = Math.fround(this.melEps);

    const hann = this.hannWindow;
    const melBasis = this.melBasisFlat;
    const bitRev = this.bitRev;
    const cosTab = this.cosTable;
    const sinTab = this.sinTable;
    const re = this.reBuf;
    const im = this.imBuf;
    const power = this.powerFrame;
    const raw = this.rawLogMel;

    for (let frameIdx = 0; frameIdx < numFrames; frameIdx++) {
      const baseSample = frameIdx * hopLen;

      // Window [0..winLen) and right-pad [winLen..nFft) with zeros into bit-reversed slots
      for (let i = 0; i < nFft; i++) {
        const dst = bitRev[i];
        re[dst] = i < winLen ? Math.fround(waveform[baseSample + i] * hann[i]) : 0.0;
        im[dst] = 0.0;
      }

      // In-place Cooley-Tukey Radix-2 FFT
      for (let size = 2; size <= nFft; size <<= 1) {
        const halfSize = size >> 1;
        const tabStep = nFft / size;
        for (let start = 0; start < nFft; start += size) {
          let tabIdx = 0;
          for (let j = start; j < start + halfSize; j++) {
            const l = j + halfSize;
            const wr = cosTab[tabIdx];
            const wi = sinTab[tabIdx];
            const tr = re[l] * wr - im[l] * wi;
            const ti = re[l] * wi + im[l] * wr;
            re[l] = re[j] - tr;
            im[l] = im[j] - ti;
            re[j] += tr;
            im[j] += ti;
            tabIdx += tabStep;
          }
        }
      }

      // Power spectrum matching `(spectrum.real.astype(float32)**2) + (spectrum.imag.astype(float32)**2)`
      for (let k = 0; k < nFreqs; k++) {
        const rk = Math.fround(re[k]);
        const ik = Math.fround(im[k]);
        power[k] = Math.fround(Math.fround(rk * rk) + Math.fround(ik * ik));
      }

      // Project onto Mel bands and apply natural log compression
      for (let m = 0; m < nMels; m++) {
        const basisRow = m * nFreqs;
        let energy = 0.0;
        for (let k = 0; k < nFreqs; k++) {
          energy += melBasis[basisRow + k] * power[k];
        }
        const clamped = Math.max(Math.fround(energy), epsF32);
        raw[m * numFrames + frameIdx] = Math.fround(Math.log(clamped));
      }
    }

    // Per-window instance normalization with floored std (`std >= 0.8`)
    let sum = 0.0;
    for (let i = 0; i < totalBins; i++) {
      sum += raw[i];
    }
    const mean = sum / totalBins;

    let varSum = 0.0;
    for (let i = 0; i < totalBins; i++) {
      const diff = raw[i] - mean;
      varSum += diff * diff;
    }
    const std = Math.max(Math.sqrt(varSum / totalBins), this.normStdFloor);

    const meanF32 = Math.fround(mean);
    const invStdF32 = Math.fround(1.0 / Math.fround(std));
    for (let i = 0; i < totalBins; i++) {
      out[i] = Math.fround(Math.fround(raw[i] - meanF32) * invStdF32);
    }

    return out;
  }

  /** Convenience wrapper returning a newly allocated `Float32Array(2920)`. */
  extract(waveform: Float32Array): Float32Array {
    const out = new Float32Array(this.nMels * this.numFrames);
    return this.extractInto(waveform, out);
  }
}
