/**
 * haptics.ts — Tactile & audio-haptic feedback tuned for iPhone (iOS Safari) and Android:
 * 1. Sets `navigator.audioSession.type = "playback"` (iOS 17+) so subtle tactile micro-sounds
 *    remain audible/perceptible even when the iPhone hardware Silent switch is on;
 * 2. Unlocks `AudioContext` on native window-level `touchend` / `touchstart` / `click` events
 *    (not just `pointerdown`, which WebKit ignores under `touch-action: none`);
 * 3. Keeps `<input type="checkbox" switch>` inside the viewport (never at -9999px) and triggers
 *    it on `touchend` / `click` to engage the native Taptic Engine on iOS 17.4+ / 18+;
 * 4. Synthesizes percussive transients in the 90–280 Hz band (where phone speakers produce real
 *    mechanical resonance), plus `navigator.vibrate` on Android.
 */

export class TactileFeedback {
  enabled = true;
  soundEnabled = true;

  private audioCtx: AudioContext | null = null;
  private ownsAudioCtx = true;
  private voiceCaptureActive = false;
  private switchLabel: HTMLLabelElement | null = null;
  private lastStepMs = 0;
  private lastPetMs = 0;
  private globalListenersBound = false;

  constructor() {
    this.mountInViewportIOSSwitch();
    this.bindGlobalIOSUnlockers();
  }

  private mountInViewportIOSSwitch(): void {
    if (typeof document === "undefined") return;
    const existing = document.getElementById("alf-ios-taptic-label") as HTMLLabelElement | null;
    if (existing) {
      this.switchLabel = existing;
      return;
    }

    // Important for WebKit: the element must stay inside the viewport (minimal opacity), not at -9999px!
    const wrap = document.createElement("div");
    wrap.setAttribute("aria-hidden", "true");
    wrap.style.position = "fixed";
    wrap.style.bottom = "2px";
    wrap.style.left = "2px";
    wrap.style.width = "1px";
    wrap.style.height = "1px";
    wrap.style.overflow = "hidden";
    wrap.style.opacity = "0.001";
    wrap.style.pointerEvents = "none";
    wrap.style.zIndex = "-1";

    const input = document.createElement("input");
    input.type = "checkbox";
    input.id = "alf-ios-taptic-switch";
    input.setAttribute("switch", "");

    const label = document.createElement("label");
    label.id = "alf-ios-taptic-label";
    label.htmlFor = "alf-ios-taptic-switch";

    wrap.appendChild(input);
    wrap.appendChild(label);
    document.body.appendChild(wrap);
    this.switchLabel = label;
  }

  private bindGlobalIOSUnlockers(): void {
    if (typeof window === "undefined" || this.globalListenersBound) return;
    this.globalListenersBound = true;

    const onTrustedGesture = (ev: Event) => {
      if (!this.enabled) return;
      // If the user is tapping a microphone trigger button, switch to "play-and-record"
      // immediately on touchstart so WebKit never enters "playback"-only mode before getUserMedia!
      const targetEl = ev.target instanceof Element ? ev.target : null;
      if (targetEl?.closest("[data-voice-trigger]")) {
        const navAny = navigator as unknown as { audioSession?: { type: string } };
        if (navAny.audioSession) {
          try {
            navAny.audioSession.type = "play-and-record";
          } catch {
            // Ignore
          }
        }
        return;
      }
      this.ensureAudioUnlocked();
      // WebKit also allows triggering the native Taptic switch on touchend / click!
      if (ev.type === "touchend" || ev.type === "click") {
        this.fireIOSTapticSwitch();
      }
    };

    window.addEventListener("touchstart", onTrustedGesture, { passive: true });
    window.addEventListener("touchend", onTrustedGesture, { passive: true });
    window.addEventListener("click", onTrustedGesture, { passive: true });
  }

  /**
   * Coordinates with `AlfVoiceEngine` on iOS Safari WebKit so tactile feedback shares the
   * unified microphone `AudioContext` and keeps `navigator.audioSession.type = "play-and-record"`.
   */
  setVoiceCaptureMode(active: boolean, sharedCtx: AudioContext | null = null): void {
    this.voiceCaptureActive = active;
    const navAny = navigator as unknown as { audioSession?: { type: string } };
    if (navAny.audioSession) {
      try {
        navAny.audioSession.type = active ? "play-and-record" : "playback";
      } catch {
        // Ignore
      }
    }
    if (active) {
      if (this.audioCtx && this.ownsAudioCtx && this.audioCtx !== sharedCtx) {
        void this.audioCtx.close().catch(() => {});
        this.audioCtx = null;
      }
      if (sharedCtx) {
        this.audioCtx = sharedCtx;
        this.ownsAudioCtx = false;
      }
    } else if (!this.ownsAudioCtx) {
      this.audioCtx = null;
      this.ownsAudioCtx = true;
    }
  }

  private ensureAudioUnlocked(): void {
    if (!this.enabled || !this.soundEnabled || typeof window === "undefined") return;

    // iOS 17+ / 18+: use "play-and-record" while microphone capture is active (never "playback",
    // which would mute WebKit mic capture), and "playback" otherwise to bypass Silent switch.
    const navAny = navigator as unknown as { audioSession?: { type: string } };
    const desiredType = this.voiceCaptureActive ? "play-and-record" : "playback";
    if (navAny.audioSession && navAny.audioSession.type !== desiredType) {
      try {
        navAny.audioSession.type = desiredType;
      } catch {
        // Ignore on browsers without audioSession support
      }
    }

    const Ctx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (Ctx && !this.audioCtx) {
      this.audioCtx = new Ctx();
      this.ownsAudioCtx = true;
    }
    if (this.audioCtx && this.audioCtx.state !== "running") {
      void this.audioCtx.resume();
    }
  }

  unlockFromUserGesture(triggerIOSTaptic = false): void {
    if (!this.enabled) return;
    this.ensureAudioUnlocked();
    if (triggerIOSTaptic) {
      this.fireIOSTapticSwitch();
    }
  }

  private fireIOSTapticSwitch(): void {
    if (!this.enabled) return;
    if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
      return;
    }
    try {
      this.switchLabel?.click();
    } catch {
      // Silently ignore
    }
  }

  private vibrate(pattern: number | number[]): void {
    if (!this.enabled) return;
    if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
      try {
        navigator.vibrate(pattern);
      } catch {
        // Silently ignore
      }
    }
  }

  /**
   * Synthesizes a short tactile impulse with harmonics in 95–320 Hz (the band where phone
   * speakers produce a distinct physical tap / thud felt in the palm and ear).
   */
  private playTactileTransient(
    freqStart: number,
    freqEnd: number,
    durSec: number,
    gainPeak: number,
    wave: OscillatorType = "triangle"
  ): void {
    this.ensureAudioUnlocked();
    if (!this.enabled || !this.soundEnabled || !this.audioCtx) return;
    if (this.audioCtx.state !== "running") return;

    const now = this.audioCtx.currentTime;
    const osc = this.audioCtx.createOscillator();
    const gain = this.audioCtx.createGain();

    osc.type = wave;
    osc.frequency.setValueAtTime(freqStart, now);
    osc.frequency.exponentialRampToValueAtTime(Math.max(45, freqEnd), now + durSec);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(gainPeak, now + 0.004);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + durSec);

    osc.connect(gain);
    gain.connect(this.audioCtx.destination);

    osc.start(now);
    osc.stop(now + durSec + 0.008);
  }

  /** Crisp click when Alf receives a hand cue. */
  cueCommand(fromUserGesture = false): void {
    this.vibrate(14);
    if (fromUserGesture) this.fireIOSTapticSwitch();
    this.playTactileTransient(290, 125, 0.032, 0.28, "triangle");
  }

  /** Subtle physical tap on each paw step along the trail. */
  pawStep(): void {
    const nowMs = performance.now();
    if (nowMs - this.lastStepMs < 135) return;
    this.lastStepMs = nowMs;
    this.vibrate(8);
    this.playTactileTransient(185, 82, 0.028, 0.22, "triangle");
  }

  /** Warm thud when Alf settles his weight into Sit or Down. */
  bodySettle(): void {
    this.vibrate([22]);
    this.playTactileTransient(155, 62, 0.065, 0.34, "triangle");
  }

  /** Cheerful double chime when Alf catches a treat mid-air. */
  treatCatch(): void {
    this.vibrate([14, 30, 24]);
    this.playTactileTransient(340, 520, 0.045, 0.26, "sine");
    setTimeout(() => this.playTactileTransient(460, 680, 0.055, 0.24, "sine"), 55);
  }

  /** Soft warm pulse while petting Alf's head or back. */
  petStroke(fromUserGesture = false): void {
    const nowMs = performance.now();
    if (nowMs - this.lastPetMs < 120) return;
    this.lastPetMs = nowMs;
    this.vibrate(9);
    if (fromUserGesture) this.fireIOSTapticSwitch();
    this.playTactileTransient(210, 130, 0.038, 0.16, "sine");
  }
}
