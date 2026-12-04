# Alf: Turning a street video of my dog into an interactive 2D character

Alf is my dog, a Norwegian Elkhound. I recorded a short clip of him on my phone while we walked down the street together ([`pipeline/samples/alf_street_8s.mp4`](pipeline/samples/alf_street_8s.mp4)) and wanted to see if I could keep the exact rhythm of his walk inside a simple ink drawing you can interact with in the browser.

Live stage: [alf.cotlacot.ro](https://alf.cotlacot.ro) *(best on a phone rotated to Landscape)*. You can also read the [making-of article with interactive demos](https://alf.cotlacot.ro/story) (also available [in Romanian](https://alf.cotlacot.ro/povestea)).

![Alf walking on the street vs. the interactive 2D ink character](docs/alf-preview.jpg)

## Why it is built this way (and the trade-offs)

### Why extract motion from video instead of using AI video or a 2D animation editor?
Modern image-to-video models (such as Veo, Runway Gen-4, or Kling) can animate a photo of your own dog, but two limits get in the way here: the walking motion itself is still invented from a statistical average of other dogs (with noticeable shape drift on less common breeds like a Norwegian Elkhound during larger movements), and the output is a pre-rendered video clip you cannot steer live with your finger. Dedicated 2D skeletal tools like Rive or Spine do run interactively in the browser, provided you know how to hand-animate a believable four-legged walk cycle. Extracting the skeleton from video let me capture Alf's real stride in plain Python and TypeScript without being a character animator, though only the 88-frame walking cycle actually comes from that street clip. The `Stand`, `Sit`, and `Lie Down` poses are cleaned-up reference and procedural poses blended onto the same skeleton.

### Why split offline Python scripts from a plain Canvas 2D browser engine?
Running dog-detection and pose models (~500 MB of weights) in the browser just to replay a clip I already filmed would waste every visitor's bandwidth and battery. Precomputing everything once in `pipeline/` packs the character rig (the animation term for a drawing wired up to an internal skeleton and movement rules) into a single `244 KB` JSON file (`alf_rig_bundle.json`). Because all of that happens ahead of time, visitors cannot upload a video of their own dog directly on the web page; adding a new clip means running the Python scripts locally.

On the rendering side, I picked standard HTML5 `Canvas 2D` over `WebGL`. On macOS and iOS, WebGL clamps native line width to 1 pixel, so drawing smooth, round-capped ink strokes of 3 to 5 pixels requires triangulating every curve into custom geometry each frame or shipping a large rendering library. Canvas 2D draws smooth Bezier ink strokes natively with zero external dependencies and takes about `0.6 ms` of CPU time per frame on desktop (`~1.7 ms` under `6x` mobile CPU throttling, well inside the `16.67 ms` budget needed for 60 Hz screens). If the scene needed dozens of textured characters at once, WebGL vertex shaders would win; for a single inked character of ~2,060 points, Canvas 2D stays simpler and immune to mobile WebGL context loss when switching tabs.

### Why a minimal black-and-white ink outline?
Photorealistic 2D cutouts look uncanny as soon as a leg folds tightly. A clean ink contour on warm paper keeps joint bends forgiving and readable. While walking, stride timing plus a small vertical depth offset on the path separates the left and right legs; when standing still, the near legs mask the upper part of the far legs. In a static screenshot, though, uniform white far legs are harder to tell apart at a glance than shaded ones, so the desktop studio keeps a switch between shaded and uniform styles.

### Why touch gestures on mobile instead of buttons?
The first version had a panel of command buttons (`Walk`, `Stop`, `Sit`, `Lie Down`), which worked fine on a laptop and felt cramped and clumsy on a phone screen. Touch luring (holding and moving your finger on the path) is a first experiment in making mobile interaction feel natural without covering the screen in UI chrome. Dropping visible buttons came with real costs: early testers missed that they could drag to guide Alf until I added a 3-step animated visual hint, and narrow phones need Landscape orientation plus wide hysteresis zones so upward and forward gestures do not fight each other near his head.

### Why train a custom 592 KB voice model for five words instead of using built-in speech recognition?
Alf learned his commands in Romanian at [Academia Canină](https://academia-canina.ro), so the voice mode listens for those exact five words (`Șezi`, `Culcat`, `Pas`, `Stop`, `Bravo`). Training a neural network from scratch for five words sounds excessive, so I tried the standard options first.

The browser's built-in `SpeechRecognition` (`webkitSpeechRecognition`) is designed for dictating full sentences and waits 500 to 1,000 ms of silence after you stop talking before it returns text. Waiting nearly a second makes a dog feel unresponsive. On iOS Safari it also sends audio to system dictation servers, cuts out when the page plays WebAudio sound effects at the same time, and regularly turns short isolated Romanian words like *"Șezi"* or *"Pas"* into *"șase"*, *"ce zici"*, or *"azi"*. Sending an open microphone stream to a cloud API (such as Whisper or OpenAI Realtime) meant adding a backend, paying per minute whenever a link gets shared, and asking visitors to stream their room audio to a server for a toy webpage. Running `Whisper-tiny` locally in the browser (`Transformers.js`) avoids the server, but asks mobile visitors to download 40+ MB of multilingual weights just to tell five words apart, while small keyword libraries like TensorFlow.js Speech Commands only include English words.

Training a small keyword spotter in `pipeline/kws/` kept everything on the phone in two steps. First, when voice energy shows up in the microphone thread (`0 KB` of ML), Alf perks his ears within ~30 ms while you are still mid-word. Second, every 35 ms a Web Worker runs a `592 KB` model (`alf_kws_ro.onnx`) trained on those five Romanian commands, close-sounding Romanian words to ignore (*călcat*, *mâncat*, *șase*, *lasă*, *tot*, *opt*), and ambient room noise. Inference takes about `1 ms` on the CPU, so Alf reacts ~130 ms after you finish the word and all audio stays on your device.

This experimental (`Beta`) voice mode has its own trade-offs. Running the `592 KB` model in the browser pulls in the `onnxruntime-web` WebAssembly runtime (`~3.8 MB` gzipped), which the app loads lazily only after you tap the microphone button so regular visitors download nothing extra. Adding a sixth command means recording or synthesizing samples in Python and re-exporting the `.onnx` file (~90 seconds on a laptop) instead of adding a string to a JavaScript array. Even during early testing with a friend, synthetic voices pronounced *"Stop"* with an American vowel and missed his crisp Romanian `[stop]` until I regenerated the samples with Romanian phonetic context. Loud street wind can still trip the detector up, and in-app browsers inside LinkedIn or WhatsApp on phones block microphone access until you open the link in Safari or Chrome.

## Project layout

```text
.
├── .env.example                         # Optional API key template for synthetic voice generation
├── docs/
│   └── alf-preview.jpg                  # Street photo vs. inked scene comparison
├── scripts/
│   └── start_iphone_https.sh            # Local Cloudflare HTTPS tunnel for testing mic on iPhone
├── pipeline/                            # Offline Python scripts (motion rig + voice model)
│   ├── samples/
│   │   └── alf_street_8s.mp4            # 8-second street clip of Alf used as input
│   ├── assets/
│   │   ├── alf-mers-1-contur.svg        # Initial traced silhouette
│   │   └── alf-clean-contur.svg         # Cleaned-up standing illustration (22 KB)
│   ├── poses/
│   │   ├── alf_IMG_3333_pose.json       # Body points extracted from Alf's walk
│   │   └── sample_dog_side_pose.json
│   ├── infer_pose.py                    # Detects the 17 body points in each video frame
│   ├── camera_motion.py                 # Removes handheld camera movement using the asphalt
│   ├── kinematics.py                    # Smooths noisy frames and keeps paws planted on the ground
│   ├── build_clean_alf_svg.py           # Smooths curves and prepares the clean standing SVG
│   ├── skinned_alf.py                   # Connects the SVG outline to the 24-bone skeleton
│   ├── alf_dresaj.py                    # Blends walking with Stand, Sit, and Lie Down poses
│   ├── export_web_rig.py                # Exports web/public/alf_rig_bundle.json (244 KB)
│   ├── kws/                             # 5-command Romanian voice spotter (PyTorch -> 592 KB ONNX)
│   │   ├── config.py                    # 16 kHz / 40-Mel / 1,000 ms window constants
│   │   ├── dsp.py                       # Causal Log-Mel extractor mirrored in TypeScript
│   │   ├── model.py                     # Dilated depthwise-separable Conv1d + 4-head attention net
│   │   ├── generate_synthetic.py        # Multi-speaker Romanian TTS + phonetic confuser generator
│   │   ├── dataset.py                   # Pitch, vocal-tract, room, and noise augmentations
│   │   ├── train.py                     # Training loop with macro-F1 checkpointing
│   │   └── export_and_verify.py         # Single-file FP32 ONNX export + parity fixture generator
│   └── requirements.txt
└── web/                                 # React + TypeScript + Canvas 2D web app
    ├── DESIGN.md                        # Color palette and typography notes
    ├── vite.config.ts                   # Serves and copies single-threaded ORT WASM to /ort/*
    ├── wrangler.jsonc                   # Cloudflare Workers Static Assets config for alf.cotlacot.ro
    ├── public/
    │   ├── _headers                     # Cache-Control and security headers
    │   ├── alf_rig_bundle.json          # Precomputed rig and walk cycle loaded by the browser
    │   ├── collector.html               # Mobile 16 kHz WAV recorder for real voice training clips
    │   ├── models/                      # alf_kws_ro.onnx (592 KB), mel_filterbank.json, demo clips
    │   └── story/                       # Short clips and images for /story and /povestea
    ├── src/
    │   ├── App.tsx                      # Main trail stage, touch luring, and mobile controls
    │   ├── styles.css                   # Warm paper / terracotta / forest design tokens and layout
    │   ├── engine/
    │   │   ├── alfEngine.ts             # Animation loop, touch luring, and 3-step visual guide
    │   │   ├── nordicScenery.ts         # Scrolling Nordic trail, trees, birds, and butterflies
    │   │   └── haptics.ts               # Tactile step and posture feedback for Android and iOS
    │   ├── voice/
    │   │   ├── AlfVoiceEngine.ts        # WebKit mic session, WakeLock, and live signal verification
    │   │   ├── dsp/logMel.ts            # Zero-allocation TypeScript Log-Mel extractor
    │   │   ├── worklet/alfAudioWorklet.ts # <30 ms voice-onset ear reflex + 16 kHz ring buffer
    │   │   ├── worker/kwsWorker.ts      # 35 ms streaming ONNX Runtime Web WASM classifier
    │   │   └── demo/VoiceLabPage.tsx    # Live spectrogram/probability harness (/voice-lab)
    │   └── story/
    │       ├── StoryPage.tsx            # Making-of article (/story in EN, /povestea in RO)
    │       └── StoryWidgets.tsx         # Interactive joint-bending, X-Ray, and embedded voice stage
    └── tests/
        ├── fixtures/parity_fixture.json # Reference tensors exported from Python
        └── parity.test.ts               # Verifies < 1e-4 logit parity between Python and browser WASM
```

## Running the web app locally

```bash
cd web
npm install
npm run dev
```

Then open `http://localhost:5173/` in your browser (or open the local network URL on your phone in Landscape).

To run the Python-to-WebAssembly voice parity test suite:

```bash
cd web
npm test
```

To build for production or deploy to Cloudflare:

```bash
cd web
npm run build
npm run deploy
```

## Rebuilding the rig from the Python scripts

If you change the SVG drawing or want to re-export `alf_rig_bundle.json`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r pipeline/requirements.txt

.venv/bin/python pipeline/build_clean_alf_svg.py
.venv/bin/python pipeline/export_web_rig.py
```

If you want to re-run body-point tracking on the included street clip (or try your own side-view clip of a dog):

```bash
.venv/bin/python pipeline/infer_pose.py \
  --video pipeline/samples/alf_street_8s.mp4 \
  --output pipeline/poses/alf_IMG_3333_pose.json
```

## Retraining the Romanian voice model (optional)

The pre-trained `592 KB` model (`web/public/models/alf_kws_ro.onnx`) is already included in the repository, while raw recorded voice clips stay local in gitignored `pipeline/kws/data/`. To record your own clips on a phone over HTTPS, run `./scripts/start_iphone_https.sh` and open `/collector.html`, then train and re-export:

```bash
# Optional: generate synthetic Romanian speaker variations (uses GEMINI_API_KEY from .env)
.venv/bin/python -m pipeline.kws.generate_synthetic

# Train checkpoint and export ONNX + browser parity fixtures
.venv/bin/python -m pipeline.kws.train
.venv/bin/python -m pipeline.kws.export_and_verify
```

## License

MIT
