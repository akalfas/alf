# Alf: Turning a street video of my dog into an interactive 2D character

Alf is my dog, a Norwegian Elkhound. I recorded a short clip of him on my phone while we walked down the street together ([`pipeline/samples/alf_street_8s.mp4`](pipeline/samples/alf_street_8s.mp4)) and wanted to see if I could keep the exact rhythm of his walk inside a simple ink drawing you can interact with in the browser.

Live stage: [alf.cotlacot.ro](https://alf.cotlacot.ro) *(best on a phone rotated to Landscape)*. You can also read the [making-of article with interactive demos](https://alf.cotlacot.ro/story) (also available [in Romanian](https://alf.cotlacot.ro/povestea)).

![Alf walking on the street vs. the interactive 2D ink character](docs/alf-preview.jpg)

## Why it is built this way (and the trade-offs)

### Why extract motion from video instead of using AI video or a 2D animation editor?
Modern image-to-video models (such as Veo, Runway Gen-4, or Kling) can animate a photo of your own dog, yet two limits get in the way here: the walking motion itself is still invented from a statistical average of other dogs (with noticeable shape drift on less common breeds like a Norwegian Elkhound during larger movements), and the output is a pre-rendered video clip you cannot steer live with your finger. Dedicated 2D skeletal tools like Rive or Spine do run interactively in the browser, provided you know how to hand-animate a believable four-legged walk cycle. Extracting the skeleton from video let me capture Alf's real stride in plain Python and TypeScript without being a character animator, though only the 88-frame walking cycle actually comes from that street clip. The `Stand`, `Sit`, and `Lie Down` poses are cleaned-up reference and procedural poses blended onto the same skeleton.

### Why split offline Python scripts from a plain Canvas 2D browser engine?
Running dog-detection and pose models (~500 MB of weights) in the browser just to replay a clip I already filmed would waste every visitor's bandwidth and battery. Precomputing everything once in `pipeline/` packs the character rig (the animation term for a drawing wired up to an internal skeleton and movement rules) into a single `244 KB` JSON file (`alf_rig_bundle.json`). Because all of that happens ahead of time, visitors cannot upload a video of their own dog directly on the web page; adding a new clip means running the Python scripts locally.

On the rendering side, I picked standard HTML5 `Canvas 2D` over `WebGL`. On macOS and iOS, WebGL clamps native line width to 1 pixel, so drawing smooth, round-capped ink strokes of 3 to 5 pixels requires triangulating every curve into custom geometry each frame or shipping a large rendering library. Canvas 2D draws smooth Bezier ink strokes natively with zero external dependencies and takes about `0.6 ms` of CPU time per frame on desktop (`~1.7 ms` under `6x` mobile CPU throttling, well inside the `16.67 ms` budget needed for 60 Hz screens). If the scene needed dozens of textured characters at once, WebGL vertex shaders would win; for a single inked character of ~2,060 points, Canvas 2D stays simpler and immune to mobile WebGL context loss when switching tabs.

### Why a minimal black-and-white ink outline?
Photorealistic 2D cutouts look uncanny as soon as a leg folds tightly. A clean ink contour on warm paper keeps joint bends forgiving and readable. While walking, stride timing plus a small vertical depth offset on the path separates the left and right legs; when standing still, the near legs mask the upper part of the far legs. In a static screenshot, though, uniform white far legs are harder to tell apart at a glance than shaded ones, so the desktop studio keeps a switch between shaded and uniform styles.

### Why touch gestures on mobile instead of buttons?
The first version had a panel of command buttons (`Walk`, `Stop`, `Sit`, `Lie Down`), which worked fine on a laptop and felt cramped and clumsy on a phone screen. Touch luring (holding and moving your finger on the path) is a first experiment in making mobile interaction feel natural without covering the screen in UI chrome. Dropping visible buttons came with real costs: early testers missed that they could drag to guide Alf until I added a 3-step animated visual hint, and narrow phones need Landscape orientation plus wide hysteresis zones so upward and forward gestures do not fight each other near his head.

### Why train a custom 592 KB voice model for five words instead of using built-in speech recognition?
Alf learned his commands in Romanian at [Academia Canină](https://academia-canina.ro), so the voice mode listens for those exact five words (`Șezi`, `Culcat`, `Pas`, `Stop`, `Bravo`). Training a neural network from scratch just to recognize five words sounds like overkill at first glance. I tried to avoid it, and each off-the-shelf option hit a practical wall on mobile browsers:

1. Browser `SpeechRecognition` (`webkitSpeechRecognition`): built for dictating full sentences, so it waits 500 to 1,000 ms of silence after you stop speaking before returning a result. Half a second to a full second of dead air makes a dog feel unresponsive. On iOS Safari it also routes audio through system dictation servers, stalls or drops out when the page plays WebAudio sound effects at the same time, and routinely turns short isolated Romanian words like *"Șezi"* or *"Pas"* into *"șase"*, *"ce zici"*, or *"azi"*.
2. Cloud speech APIs (OpenAI Realtime / Whisper API): streaming an open microphone from a public toy webpage through a server creates a privacy problem, adds network round-trips, and racks up an API bill whenever a post gets shared.
3. Running `Whisper-tiny` in the browser (`Transformers.js`): downloading 40+ MB of multilingual transcription weights on a phone just to tell apart five words wastes mobile data and still takes several hundred milliseconds per chunk, while smaller keyword libraries (like TensorFlow.js Speech Commands) only ship English words.

Training a small keyword spotter in `pipeline/kws/` kept everything local on the phone with two fast steps:
- As soon as voice energy appears in the microphone thread (`0 KB` of ML), Alf perks his ears within ~30 ms so you see him paying attention while you are still mid-word.
- Every 35 ms, a Web Worker runs a `592 KB` model (`alf_kws_ro.onnx`) trained only on those five Romanian commands, common Romanian lookalike words to ignore (*călcat*, *mâncat*, *șase*, *lasă*, *tot*, *opt*), and room noise. Inference takes about `1 ms` on the CPU, so Alf reacts ~130 ms after you finish the word, with no audio ever leaving the device.

This experimental (`Beta`) voice mode comes with clear downsides of its own:
- Even though the model file is `592 KB`, running it in the browser requires the `onnxruntime-web` WebAssembly runtime (`~3.8 MB` gzipped). The app loads it lazily only if you tap the microphone button, so regular visitors download zero extra bytes.
- Adding a sixth command is not a one-line string change in JavaScript; you have to generate or record samples in Python and re-export the model (~90 seconds on a laptop).
- Because training mixed my own iPhone recordings with synthetic Romanian TTS voices, accuracy can still dip in loud street wind or on voices very different from the training set, and embedded in-app browsers on phones (such as opening a link inside LinkedIn or WhatsApp instead of Safari or Chrome) block microphone access altogether until you jump out to the system browser.

## Project layout

```text
.
├── docs/
│   └── alf-preview.jpg              # Street photo vs. inked scene comparison
├── pipeline/                        # Python scripts that turn video into the web rig
│   ├── samples/
│   │   └── alf_street_8s.mp4        # 8-second street clip of Alf used as input
│   ├── assets/
│   │   ├── alf-mers-1-contur.svg    # Initial traced silhouette
│   │   └── alf-clean-contur.svg     # Cleaned-up standing illustration (22 KB)
│   ├── poses/
│   │   ├── alf_IMG_3333_pose.json   # Body points extracted from Alf's walk
│   │   └── sample_dog_side_pose.json
│   ├── infer_pose.py                # Detects the 17 body points in each video frame
│   ├── camera_motion.py             # Removes handheld camera movement using the asphalt
│   ├── kinematics.py                # Smooths noisy frames and keeps paws planted on the ground
│   ├── build_clean_alf_svg.py       # Smooths curves and prepares the clean standing SVG
│   ├── skinned_alf.py               # Connects the SVG outline to the 24-bone skeleton
│   ├── alf_dresaj.py                # Blends walking with Stand, Sit, and Lie Down poses
│   ├── export_web_rig.py            # Exports web/public/alf_rig_bundle.json (244 KB)
│   ├── kws/                         # 5-command Romanian voice classifier (PyTorch -> 592 KB ONNX)
│   └── requirements.txt
└── web/                             # React + TypeScript + Canvas 2D web app
    ├── DESIGN.md                    # Color palette and typography notes
    ├── public/
    │   ├── alf_rig_bundle.json      # Precomputed rig and walk cycle loaded by the browser
    │   ├── collector.html           # Mobile 16 kHz WAV recorder for real voice training clips
    │   ├── models/                  # alf_kws_ro.onnx (592 KB) + mel_filterbank.json
    │   └── story/                   # Short clips and images for the /povestea article
    ├── src/
    │   ├── engine/
    │   │   ├── alfEngine.ts         # Animation loop, touch luring, and 3-step visual guide
    │   │   ├── nordicScenery.ts     # Scrolling Nordic trail, trees, birds, and butterflies
    │   │   └── haptics.ts           # Tactile step and posture feedback for Android and iOS
    │   ├── voice/                   # AudioWorklet (<30 ms ear reflex) + WASM KWS Web Worker
    │   └── story/
    │       ├── StoryPage.tsx        # Making-of article (/story in EN, /povestea in RO)
    │       └── StoryWidgets.tsx     # Interactive joint-bending and X-Ray skeleton demos
    ├── tests/
    │   └── parity.test.ts           # Verifies < 1e-4 logit parity between Python and browser WASM
    └── wrangler.jsonc               # Cloudflare deployment config for alf.cotlacot.ro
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

## License

MIT
