# Alf: Turning a street video of my dog into an interactive 2D character

Alf is my dog, a Norwegian Elkhound. I recorded a short clip of him on my phone while we walked down the street together ([`pipeline/samples/alf_street_8s.mp4`](pipeline/samples/alf_street_8s.mp4)) and wanted to see if I could keep the exact rhythm of his walk inside a simple ink drawing you can interact with in the browser.

Live stage: [alf.cotlacot.ro](https://alf.cotlacot.ro) *(best on a phone rotated to Landscape)*. You can also read [Part 1: the making-of with interactive demos](https://alf.cotlacot.ro/story) ([RO](https://alf.cotlacot.ro/povestea)) and [Part 2: under the hood](https://alf.cotlacot.ro/under-the-hood) ([RO](https://alf.cotlacot.ro/sub-capota)).

> **Note on AI use:** I don't work in computer vision, 2D character rigging, or audio ML day to day. I leaned heavily on AI coding agents and models as tools to write the Python and TypeScript code, generate synthetic training voices, and draft the documentation, testing on real phones and adjusting wherever the output drifted.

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

Training a small keyword spotter in `pipeline/kws/` kept everything on the phone in two steps. First, when voice energy shows up in the microphone thread (`0 KB` of ML), Alf perks his ears within ~30 ms while you are still mid-word. Second, every 35 ms a Web Worker runs a `592 KB` model (`alf_kws_ro.onnx`) trained on real phone recordings of my voice combined with synthetic Romanian voices across those five commands (`Stop` is still synthetic-only), close-sounding Romanian words to ignore (*călcat*, *mâncat*, *șase*, *lasă*, *tot*, *opt*), and ambient room noise. Inference takes about `1 ms` on the CPU, so Alf reacts ~130 ms after you finish the word and all audio stays on your device.

This experimental (`Beta`) voice mode has its own trade-offs. Running the `592 KB` model in the browser pulls in the `onnxruntime-web` WebAssembly runtime (`~3.4 MB` over the network), which the main stage preloads in a background Worker `400 ms` after opening (except inside embedded in-app browsers where microphone access is blocked). That keeps the first tap on the microphone responsive on phones, at the cost of `~4 MB` of background download even for visitors who only use touch. Adding a sixth command means recording or synthesizing samples in Python and re-exporting the `.onnx` file (~90 seconds on a laptop) instead of adding a string to a JavaScript array. Even during early testing with a friend, synthetic voices pronounced *"Stop"* with an American vowel and missed his crisp Romanian `[stop]` until I regenerated the samples with Romanian phonetic context. Loud street wind can still trip the detector up, and in-app browsers inside LinkedIn or WhatsApp on phones block microphone access until you open the link in Safari or Chrome.

## Running the web app

You only need **Node.js 20+** to run the web app locally. Both the precomputed character rig (`web/public/alf_rig_bundle.json`) and the trained voice model (`web/public/models/alf_kws_ro.onnx`) are already committed, so Python is not required unless you want to rebuild the rig or retrain the voice model.

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:5173/` in your browser. Available routes:

- `/` : main Nordic trail stage (touch luring and `Beta` Romanian voice commands)
- `/story` and `/povestea` : making-of article in English and Romanian with interactive joint and skeleton demos
- `/voice-lab` : live diagnostic page showing microphone vocal-band levels, 7-class probabilities, inference latency, and synthetic test buttons that work without a microphone
- `/collector.html` : mobile 16 kHz WAV recorder that exports labeled `.zip` archives for training

### Testing on a phone over local Wi-Fi (HTTPS required for microphone)

Mobile browsers (especially iOS Safari) block `getUserMedia` microphone access over plain `http://192.168.x.x:5173` URLs. You can serve trusted local HTTPS directly over your home Wi-Fi with zero external tunnels:

```bash
# 1. Generate a local Root CA and Apple-compliant SAN certificate in web/.certs/
./scripts/setup_local_https.sh

# 2. Start Vite over local HTTPS
cd web
npm run dev:https
```

For one-time trust on an iPhone, AirDrop the generated Root CA (`web/.certs/alf-local-rootCA.pem`, or `mkcert`'s `rootCA.pem` if `mkcert` is installed) to your phone, install the profile in *Settings*, and enable full trust under *Settings -> General -> About -> Certificate Trust Settings*. Then open `https://<your-mac-ip>:5173/` or `https://<your-mac>.local:5173/` directly over Wi-Fi. (An optional `./scripts/start_iphone_https.sh` Cloudflare tunnel script is also included if you ever want to share a temporary link without installing a local Root CA.)

### Tests, production build, and deployment

```bash
cd web
npm run lint    # Runs ESLint across TypeScript sources and tests
npm test        # Runs gesture hysteresis, KWS gating, 24-bone/perf invariants, and < 1e-4 ONNX parity tests
npm run build   # Typechecks, builds static assets, and pre-renders bilingual story HTML into web/dist/
```

`npm run deploy` deploys `web/dist/` to Cloudflare Workers Static Assets via Wrangler. Before running it on your own fork, sign in with `npx wrangler login` and update `web/wrangler.jsonc` (either replace the `alf.cotlacot.ro` custom domain route with your own domain, or remove `routes` and set `"workers_dev": true`).

## Rebuilding the character rig (optional, Python 3.11+)

Set up a Python virtual environment from the repository root (direct dependencies are listed in [`pipeline/requirements.in`](pipeline/requirements.in) and [`pyproject.toml`](pyproject.toml); [`pipeline/requirements.txt`](pipeline/requirements.txt) holds the pinned lockfile tested on Python 3.13):

```bash
python3 -m venv .venv
.venv/bin/pip install -r pipeline/requirements.txt
.venv/bin/python -m unittest discover -s pipeline/tests -v
```

If you edit the standing vector illustration (`pipeline/assets/alf-clean-contur.svg`) or movement blending rules (`pipeline/skinned_alf.py`, `pipeline/alf_dresaj.py`), re-export the browser bundle with:

```bash
.venv/bin/python pipeline/build_clean_alf_svg.py
.venv/bin/python pipeline/export_web_rig.py
```

If you also want to re-run 17-keypoint dog pose tracking from video (`pipeline/poses/alf_IMG_3333_pose.json` is already precomputed in the repo; the first run downloads ~1.2 GB of Faster R-CNN and `usyd-community/vitpose-base-ap10k` weights from Hugging Face):

```bash
.venv/bin/python pipeline/infer_pose.py \
  --video pipeline/samples/alf_street_8s.mp4 \
  --output pipeline/poses/alf_IMG_3333_pose.json
```

## Retraining the Romanian voice model (optional, Python 3.11+)

Raw voice recordings and checkpoints live in gitignored `pipeline/kws/data/` and `pipeline/kws/checkpoints/`.

1. **Quick smoke test (no recordings or API keys needed):** verifies the full PyTorch training loop, FP32 ONNX export, and browser parity fixture generation on synthetic dummy data:

   ```bash
   .venv/bin/python -m pipeline.kws.train --smoke-test
   ```

2. **Record real voice clips:** start `npm run dev:https` (or `./scripts/start_iphone_https.sh`), open `/collector.html` on your phone over HTTPS, record indoor and ambient clips for the five commands plus background speech/noise, and drop the exported `.zip` file into `pipeline/kws/data/real/` (`train.py` unpacks collector `.zip` archives automatically).

3. **Generate synthetic speaker variations (optional):** copy `.env.example` to `.env`, set `GEMINI_API_KEY`, and synthesize multi-speaker Romanian clips and phonetic confusers via Google Gemini TTS (`ro-RO`) into `pipeline/kws/data/synthetic/`:

   ```bash
   cp .env.example .env
   .venv/bin/python -m pipeline.kws.generate_synthetic
   ```

4. **Train and export to `web/public/models/`:** trains `RomanianKWSNet` (on Apple Silicon `mps`, `cuda`, or `cpu`), exports `alf_kws_ro.onnx` and `mel_filterbank.json`, and updates `web/tests/fixtures/parity_fixture.json`:

   ```bash
   .venv/bin/python -m pipeline.kws.train --epochs 45 --width 96
   cd web && npm test
   ```

## License

MIT
