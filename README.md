# Dhwani Drishti — Stage 1 (Mode A: Soundscape)

Camera to depth to real-time continuous audio, built for blind / low-vision
users. Camera feed -> LiteRT MiDaS small depth map (256x256) -> L/C/R zone
processing -> stereo sine synthesis via `AudioTrack` streaming. All inference
is on-device.

Two threads carry the load:

- **Camera / inference thread** (~15-20 Hz): captures, infers depth, reduces to
  zone closeness, writes audio parameters.
- **Audio thread** (44,100 Hz): renders the tone continuously, reading the
  *latest* parameters with no blocking and no queueing.

This producer-consumer split is what keeps latency low and the tone glitch-free.

## Project structure

```
app/src/main/
├── assets/
│   └── README.md                 # placeholder for midas_small.tflite (see tools/)
├── java/com/dhwanidrishti/app/
│   ├── MainActivity.kt           # permissions, pipeline lifecycle, debug overlay
│   ├── camera/CameraController.kt
│   ├── ml/DepthEstimator.kt
│   ├── processing/ZoneProcessor.kt
│   ├── audio/SonificationEngine.kt
│   ├── pipeline/DhwaniPipeline.kt
│   └── calibration/CalibrationManager.kt
└── AndroidManifest.xml
tools/
└── convert_midas.py              # MiDaS -> .tflite (run once, offline)
```

## Setup

1. Open in Android Studio (Ladybug or newer). Min SDK 24, target SDK 35.
2. If the Gradle wrapper jar is missing, let Android Studio regenerate it
   (Sync Project) or run `gradle wrapper`.
3. Generate the depth model (see `tools/convert_midas.py`) and place it at
   `app/src/main/assets/midas_small.tflite`.
4. Build and install on a **physical device** — emulators can't give real
   camera/GPU timing.

## Build order (milestones)

1. **Frame counter**: CameraX preview + `ImageAnalysis` delivering frames;
   confirm with the fps text in the debug overlay.
2. **Static model test**: load one sample image, run `DepthEstimator`, log
   output shape/values — validate the model before wiring the live camera.
3. **Zone processing** on the static image; sanity-check against a manually
   measured scene.
4. **Isolated audio**: `SonificationEngine` producing a continuous, glitch-free
   tone with hardcoded frequencies (no underruns before real data).
5. **Full pipeline**: live camera -> model -> zones -> audio.
6. **Calibration flow + polish**: buffer reuse, executor cleanup on `onDestroy`.
7. **Field tuning**: adjust the closeness -> pitch curve from real feedback.

## Calibration (first launch)

MiDaS gives *relative* inverse depth, so a short calibration pass is needed:

- Point the phone at a wall ~0.5 m away and record the raw model output
  (`recordNear`), then ~3 m away (`recordFar`).
- `CalibrationManager` stores both in `SharedPreferences` and normalizes each
  frame to closeness in [0,1] (1 = nearest). Before calibration it falls back to
  per-frame min/max normalization, which has no absolute-distance meaning.

## Latency budget (target <100 ms glass-to-ear)

| Stage | Budget |
|---|---|
| Camera capture + buffer copy | 5-10 ms |
| Preprocess (resize/normalize) | ~5 ms |
| Model inference (GPU, 256x256) | 30-50 ms |
| Zone processing | <2 ms |
| Audio parameter update -> next write | <20 ms |

The debug overlay (`statsView`) shows rolling fps + inference ms. If over
budget: drop to a 192x192 model, confirm the GPU delegate actually attached
(some devices silently fall back to CPU), or reduce the `AudioTrack` buffer
multiplier (too small risks underruns).

## Key design choices

- **`STRATEGY_KEEP_ONLY_LATEST`** discards stale frames instead of queueing
  them — always process the freshest reality.
- **Buffer reuse**: `ByteBuffer` / `FloatArray` / resize `Bitmap` are allocated
  once and reused, so the GC never pauses the live stream.
- **GPU delegate with CPU fallback** (`CompatibilityList` + `setNumThreads(4)`),
  since GPU behavior varies across chipsets.
- **ImageNet normalization** is applied before inference — MiDaS expects
  mean/std-normalized RGB, not raw `[0,1]` pixels.
- **Zone closeness = 95th percentile** per sector (not the strict max), so a
  single hot pixel cannot spike the reading.
- **Exponential moving average** (`0.6*old + 0.4*new`) across frames prevents
  audio jitter.
- **`USAGE_ASSISTANCE_ACCESSIBILITY`** flags the tone as accessibility-critical
  to the OS.

## Risk areas (budget extra time)

- GPU delegate behaving inconsistently across chipsets (Snapdragon vs MediaTek
  vs Exynos) — prototype milestone 2 in isolation.
- `AudioTrack` streaming staying glitch-free under real thread scheduling —
  prototype milestone 4 in isolation.

## Stage 2

Mode B (object detection, distance fusion, tracking, spoken announcements)
builds on this foundation.
