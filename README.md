---
title: Photo Fusion
emoji: 🌖
colorFrom: pink
colorTo: red
sdk: docker
pinned: false
license: apache-2.0
short_description: It lets you combine  two different people on same background
---

# Photo Fusion V2 (development)

Two person photographs + background -> person extraction -> interactive placement -> composite and conservative foreground-only color matching.

## Run locally

Python 3.11 is recommended.

```sh
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860. The segmentation model downloads on first use. Docker uses one Gunicorn worker with four threads; keep one worker until multi-process storage locking and inference coordination are implemented.

## Configuration

| Variable | Default |
|---|---|
| SESSION_DIR | /tmp/photo-fusion/sessions |
| FINAL_IMAGE_DIR | /tmp/photo-fusion/final |
| SESSION_TTL_SECONDS | 3600 |
| FINAL_IMAGE_LIMIT_MB | 500 |
| TEMP_IMAGE_LIMIT_MB | 512 |
| MAX_SESSIONS | 32 |
| SEGMENTATION_MODEL | u2net_human_seg |

Original person photos are not intentionally retained. Cutouts, backgrounds and previews expire after inactivity; browser cleanup is best effort. Final images are retained only on explicit opt-in. The archive is private, has no public listing or download endpoint and evicts oldest files first. Set FINAL_IMAGE_LIMIT_MB=0 to disable retention. Session URLs are high-entropy bearer capabilities, not authenticated accounts; do not share them. Do not commit uploaded photos or archives to Git.

For persistence on Hugging Face, mount private persistent storage and point FINAL_IMAGE_DIR to a directory on that mount. Default /tmp storage does not survive a container replacement. Keep the session directory separate. Check mount support and permissions before deployment.

## Testing

```sh
python -m unittest discover -s tests -v
```

Phase 1 intentionally uses conservative color matching, not the previous incompatible neural checkpoint. Proper pretrained harmonization and model benchmarking belong to phase 2. This development branch is not yet validated on Hugging Face.

## Phase 2 image processing

Default HARMONIZATION_MODE=color uses bounded per-subject local color matching. The editor offers intensity and optional contact shadows. Set HARMONIZATION_MODE=neural only after installing a trusted compatible upstream Harmonizer source, its dependencies and checkpoint, and setting HARMONIZER_SOURCE_DIR and HARMONIZER_CHECKPOINT. The optional adapter validates weights strictly and falls back to local color matching on failure. The official model has noncommercial licensing restrictions; review upstream terms before deployment. Neural inference has not yet been validated against the upstream checkpoint. Shadows are heuristic and off by default.

## Editor and benchmarking

The responsive vanilla JS editor uses source-image coordinates, pointer events for mouse/touch, aspect ratio lock, reset and side-by-side comparison. Set ALPHA_MATTING=1 to test the optional rembg matting step; disabled by default because CPU latency can increase. CPU provider is explicit. Run the benchmark separately for each supported model using consented sample images:

    python scripts/benchmark_segmentation.py --model u2net_human_seg --images samples/person.jpg --output benchmark/u2net

Compare saved cutouts and timing/RSS output before changing SEGMENTATION_MODEL. The GitHub Actions workflow runs unit tests, syntax checks and a Docker health smoke test; it does not download models or benchmark inference. The optional neural model still requires trusted upstream source, compatible checkpoint and separate dependencies.

## Release
Rotation and horizontal flip are supported. The Space uses free CPU Basic and a private ephemeral archive; no paid storage is configured. See the upstream Harmonizer license before enabling neural mode.
