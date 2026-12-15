# Gaia20 Sim-to-real Deployment

This package runs a Gaia20 reorientation ONNX policy against the physical hand. Cube poses arrive over ZMQ from the camera observer, joint commands are sent through the pip-installed `handsdk`, and a MuJoCo mirror scene reproduces the training observation/action pipeline.

## Install

```bash
pixi install -e deploy
```

This installs `handsdk>=1.0` from PyPI. The distribution is imported as `hand`; no `third_party` checkout is used.

## Run

Start each component in its own terminal:

```bash
pixi run -e deploy home
pixi run -e deploy vision
pixi run -e deploy play-real --ckpt <policy.onnx>
```

Use `vision-mvs` instead of `vision` for the legacy Hikvision camera backend.
The former RealSense repeated-face-ID board-PnP pipeline is available as
`vision-4-same-id`. For a software-only wiring check, pass `--driver mock` to
`play-real`.

### Calibrated AprilTag cube detection

The normal production task and optional pose mirror are:

```bash
pixi run -e deploy vision
pixi run -e deploy python \
  deploy/reorient/tools/pose_mirror_viewer.py
```

`vision` uses the calibrated positions and rotations of 24 unique
AprilTags from `deploy/cube_detect/apriltag_cube_24.yaml`. Any calibrated tag
can provide a complete cube pose; when several tags are visible, the observer
performs quality-weighted fusion with translation and rotation outlier
rejection. The YAML face normals must map one-to-one to the project's
TOP/BOTTOM/FRONT/BACK/LEFT/RIGHT axes in `config/cube_tags_face_ids.json`, or
startup fails. Calibration remains the responsibility of
`deploy/cube_detect/detect_apriltag_cube_24.py`.
The observer uses the native AprilTag3 Gray/HSV-V detector and quiet-zone color
scoring from `detect_apriltag_cube_24_apriltag3.py`. It shares the standalone
history-guided PnP refinement, color-weighted candidate fusion, and
position/orientation EMA. `vision` defaults to a 10 px minimum side, decision
margin 20, color score 0.05, color-weight floor 0.2, filter alpha 0.25, and a
2 px maximum reprojection error. A single missed frame or short detection
outage pauses publishing without clearing pose history.
Wrist-tag sampling, the training-aligned frame transform, and the ZMQ ABI stay
unchanged. Use `vision-4-same-id` only for the legacy repeated-ID board-PnP
layout.

`play-real` and `pose_mirror_viewer.py` render the stabilized `CubeReceiver`
pose directly. There is no second viewer-only pose filter, so both tools show
the same current position and orientation for equivalent position modes.
With `play-real --show-sim`, each completed auto-goal hold displays `Success`
at the top center of the MuJoCo viewer while keeping the achieved goal active
for `--success-pause-sec 3` seconds. The next goal is sampled only after this
non-blocking pause. Transient in-threshold frames, timeouts, and stuck resets
do not trigger the message. The notification uses MuJoCo's native text HUD at
the top center with the maximum 300% font scale. The asynchronous viewer thread
syncs the scene first, then submits `SUCCESS` on every visible frame and clears
the HUD when the notification ends.

Calibration, file ownership, coordinate conventions, runtime defaults, and
troubleshooting are documented in
[`deploy/cube_detect/README.md`](../cube_detect/README.md). In particular,
`apriltag_cube_24.yaml` is a measured hardware calibration rather than a
generic nominal layout. Validate a newly generated file before replacing it.

Observer preview controls are `q`/Esc to quit, `r` to clear cube pose history,
`w` to resample the world frame and automatic ROI, and `s` to select and persist
a manual ROI. The pose stream remains on port 5555; `vision` additionally
publishes its debug image on port 5557.
Periodic terminal status reports both measured throughput and the configured
camera target, for example `FPS: 32.6 | Expected FPS: 60`. The expected value
is the requested stream rate, not a guarantee of achieved detector throughput.
After starting a supported RealSense RGB stream, the backend sets
`auto_exposure_priority=0` and verifies the readback. Automatic exposure stays
enabled, but it may no longer reduce frame cadence to extend exposure. Add
lighting rather than restoring exposure priority when 60 FPS images are dark.

## Simulation-to-hardware joint mirror

Run without hardware first to validate the checkpoint and processed target trajectory:

```bash
pixi run -e deploy play-hil \
  --task Gaia20Hand_Reorient \
  --checkpoint-file <model.pt> \
  --num-envs 1 \
  --viewer native
```

Remove the cube, clear the physical workspace, then explicitly arm the hand:

```bash
pixi run -e deploy play-hil \
  --task Gaia20Hand_Reorient \
  --checkpoint-file <model.pt> \
  --num-envs 1 \
  --viewer native \
  --arm \
  --gaia-port /dev/ttyACM0 \
  --gaia-use-slcan
```

`play-hil` pins hardware to env 0 and locks the viewer at 1x. Finite processed
targets are mirrored without a per-step jump threshold. Closing the viewer or
pressing Ctrl-C saves `logs/hil/gaia20_hil_*.npz`; `target`, `sim_qpos`, and
`real_qpos` share the same 16-active-joint order and use radians.

## Components

| Path | Role |
|---|---|
| `scripts/cube_world_observer.py` | Camera detection and ZMQ cube pose publisher |
| `../cube_detect/` | Standalone cube calibration tools, runtime adapters, and calibrated geometry |
| `scripts/play_real.py` | ONNX control loop, goal handling, and mirror viewer |
| `scripts/play_hil.py` | Live single-environment Gaia20 simulation-to-hardware joint mirror |
| `lib/hand_driver.py` | Gaia20 `handsdk` driver and mock driver |
| `lib/real_hand_env.py` | Training-compatible real-hand environment |
| `tools/calib_check.py` | Camera/hand digital-twin alignment check |
| `config/` | Camera, observer, and control configuration |

The policy must be exported from `Gaia20Hand_Reorient`; the expected observation/action dimensions are 183 and 16.
