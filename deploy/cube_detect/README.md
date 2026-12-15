# AprilTag Cube Calibration and Pose Estimation

This directory owns camera-frame pose estimation for the AprilTag cubes used by
the Gaia20 deployment pipeline. It does not own the wrist/world-tag transform or
the ZMQ payload. Those remain in
`deploy/reorient/scripts/cube_world_observer.py`.

## Current 24-Tag Pipeline

The current debug pipeline uses a 50 mm cube with 24 unique `tag16h5` markers,
four per face. The checked-in calibration is hardware-specific: it contains the
measured position and rotation of every tag, not only the nominal sticker
layout.

| File | Role |
|---|---|
| `apriltag_cube_24.yaml` | Authoritative calibrated geometry for IDs 0 through 23 |
| `detect_apriltag_cube_24.py` | Standalone RealSense calibration and camera-frame pose viewer |
| `detect_apriltag_cube_24_apriltag3.py` | Production native AprilTag3 dual-channel/color-scored pose viewer and runtime helpers |
| `apriltag_cube_24_pose.py` | Validated project adapter imported by the observer |
| `apriltag_cube.yaml` | Legacy six-face calibration retained for `calibrated-offsets` |
| `detect_apriltag_cube.py` | Legacy six-face calibration/viewer tool |
| `apriltag_cube_pose.py` | Legacy six-face runtime helpers |

The native AprilTag3 standalone script and the observer share detection
selection, history-guided PnP refinement, color-weighted candidate fusion,
outlier rejection, and pose EMA implementations. Do not copy that math into the
observer.

## Install

From the repository root:

```bash
pixi install -e deploy
```

The deploy environment provides RealSense, OpenCV AprilTag, YAML, and ZMQ
dependencies. Use this environment for every command below.

## Validate the Existing Calibration

Connect the RealSense camera and run:

```bash
pixi run -e deploy python \
  deploy/cube_detect/detect_apriltag_cube_24_apriltag3.py \
  --calibration-file deploy/cube_detect/apriltag_cube_24.yaml
```

The production native AprilTag3 script loads the calibrated YAML and shows the
camera image plus a 3D cube view. Press `q` or Esc to exit. Confirm that:

- the printed family, tag size, cube size, and calibration path are correct;
- all six faces are reported as calibrated;
- the rendered cube pose remains continuous as visible faces change;
- the accepted tag IDs match the physical face in view.

## Create or Replace a Calibration

Create a fresh calibration at a new path first. Substitute measured dimensions
in meters when the hardware differs:

```bash
pixi run -e deploy python deploy/cube_detect/detect_apriltag_cube_24.py \
  --calibration-file /tmp/apriltag_cube_24.yaml \
  --family tag16h5 \
  --tag-size 0.020 \
  --cube-size 0.050
```

Show three mutually perpendicular faces until their samples complete, then show
the opposite corner to cover the other three faces. The script writes completed
face measurements to the selected YAML. Keep the cube still during each sample
window and preserve the physical ID layout defined in the file.

To intentionally discard and rebuild geometry in an existing file, pass
`--recalibrate` together with `--tag-size` and `--cube-size`. This overwrites its
calibrated face data, so validate a separate file before replacing the checked-in
calibration.

## Run the Integrated Observer

```bash
pixi run -e deploy vision
```

`vision` selects `calibrated-24` and currently sets:

| Setting | Value |
|---|---:|
| Detector/channels | native AprilTag3, Gray + HSV-V |
| Minimum tag side | 10 px |
| Minimum decision margin | 20 |
| Minimum quiet-zone color score | 0.05 |
| Color weight floor | 0.2 |
| Position/orientation EMA alpha | 0.25 |
| Maximum reprojection RMS | 2 px |
| Translation outlier threshold | `0.35 * cube_size_m` |
| Rotation outlier threshold | 25 degrees |
| Pose ZMQ endpoint | port 5555 |
| Debug image endpoint | port 5557 |

Any one calibrated tag can initialize a complete pose. Multiple consistent tags
are fused. A missing or rejected frame pauses publication while retaining pose
history for the next PnP refinement. Pressing `r` clears cube pose history;
pressing `w` also resamples the world frame and recomputes the automatic ROI.
Pressing `s` manually selects and persists `fast_roi` in `camera.yaml`.

The former repeated-face-ID board-PnP solver remains available as
`pixi run -e deploy vision-4-same-id` for the old physical tag layout.

## Frame and Quaternion Contract

The standalone solver returns `T_camera_cube` using native AprilTag3 corners
reordered into the calibrated OpenCV convention and checked OpenCV SQPnP. The
observer is the only component that may transform this result into the fixed
wrist-tag/training frame and publish it. The ZMQ orientation fields are SciPy
`x, y, z, w`; `CubeReceiver` converts them to MuJoCo/policy `w, x, y, z`.

Do not use `pupil_apriltags.pose_R` directly with the calibrated matrices, and do
not publish the standalone camera-frame pose directly to the policy.

The wrist/world tag is `tag16h5-1`, which overlaps cube tag ID 1. The observer
removes the spatially overlapping world-tag detection before cube fusion and
keeps an area-ratio fallback. Changing either physical marker requires updating
the observer command and revalidating this exclusion.

## Verification

The camera-independent regression suite is:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pixi run -e deploy python -m pytest \
  deploy/reorient/tests/test_calibrated_apriltag_cube_24_pose.py \
  deploy/reorient/tests/test_calibrated_apriltag_cube_pose.py
```

The first file covers the active 24-tag implementation. The second protects the
legacy `calibrated-offsets` path that remains available for compatibility.
Disabling plugin autoload prevents system ROS pytest plugins from leaking into
the Pixi environment.

## Troubleshooting

- `YAML model must be fixed_24_tag_cube`: the selected file is a legacy or
  incomplete calibration, not the 24-tag schema.
- Missing IDs or faces at startup: all IDs 0 through 23 and all six calibrated
  faces are required by the integrated observer.
- Pose is stable in the standalone viewer but wrong in the MuJoCo mirror: check
  wrist-tag/world-frame calibration rather than changing `T_camera_cube`.
- Pose jumps when tag 1 is visible: verify that the 96 mm world tag is not being
  treated as the smaller cube tag and that its configured family/ID are correct.
- ROI mode loses tags: press `w` to recompute the startup ROI, or `s` to select a
  new persistent ROI manually.
