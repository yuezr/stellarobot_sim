# GaiaPro × Lightning Grasp: independent contact-field route

The existing `pose_reach/scripts/generate_workspace_grasps.py` and its candidate
data remain unchanged. This directory instead uses the **upstream** Lightning
Grasp contact-field, contact search, IK adjustment and collision-filtering
pipeline. Upstream is an external checkout; no upstream code or binary is
vendored here. Reference revision used for this integration:
`af43818e864b0389c97b73429e5e60de2a2de593`.

This is the first, **geometric-candidate** slice of the POISE grasp-reset route.
It is **not** a faithful full POISE cache generator yet. The public upstream
demo outputs `q`, object pose and contact geometry, but not POISE's force-to-position command
`q_cmd`, perturbation/resolution or two-second gravity/position-control
validation. Output intentionally has no `q_cmd_rad` and is **not accepted** by
the existing dynamic scanner or reset cache. Never treat it as training data.

## Setup and diagnostic

Obtain the official repository separately (academic/noncommercial upstream
license: CC-BY-NC 4.0). Create its recommended Python 3.9 environment and
install its published Python-version-specific `geometry.so` and `lbvh.so` as
in the upstream README. This project's Pixi environment is not modified; it
does not include `urdfpy` or those upstream binaries. The published binary
compatibility list does not establish RTX 5060 / Blackwell compatibility.

Inspect prerequisites before attempting any CUDA search:

```sh
pixi run python grasp_synthesis/lightning_grasp/doctor.py \
  --upstream /path/to/lightning-grasp \
  --python /path/to/upstream/env/bin/python
```

Omit `--python` to inspect the current Pixi interpreter. This command reads
the upstream checkout, project assets and Python package *locations* (including
`urdfpy`, `open3d`, `torch` and other directly imported demo packages) without
importing CUDA or changing the environment. It emits one JSON object and exits
nonzero when required files/modules/version are missing. `ready: true` means
only that these static prerequisites are present; the `gpu_binary_compatibility`
field remains `not_verified`. It does not guarantee module imports, Blackwell
compatibility or a successful upstream search. The official demo's bundled
hand/object assets are not needed for our custom GaiaPro/prism invocation.

From the repository root, check assets **without** CUDA or upstream imports:

```sh
pixi run python grasp_synthesis/lightning_grasp/run.py \
  --upstream /path/to/lightning-grasp \
  --output .tmp/lightning-geometric.jsonl --prepare-only
```

When the upstream Python/CUDA environment is available, run from the project
root with that environment's Python and the editable `stella_reorientation`
project installed (or its `src` directory on `PYTHONPATH`):

```sh
python grasp_synthesis/lightning_grasp/run.py \
  --upstream /path/to/lightning-grasp \
  --output .tmp/lightning-geometric.jsonl \
  --batch-size-outer 4 --batch-size-inner 4
```

Input URDF and convex collision meshes come from this repository's GaiaPro
asset, and object mesh is `hexagonal_prism_40x50.obj` (meters). The runner
generates `gaiapro_resolved.urdf` and `gaiapro_world_from_base.json` alongside
the requested output. The runtime absolute mesh paths intentionally make the
URDF machine-local. The frame JSON is produced by the Pixi preparation step
from the project's prism-scene config; the upstream Python 3.9 environment
does not need `mjlab` or `stella_reorientation` installed. Run both commands
with the same output directory. Regenerate assets after moving the project.
Five fingertip contact patches and a provisional base-frame canonical box
`x=[.055,.10], y=[-.025,.025], z=[.065,.14]` meters seed the upstream search.
These bounds are **not** a calibrated palm workspace. Compare FK contact
surfaces to the MuJoCo scene before claiming useful grasp coverage.

The output contains the upstream 21-DOF `q`, with joint order checked against
GaiaPro, and `T_world_object = T_world_base × T_base_object` using the existing
prism-scene robot root pose. Rotations are serialized `wxyz`; no controller
command or stability label is manufactured. The URDF collision meshes are
changed to the convex OBJ assets used by the MuJoCo robot, but collision
semantics and contact parameters still require a real cross-backend check.

Each row also contains the post-filter contact metadata paired with that row's
`q` and object pose. `contact_target_pos_base_m` and
`contact_target_normal_base` describe desired object contacts in the upstream
hand-base frame; `contact_pos_link_m` and `contact_normal_link` describe the
refined hand contacts in their individual link-local frames. The matching
`contact_link_id_upstream` values are **upstream kinematic-tree IDs**, not
MuJoCo body IDs. The runner captures the actual upstream tree order and exports
`contact_link_names` after checking every ID maps to an enabled fingertip.
The base-to-world transform applies
only to the serialized object pose; link-local contacts are deliberately not
mislabelled as world coordinates. All contact arrays have a common K axis
within each row. Missing or mismatched arrays abort export before writing.
Before evaluating contact wrenches or producing a control command, check
hand/object FK alignment in GaiaPro simulation and use the actual actuator
limits. Existing geometry-only files without `contact_link_names` should be
regenerated; no IDs are reconstructed from URDF ordering after the fact.

## CPU cross-backend geometry check

After the upstream search has exported geometry-only candidates, run in the
project's Pixi environment (no CUDA needed for this check):

```sh
pixi run python grasp_synthesis/lightning_grasp/validate_geometry.py \
  --candidates .tmp/lightning-geometric.jsonl \
  --output .tmp/lightning-geometry-check.jsonl
```

This compiles the *current* GaiaPro/40 × 50 mm prism mjlab scene on CPU, sets
each row's object pose and 21 joint angles, and forwards MuJoCo kinematics
without stepping dynamics. The URDF `right_base_link` is compared to the
MuJoCo `right_palm_link` root; upstream object-contact targets in that base
frame and refined fingertip contact points in link-local frames are transformed
to world coordinates. A `pass` means the paired point errors, object-target
surface gaps, and reported fingertip-point distances to the matching MuJoCo
collision hulls are each at most 2 mm; initial hand–object collision
penetration must be at most 0.2 mm (all configurable).
The prism surface is calculated from the registered across-flats/height asset
dimensions, including side faces, caps and edges. The JSONL also records
per-point errors, object- and fingertip-surface gaps, normal dot products and
MuJoCo's initial hand–object contact count. A nonzero count is **not** required
for this geometry gate: paired points near their respective surfaces do not
prove actual contact or useful force. The fingertip distance uses MuJoCo's
compiled collision convex hull (not the visual mesh); unsupported or ambiguous
fingertip collision geometry fails explicitly. Neither outcome establishes
wrench feasibility, force closure or long-term stability. A failed row produces
a nonzero exit code while preserving
its diagnostic output. Output stage is `geometry_checked_only`, never a cache.

The project Pixi environment intentionally does not include upstream `urdfpy`,
`open3d` or the CUDA extensions. An isolated Python 3.9 environment has loaded
the official v1.0.0 extensions and run portions of the upstream CUDA search on
an RTX 5060 (see the isolated-runtime engineering log). A 1 × 1 trial was
filtered empty before IK and hit an upstream empty-tensor reshape error; a
4 × 4 trial reached IK and postprocessing but produced **zero solutions**.
There are therefore no real upstream candidates to pass through this geometry
checker yet. Executing CUDA kernels is not evidence of a working grasp search,
and a synthetic geometry-check `pass` is not a certified grasp.

For a small filter diagnostic, append `--diagnose-filters` to the upstream
runner invocation. It prints counts at contact-domain, search, IK and
adjustment stages, then separate object-clear and self-clear collision masks,
including the most frequent self-collision link pairs. It re-evaluates masks
for reporting and leaves the upstream acceptance decision unchanged. In the
recorded 4 × 4 runs the adjusted rows all failed self-collision, and most
also failed object collision. At that time the GaiaPro MJCF disabled four
non-thumb `link_1` geoms and the `right_thumb_link_2` geom; the adapter
omitted their collision meshes to match. The current MJCF instead enables
all link collision shells, and the adapter retains all their convex meshes.
MuJoCo still excludes adjacent and selected palm–proximal pairs, which the
upstream adapter does not fully model. The historical disabled-link run, before
the full-shell model update, produced an
8 × 8 follow-up produced 19 adjusted rows, but still had 0/19 self-clear rows
in every postprocessing retry and returned zero official solutions. MuJoCo
replay found object penetration in all 19 rows (0.51–27.40 mm) and hand–hand
contact in 16/19 rows, so these remain diagnostic-only. See the
isolated-runtime engineering log for counts and limits.

## Next acceptance gates

1. Diagnose the provisional canonical workspace, fingertip contact patches
   and filter counts without loosening physical acceptance thresholds. Obtain
   actual upstream solutions, inspect diversity and pass them through the CPU
   geometry check above. Inspect actual contact layout and force before
   treating paired surface points as physical contacts.
2. Implement POISE-style feasible contact forces and force-to-`q_cmd` conversion
   for GaiaPro's **actual** position actuators; validate joint limits and
   no-penetration rather than substituting `q_cmd=q` silently.
3. Perturb and re-solve legal contacts; perform 2 s gravity/position-control
   screening and longer multi-seed/wrist-pitch tests. In the legacy branch,
   changing `q_cmd` alone improved 2 s startup support but failed longer holds;
   compare 50–250 ms contact loss and relative palm/object drift. Only then translate
   survivors into the existing scanner contract and a prism-specific reset cache.

Local contract checks: `pixi run pytest -q tests/grasp_synthesis/test_lightning_adapter.py`.
