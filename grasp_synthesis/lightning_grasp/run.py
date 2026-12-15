"""Run the unmodified upstream Lightning Grasp demo with a GaiaPro plugin."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from adapter import (
    OBJECT_CHOICES,
    export_geometric_candidates,
    make_robot_interface,
    prepare_urdf,
    resolve_object,
    sanitize_decomposed_collision_bodies,
)
from scipy.spatial.transform import Rotation


def root_pose_matrix(frame_file: Path) -> np.ndarray:
    frame = json.loads(frame_file.read_text(encoding="utf-8"))
    if set(frame) != {"root_pos_m", "root_quat_wxyz"}:
        raise ValueError("Root-frame file must contain root_pos_m and root_quat_wxyz")
    position = np.asarray(frame["root_pos_m"], dtype=np.float64)
    quaternion = np.asarray(frame["root_quat_wxyz"], dtype=np.float64)
    if position.shape != (3,) or quaternion.shape != (4,):
        raise ValueError("Invalid root-frame position or quaternion shape")
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError("Non-finite root-frame pose")
    if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-5):
        raise ValueError("Root-frame quaternion must be normalized")
    root = np.eye(4)
    root[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
    root[:3, 3] = position
    return root


def export_prefilter_diagnostic(result, world_from_base: np.ndarray, output: Path) -> int:
    """Save IK-adjusted poses for cross-backend collision comparison only."""
    q = result["q"].detach().cpu().numpy()
    poses = result["object_pose"].detach().cpu().numpy()
    if q.ndim != 2 or q.shape[1] != 21 or poses.shape != (len(q), 4, 4):
        raise ValueError("Unexpected upstream prefilter pose dimensions")
    if len(q) != len(poses):
        raise ValueError("Upstream pose batches have different lengths")
    with output.open("w", encoding="utf-8") as stream:
        for index in range(len(q)):
            angles, pose = q[index], poses[index]
            world_pose = world_from_base @ pose
            quat = Rotation.from_matrix(world_pose[:3, :3]).as_quat()
            stream.write(json.dumps({
                "stage": "pre_filter_diagnostic_only",
                "q_rad": angles.tolist(),
                "object_pos_m": world_pose[:3, 3].tolist(),
                "object_quat_wxyz": quat[[3, 0, 1, 2]].tolist(),
            }, allow_nan=False) + "\n")
    return len(q)


def export_contact_adjustment_diagnostic(result, world_from_base: np.ndarray, output: Path) -> int:
    """Export contact-adjustment geometry without presenting it as a grasp.

    The upstream post-filter output is often empty for a mismatched robot.  The
    contact-adjustment result is still useful for diagnosing frame and mesh
    alignment, but it must remain explicitly outside the cache/validation
    contract until MuJoCo reports a no-penetration state.
    """
    required = (
        "q",
        "object_pose",
        "target_pos",
        "target_normal",
        "contact_pos",
        "contact_normal",
        "contact_link_id",
    )
    if any(key not in result for key in required):
        missing = [key for key in required if key not in result]
        raise ValueError(f"Contact-adjustment result missing keys: {missing}")
    arrays = {key: result[key].detach().cpu().numpy() for key in required}
    q = arrays["q"]
    poses = arrays["object_pose"]
    link_ids = arrays["contact_link_id"]
    if q.ndim != 2 or q.shape[1] != 21 or poses.shape != (len(q), 4, 4):
        raise ValueError("Unexpected contact-adjustment pose dimensions")
    if link_ids.ndim != 2 or link_ids.shape[0] != len(q):
        raise ValueError("Unexpected contact-adjustment link-id dimensions")
    for key in ("target_pos", "target_normal", "contact_pos", "contact_normal"):
        if arrays[key].shape != (*link_ids.shape, 3):
            raise ValueError(f"Unexpected {key} dimensions")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for index in range(len(q)):
            world_pose = world_from_base @ poses[index]
            quat = Rotation.from_matrix(world_pose[:3, :3]).as_quat()
            row = {
                "stage": "contact_adjustment_diagnostic_only",
                "q_rad": q[index].tolist(),
                "object_pos_m": world_pose[:3, 3].tolist(),
                "object_quat_wxyz": quat[[3, 0, 1, 2]].tolist(),
                "target_pos_base_m": arrays["target_pos"][index].tolist(),
                "target_normal_base": arrays["target_normal"][index].tolist(),
                "contact_pos_link_m": arrays["contact_pos"][index].tolist(),
                "contact_normal_link": arrays["contact_normal"][index].tolist(),
                "contact_link_id_upstream": link_ids[index].tolist(),
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return len(q)


def nonfinite_count(value, chunk_elements: int = 1 << 22) -> int:
    """Count non-finite entries without allocating a mask the size of the input.

    This is called on the IK Jacobian, which at large batch sizes is one of the
    biggest tensors in the whole search. ``~torch.isfinite(t)`` needs a full-size
    byte tensor *on top of* it, and on a card that is already nearly full that
    transient is what fails -- it took down a 256x256 run at the first IK step,
    after the Jacobian itself had been computed successfully.
    """
    import torch

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.numel() == 0:
        return 0
    if not tensor.is_contiguous():
        # Chunking a non-contiguous tensor would need a full-size copy first,
        # which is the allocation being avoided. These are small in practice.
        return int((~torch.isfinite(tensor)).sum().item())
    flat = tensor.view(-1)
    step = max(1, int(chunk_elements))
    if flat.numel() <= step:
        return int((~torch.isfinite(flat)).sum().item())
    total = 0
    for start in range(0, flat.numel(), step):
        total += int((~torch.isfinite(flat[start : start + step])).sum().item())
    return total


def install_upstream_corrections(
    demo, world_from_base: np.ndarray, output: Path, *, diagnostics: bool
) -> None:
    """Patch the upstream kernels the demo resolves at call time.

    Two unrelated kinds of patch live here, and conflating them was a trap: the
    buffer initialisation in ``batch_jacobian`` is a *correctness* fix (upstream
    leaves pooled buffers holding the previous tenant's non-finite values, and
    the IK accumulates into them), while everything else only counts survivors
    and changes no result. The correctness fix is installed unconditionally.
    ``--diagnose-filters`` adds the counters -- it used to gate both, so running
    without the flag silently searched on a poisoned Jacobian buffer.

    The counters are not free: they read tensors the size of the Jacobian, which
    is why they stay behind the flag.
    """
    import torch
    from lygra.pipeline.module import collision, postprocess
    from lygra.utils.transform_utils import batch_object_transform

    def trace_stage(name, original):
        def traced(*args, **kwargs):
            result = original(*args, **kwargs)
            if name == "contact_domains":
                count = len(result[3])
                extra = {
                    "domain_pos_nonfinite": nonfinite_count(result[0]),
                    "domain_normal_nonfinite": nonfinite_count(result[1]),
                    "object_pose_nonfinite": nonfinite_count(result[3]),
                }
            elif name == "contact_search":
                count = len(result[3])
                extra = {
                    "target_pos_nonfinite": nonfinite_count(result[0]),
                    "target_normal_nonfinite": nonfinite_count(result[1]),
                    "object_pose_nonfinite": nonfinite_count(result[3]),
                }
            else:
                count = len(result["q"])
                extra = {"q_nonfinite": nonfinite_count(result["q"])}
            print(json.dumps({"diagnostic_stage": name, "rows": count, **extra}), flush=True)
            if name == "contact_adjustment":
                destination = output.with_suffix(".prefilter.jsonl")
                export_prefilter_diagnostic(result, world_from_base, destination)
                print(json.dumps({"diagnostic_stage": "prefilter_export", "rows": count, "path": str(destination)}))
                adjusted = output.with_suffix(".contact-adjustment.jsonl")
                export_contact_adjustment_diagnostic(result, world_from_base, adjusted)
                print(json.dumps({"diagnostic_stage": "contact_adjustment_export", "rows": count, "path": str(adjusted)}))
            return result

        return traced

    if diagnostics:
        for name, attr in (
            ("contact_domains", "sample_pose_and_contact_from_interaction"),
            ("contact_search", "search_contact_point"),
            ("coarse_ik", "batch_ik"),
            ("contact_adjustment", "batch_contact_adjustment"),
        ):
            setattr(demo, attr, trace_stage(name, getattr(demo, attr)))

    original_filter = postprocess.batch_filter_collision

    def traced_filter(tree, q, object_pose, object_point, self_collision_link_pairs, decomposed_mesh_data, **kwargs):
        # Extra checks are read-only; the original combined mask still decides acceptance.
        if len(q) == 0:
            return original_filter(
                tree,
                q,
                object_pose,
                object_point,
                self_collision_link_pairs,
                decomposed_mesh_data,
                **kwargs,
            )
        points = batch_object_transform(object_pose, object_point)["pos"]
        object_mask = collision.batch_object_hand_collision_check(
            tree=tree, q=q, object_point=points, mesh=decomposed_mesh_data, ret_collision=False
        )
        hand_mask, pair_collisions, _ = collision.batch_hand_self_collision_check(
            tree, q=q, self_collision_link_pairs=self_collision_link_pairs, mesh=decomposed_mesh_data
        )
        pair_counts = pair_collisions.int().sum(dim=0)
        worst_pairs = pair_counts.topk(min(5, len(pair_counts))).indices.tolist()
        names = tree.get_all_link_names()
        body_names = {
            int(body): name
            for link_id, body_ids in decomposed_mesh_data["link_body_id"].items()
            for body in body_ids
            for name in (names[link_id],)
        }
        pairs = self_collision_link_pairs.detach().cpu().tolist()
        print(json.dumps({
            "diagnostic_stage": "postprocess_collision",
            "rows": len(q),
            "object_clear": int(object_mask.sum().item()),
            "self_clear": int(hand_mask.sum().item()),
            "both_clear": int((object_mask & hand_mask).sum().item()),
            "worst_self_collision_pairs": [
                {"links": [body_names[int(body)] for body in pairs[index]], "rows": int(pair_counts[index].item())}
                for index in worst_pairs if pair_counts[index].item() > 0
            ],
        }), flush=True)
        return original_filter(
            tree, q, object_pose, object_point, self_collision_link_pairs, decomposed_mesh_data, **kwargs
        )

    if diagnostics:
        postprocess.batch_filter_collision = traced_filter

    # Contact adjustment returns only rows below its error threshold. Trace the
    # underlying IK error before that filter so a zero-row result is explainable.
    import lygra.pipeline.module.kinematics as kinematics

    original_contact_ik = kinematics.batch_contact_ik

    def traced_contact_ik(*args, **kwargs):
        result = original_contact_ik(*args, **kwargs)
        error = result.get("err")
        if error is not None and len(error):
            values = error.detach().sqrt().amax(dim=-1)
            print(json.dumps({
                "diagnostic_stage": "contact_ik_error",
                "rows": len(values),
                "max_mm": float(values.max() * 1000),
                "median_mm": float(values.median() * 1000),
                "under_4mm": int((values < 0.004).sum()),
            }), flush=True)
        return result

    if diagnostics:
        kinematics.batch_contact_ik = traced_contact_ik

    # Upstream solves the damped least squares with torch.linalg.solve, which
    # propagates a non-finite Jacobian or residual into a non-finite dq instead
    # of raising. The two kernels below are where such a value can first appear,
    # so reporting their inputs separates "the targets are already bad" from
    # "the solver diverged". Capped because the finetune loop calls them often.
    nan_budget = [3]

    def report_nonfinite(stage, **counts):
        if nan_budget[0] <= 0:
            return
        nan_budget[0] -= 1
        print(json.dumps({"diagnostic_nonfinite": stage, **counts}), flush=True)

    def make_traced_dx(original):
        def traced_contact_dx(
            contact_pos0, contact_pos1, target_contact_pos0, target_contact_pos1, *args, **kwargs
        ):
            result = original(
                contact_pos0, contact_pos1, target_contact_pos0, target_contact_pos1, *args, **kwargs
            )
            report_nonfinite(
                "compute_contact_ik_dx",
                contact_pos0=nonfinite_count(contact_pos0),
                contact_pos1=nonfinite_count(contact_pos1),
                target_contact_pos0=nonfinite_count(target_contact_pos0),
                target_contact_pos1=nonfinite_count(target_contact_pos1),
                dx=nonfinite_count(result),
            )
            return result

        return traced_contact_dx

    def make_traced_dq(original):
        def traced_dq(J, dx, regularization, *args, **kwargs):
            result = original(J, dx, regularization, *args, **kwargs)
            report_nonfinite(
                "compute_dq_new_tall",
                J=nonfinite_count(J),
                dx=nonfinite_count(dx),
                dq=nonfinite_count(result),
                regularization=float(regularization),
                dq_absmax=float(result.abs().nan_to_num().max()) if result.numel() else None,
            )
            return result

        return traced_dq

    # `batch_jacobian` clears a caller-supplied buffer with `out = out * 0.0`, and
    # `batch_contact_ik` does the same with `J_err = J_err_buffer * 0`. Neither can
    # clear a non-finite value: inf * 0 is NaN and NaN * 0 is NaN. The IK reuses
    # pooled buffers, so one bad entry latches for the rest of the run. Reporting
    # the inputs separates "the FK result arrived non-finite" from "the buffer
    # arrived already poisoned".
    jacobian_budget = [6]

    def report_jacobian(**counts):
        remaining = jacobian_budget[0]
        if remaining <= 0:
            return
        jacobian_budget[0] = remaining - 1
        if remaining > 3 and not any(counts.values()):
            return
        print(json.dumps({"diagnostic_nonfinite": "batch_jacobian_inputs", **counts}), flush=True)

    def make_traced_jacobian(original):
        def traced_jacobian(tree, joint_q, fk_joint_buffer=None, fk_link_buffer=None, out=None, **kwargs):
            if diagnostics:
                report_jacobian(
                    q=nonfinite_count(joint_q),
                    out_before=nonfinite_count(out) if out is not None else None,
                    fk_link_before=(
                        nonfinite_count(fk_link_buffer) if fk_link_buffer is not None else None
                    ),
                    fk_joint_before=(
                        nonfinite_count(fk_joint_buffer) if fk_joint_buffer is not None else None
                    ),
                )
            # The pool hands out torch.empty memory, and upstream clears the result
            # buffer with `out = out * 0.0`, which cannot clear a non-finite value
            # (inf * 0 and NaN * 0 are both NaN). Every cell is accumulated into with
            # `+=`, so residue from the previous tenant of that memory lands in the
            # Jacobian. Zero it for real; the intents are identical.
            if out is not None:
                out.zero_()
            # batch_fk rewrites every child link but leaves the base link as it found
            # it whenever a buffer is supplied, and the pool never initialized this
            # one either. Mirror the identity batch_fk installs for its own buffers.
            if fk_link_buffer is not None:
                fk_link_buffer[:, tree.get_link_id(tree.get_base_link()), :, :] = torch.eye(
                    4, dtype=fk_link_buffer.dtype, device=fk_link_buffer.device
                )
            return original(
                tree,
                joint_q,
                fk_joint_buffer=fk_joint_buffer,
                fk_link_buffer=fk_link_buffer,
                out=out,
                **kwargs,
            )

        return traced_jacobian

    # `lygra.pipeline.module.kinematics` re-exports only part of the pipeline, and
    # these kernels live in `lygra.kinematics`, where the IK body resolves them
    # as its own module globals. Patch whichever module actually owns each name.
    import lygra.kinematics as kinematics_core

    for module in {id(candidate): candidate for candidate in (kinematics, kinematics_core)}.values():
        if diagnostics:
            if hasattr(module, "compute_contact_ik_dx"):
                module.compute_contact_ik_dx = make_traced_dx(module.compute_contact_ik_dx)
            if hasattr(module, "compute_dq_new_tall"):
                module.compute_dq_new_tall = make_traced_dq(module.compute_dq_new_tall)
        if hasattr(module, "batch_jacobian"):
            module.batch_jacobian = make_traced_jacobian(module.batch_jacobian)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream",
        type=Path,
        required=True,
        help="Checkout of zhaohengyin/lightning-grasp",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Geometric candidates JSONL (not training cache)",
    )
    parser.add_argument(
        "--object",
        choices=OBJECT_CHOICES,
        default="hammer",
        help="Object to search grasps for; the downstream cache is hammer-only",
    )
    parser.add_argument("--batch-size-outer", type=int, default=4)
    parser.add_argument("--batch-size-inner", type=int, default=4)
    parser.add_argument(
        "--diagnose-filters",
        action="store_true",
        help=(
            "Report stage and collision-mask counts. Reads tensors the size of the IK "
            "Jacobian, so it costs real GPU memory at large batch sizes; the buffer "
            "corrections are installed either way."
        ),
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate and prepare assets without loading CUDA",
    )
    args = parser.parse_args()
    if min(args.batch_size_outer, args.batch_size_inner) < 1:
        parser.error("batch sizes must be positive")
    upstream = args.upstream.resolve()
    if not (upstream / "demo.py").is_file():
        parser.error("--upstream must point to a Lightning Grasp checkout containing demo.py")
    output_dir = args.output.resolve().parent
    # Only --prepare-only may build the object mesh: it is baked through the
    # project's MuJoCo asset layer, and the upstream interpreter has no mujoco.
    object_mesh, object_id = resolve_object(
        args.object, output_dir / "objects", write_missing=args.prepare_only
    )
    if not object_mesh.is_file():
        raise FileNotFoundError(object_mesh)
    urdf = prepare_urdf(output_dir / "gaiapro_resolved.urdf")
    frame_file = output_dir / "gaiapro_world_from_base.json"
    if args.prepare_only:
        from stella_reorientation.tasks.pose_reach.scripts.gaiapro_grasp_scene import (
            GAIA_PRO_GRASP_ROBOT_INIT_STATE,
        )

        state = GAIA_PRO_GRASP_ROBOT_INIT_STATE
        frame_file.write_text(
            json.dumps(
                {
                    "root_pos_m": list(state.pos),
                    "root_quat_wxyz": list(state.rot),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "urdf": str(urdf),
                    "frame": str(frame_file),
                    "object": str(object_mesh),
                    "object_id": object_id,
                    "stage": "assets_prepared",
                }
            )
        )
        return
    if not frame_file.is_file():
        parser.error("Run --prepare-only in the project Pixi environment first (same --output directory)")
    root = root_pose_matrix(frame_file)

    sys.path.insert(0, str(upstream))
    try:
        from lygra.robot import RobotFactory  # type: ignore[import-not-found]
        from lygra.robot.base import RobotInterface  # type: ignore[import-not-found]
    except (ImportError, OSError) as exc:
        raise RuntimeError("Upstream Python/CUDA dependencies unavailable; use --prepare-only to check assets") from exc
    RobotFactory.register("gaiapro_poise", make_robot_interface(RobotInterface, urdf))

    spec = importlib.util.spec_from_file_location("lightning_upstream_demo", upstream / "demo.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load upstream demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    original_get_decomposed = demo.get_urdf_mesh_decomposed

    def get_sanitized_decomposed_mesh(*arguments, **keywords):
        mesh_data = original_get_decomposed(*arguments, **keywords)
        tree = keywords.get("tree")
        if tree is None:
            tree = arguments[1]
        return sanitize_decomposed_collision_bodies(
            mesh_data,
            tree.get_all_link_names(),
        )

    # The upstream demo imported this function into its module namespace, so
    # replace only that local symbol. No upstream source or binary is changed.
    demo.get_urdf_mesh_decomposed = get_sanitized_decomposed_mesh
    install_upstream_corrections(
        demo, root, args.output.resolve(), diagnostics=args.diagnose_filters
    )
    captured: dict = {}
    original_tree = demo.build_kinematics_tree
    original = demo.batch_assign_free_finger_and_filter

    def capture_tree(*arguments, **keywords):
        tree = original_tree(*arguments, **keywords)
        captured["link_names"] = tuple(tree.get_all_link_names())
        return tree

    def capture_result(*arguments, **keywords):
        # Upstream's postprocess kernel does not accept a zero-row batch. An
        # empty contact-adjustment result is already a valid negative outcome;
        # return it unchanged so diagnostics can report the real stage count.
        input_result = keywords.get("result")
        if input_result is None and len(arguments) >= 2:
            input_result = arguments[1]
        if input_result is not None and len(input_result["q"]) == 0:
            result = input_result
        else:
            result = original(*arguments, **keywords)
        for key in (
            "q",
            "object_pose",
            "target_pos",
            "target_normal",
            "contact_pos",
            "contact_normal",
            "contact_link_id",
        ):
            captured[key] = result[key].detach().cpu().numpy()
        return result

    # The official demo discards its final result when --visualize is disabled.
    # Capture the tree's actual link order and final filter output without changing upstream.
    demo.build_kinematics_tree = capture_tree
    demo.batch_assign_free_finger_and_filter = capture_result
    demo_args = argparse.Namespace(
        robot="gaiapro_poise",
        batch_size_outer=args.batch_size_outer,
        batch_size_inner=args.batch_size_inner,
        n_contact=3,
        n_sample_point=2048,
        ik_finetune_iter=5,
        zo_lr_sigma=5,
        cf_accel="lbvhs2",
        object_pose_sampling_strategy="canonical",
        visualize=False,
        object_mesh_path=str(object_mesh),
    )
    try:
        demo.main(demo_args)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    if "q" not in captured or not len(captured["q"]):
        raise RuntimeError("Upstream pipeline returned no result; output not written")

    count = export_geometric_candidates(captured, root, args.output.resolve(), object_id)
    print(f"Exported {count} geometry-only candidates; no q_cmd or dynamic certification")


if __name__ == "__main__":
    main()
