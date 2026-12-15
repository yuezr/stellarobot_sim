"""Read-only prerequisite diagnostics for the upstream Lightning Grasp route.

This checker inspects files and asks the selected Python interpreter to locate
``urdfpy`` and ``open3d`` without importing them. It never loads the upstream
CUDA extensions or initializes CUDA/GPU state.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Any

SUPPORTED_PYTHON = ((3, 8), (3, 10))
REQUIRED_MODULES = ("urdfpy", "open3d", "torch", "trimesh", "networkx", "scipy", "tqdm", "numpy")
ROBOT_ASSET_RELATIVE = Path("src/stella_reorientation/assets/robots/Gaiapro_Right")
PRISM_ASSET_RELATIVE = Path("src/stella_reorientation/assets/objects/inhand_object")
PROJECT_ENTRYPOINTS = (
    Path("src/stella_reorientation/tasks/pose_reach/scripts/gaiapro_grasp_scene.py"),
    Path("src/stella_reorientation/assets/robots/Gaiapro_Right/gaiapro_right_cfg.py"),
    Path("src/stella_reorientation/assets/objects/inhand_object/hexagonal_prism_cfg.py"),
)
PRISM_MESH_RELATIVE = PRISM_ASSET_RELATIVE / "meshes/hexagonal_prism_40x50.obj"
ROBOT_URDF_RELATIVE = ROBOT_ASSET_RELATIVE / "urdf/Gaiapro_Right.urdf"
ROBOT_MESH_URI_PREFIX = "package://Gaiapro_Right/meshes/"

_PYTHON_PROBE = r"""
import importlib.util
import json
import sys

modules = {}
for name in ("urdfpy", "open3d", "torch", "trimesh", "networkx", "scipy", "tqdm", "numpy"):
    try:
        modules[name] = importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        modules[name] = False

print(json.dumps({
    "executable": sys.executable,
    "version": list(sys.version_info[:3]),
    "modules": modules,
}))
"""


def _resolve_python(executable: str) -> str | None:
    candidate = os.path.expanduser(executable)
    return shutil.which(candidate)


def _probe_python(executable: str) -> dict[str, Any]:
    """Probe version and top-level module specs, without importing dependencies."""
    resolved = _resolve_python(executable)
    if resolved is None:
        return {"ok": False, "requested": executable, "error": "interpreter not found or not executable"}

    try:
        result = subprocess.run(
            [resolved, "-B", "-c", _PYTHON_PROBE],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "requested": executable, "executable": resolved, "error": str(exc)}

    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()
        return {
            "ok": False,
            "requested": executable,
            "executable": resolved,
            "error": detail[-1] if detail else f"interpreter exited with status {result.returncode}",
        }

    try:
        # Taking the final line tolerates harmless startup output from a local
        # sitecustomize while keeping the doctor's own stdout as a single JSON.
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        version = tuple(int(part) for part in payload["version"][:3])
        modules = {name: bool(payload["modules"][name]) for name in REQUIRED_MODULES}
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "requested": executable,
            "executable": resolved,
            "error": f"invalid interpreter probe output: {exc}",
        }

    payload["version"] = list(version)
    payload["modules"] = modules
    payload["requested"] = executable
    payload["ok"] = True
    return payload


def _inspect_project_assets(project_root: Path) -> dict[str, Any]:
    robot_root = project_root / ROBOT_ASSET_RELATIVE
    entrypoints = {str(relative): (project_root / relative).is_file() for relative in PROJECT_ENTRYPOINTS}
    entrypoints[str(ROBOT_URDF_RELATIVE)] = (project_root / ROBOT_URDF_RELATIVE).is_file()
    entrypoints[str(PRISM_MESH_RELATIVE)] = (project_root / PRISM_MESH_RELATIVE).is_file()

    missing_meshes: list[str] = []
    asset_errors: list[str] = []
    urdf_path = project_root / ROBOT_URDF_RELATIVE
    if urdf_path.is_file():
        try:
            root = ET.parse(urdf_path).getroot()
        except (ET.ParseError, OSError) as exc:
            asset_errors.append(f"cannot read GaiaPro URDF: {exc}")
        else:
            mesh_count = 0
            for link in root.findall("./link"):
                link_name = link.attrib.get("name", "")
                for tag in ("visual", "collision"):
                    for mesh in link.findall(f"./{tag}/geometry/mesh"):
                        mesh_count += 1
                        uri = mesh.attrib.get("filename", "")
                        if not uri.startswith(ROBOT_MESH_URI_PREFIX):
                            asset_errors.append(f"unsupported GaiaPro mesh URI: {uri or '<empty>'}")
                            continue
                        relative = PurePosixPath(uri[len(ROBOT_MESH_URI_PREFIX) :])
                        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                            asset_errors.append(f"unsafe GaiaPro mesh URI: {uri}")
                            continue
                        filename = f"{link_name}_collision_cvx.obj" if tag == "collision" else str(relative)
                        path = robot_root / "meshes" / Path(*relative.parts)
                        if tag == "collision":
                            path = robot_root / "meshes" / filename
                        if not path.is_file():
                            missing_meshes.append(str(path.relative_to(project_root)))
            if mesh_count == 0:
                asset_errors.append("GaiaPro URDF contains no visual or collision mesh references")
    else:
        asset_errors.append(f"missing GaiaPro URDF: {ROBOT_URDF_RELATIVE}")

    missing_entrypoints = [name for name, available in entrypoints.items() if not available]
    ok = not (missing_entrypoints or missing_meshes or asset_errors)
    return {
        "ok": ok,
        "entrypoints": entrypoints,
        "missing_meshes": missing_meshes,
        "errors": asset_errors,
    }


def diagnose(upstream: Path, python: str, project_root: Path) -> dict[str, Any]:
    upstream = upstream.expanduser().resolve()
    project_root = project_root.resolve()
    python_info = _probe_python(python)

    checks: dict[str, dict[str, Any]] = {
        "upstream_demo": {
            "ok": (upstream / "demo.py").is_file(),
            "path": str(upstream / "demo.py"),
        },
        "lbvh_binary": {
            "ok": (upstream / "lygra/cpp/build/lbvh/lbvh.so").is_file(),
            "path": str(upstream / "lygra/cpp/build/lbvh/lbvh.so"),
        },
        "geometry_binary": {
            "ok": (upstream / "lygra/cpp/build/geometry/geometry.so").is_file(),
            "path": str(upstream / "lygra/cpp/build/geometry/geometry.so"),
        },
        "python_interpreter": {
            "ok": bool(python_info.get("ok")),
            "requested": python_info.get("requested", python),
            "executable": python_info.get("executable"),
            "error": python_info.get("error"),
        },
    }

    version = python_info.get("version")
    version_supported = bool(
        python_info.get("ok")
        and version
        and (version[0], version[1]) >= SUPPORTED_PYTHON[0]
        and (version[0], version[1]) <= SUPPORTED_PYTHON[1]
    )
    checks["python_version"] = {
        "ok": version_supported,
        "version": version,
        "supported": "3.8-3.10",
        "error": python_info.get("error"),
    }

    modules = python_info.get("modules", {})
    for module in REQUIRED_MODULES:
        available = modules.get(module)
        checks[f"module_{module}"] = {
            "ok": available is True,
            "available": available,
            "error": python_info.get("error") if available is None else None,
        }

    checks["project_assets"] = _inspect_project_assets(project_root)
    ready = all(check["ok"] for check in checks.values())
    return {
        "schema_version": 1,
        "ready": ready,
        "checks": checks,
        "gpu_binary_compatibility": {
            "status": "not_verified",
            "message": "File presence and Python version do not verify CUDA/GPU binary compatibility.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Lightning Grasp checkout")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to inspect (default: current interpreter)",
    )
    args = parser.parse_args(argv)

    report = diagnose(args.upstream, args.python, Path(__file__).resolve().parents[2])
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
