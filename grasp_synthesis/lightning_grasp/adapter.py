"""GaiaPro asset and frame contract for the upstream Lightning Grasp demo.

This module does not import Lightning Grasp; the upstream project is kept separate.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = REPO_ROOT / "src/stella_reorientation/assets/robots/Gaiapro_Right"
URDF = ASSET_ROOT / "urdf/Gaiapro_Right.urdf"
PRISM_OBJECT = (
    REPO_ROOT
    / "src/stella_reorientation/assets/objects/inhand_object/meshes/hexagonal_prism_40x50.obj"
)
#: Upstream takes a single object mesh *file*. The hammer has none: its geometry is
#: built at import from ``hammer_cfg.HAMMER_STL`` (``画个锤子 v2.stl`` since
#: 2026-10-14, ``plastic_hammer.stl`` before it) and baked into an
#: MjSpec, so resolve_object writes the OBJ out of that same spec rather than
#: shipping a second copy that could drift away from it. The OBJ keeps its
#: ``plastic_hammer.obj`` name across object swaps: it is a scratch file under
#: ``.tmp/objects/``, and the sidecar -- not the name -- is what records which STL
#: it was baked from.
OBJECT_CHOICES = ("hammer", "prism")
_RUN_SCRIPT = Path(__file__).resolve().parent / "run.py"
_PREPARE_HINT = (
    "Run the asset preparation in the project environment: building the hammer OBJ\n"
    "goes through the MuJoCo spec layer, which the upstream interpreter does not have.\n"
    "Use the SAME --output directory:\n"
    f"\n  PYTHONPATH={REPO_ROOT / 'src'} ./.pixi/envs/deploy/bin/python {_RUN_SCRIPT} \\\n"
    "      --upstream <lightning-grasp checkout> --object hammer \\\n"
    "      --output <the --output you are about to use> --prepare-only\n"
    "\n  expected object mesh: {object_mesh}"
)
JOINT_NAMES = tuple(
    f"right_{finger}_joint_{index}"
    for finger in ("thumb", "index", "middle", "ring", "little")
    for index in (range(1, 6) if finger == "thumb" else range(1, 5))
)
FINGERTIP_LINKS = tuple(
    f"right_{finger}_link_{index}"
    for finger, index in (
        ("thumb", 5),
        ("index", 4),
        ("middle", 4),
        ("ring", 4),
        ("little", 4),
    )
)
BASE_LINK = "right_base_link"
# Keep this contract explicit so a deliberately disabled link in a future
# MuJoCo variant must be reflected in the upstream collision decomposition.
# The current model has a physical collision geom on every link.
DISABLED_COLLISION_LINKS: frozenset[str] = frozenset()
MJCF = ASSET_ROOT / "gaiapro_right.xml"
# The MuJoCo model wraps the palm in a body named right_palm_link, while the URDF
# names the same physical link right_base_link. Upstream resolves white-list names
# with link_names.index(name) against the URDF, so only the URDF spelling works.
_MJCF_TO_URDF_LINK = {"right_palm_link": "right_base_link"}

# Contact-surface directions, measured from the collision meshes the URDF now
# points at (the same *_collision_cvx.obj MuJoCo simulates).
#
# The palm's grasping face is +x in the base link frame: driving every finger
# through its flexion range sweeps the fingertips toward +x and slightly -z, and
# the palm's +x face is what they close onto. The canonical box sits in front of
# that face, which is consistent.
PALM_CONTACT_NORMAL = np.array([1.0, 0.0, 0.0])

# Each fingertip's pad faces local +x -- the direction its surface travels when
# its joint flexes. The back is the opposite. Flexion sign is read per joint from
# the URDF limits: right_middle_joint_4 is wound the other way from its siblings
# (range [0, +1.57] where they are [-1.57, 0]), so driving every joint with the
# same +delta measures hyperextension on that one finger and mirrors its normal.
FINGERTIP_PAD_NORMALS = {
    "right_thumb_link_5": np.array([0.9915, 0.0, 0.1298]),
    "right_index_link_4": np.array([0.9862, 0.0, 0.1656]),
    "right_middle_link_4": np.array([0.9862, 0.0, 0.1656]),
    "right_ring_link_4": np.array([0.9862, 0.0, 0.1656]),
    "right_little_link_4": np.array([0.9864, 0.0, 0.1646]),
}


def self_collision_whitelist_pairs(urdf: Path = URDF, mjcf: Path = MJCF) -> tuple[tuple[str, str], ...]:
    """MuJoCo's <contact><exclude> pairs, translated to URDF link names.

    Upstream skips self-collision checks for the pairs returned here. Its default
    is an empty list, so without this the mask disagrees with the physics MuJoCo
    actually simulates: MuJoCo declares eleven palm-to-finger exclusions, and the
    six that touch a second (or thumb third) phalanx are not adjacent links, so
    upstream's own adjacency filter does not cover them. A curled grasp brings
    exactly those phalanges near the palm, so the disagreement reads as a
    self-collision that the real model never has.
    """
    links = {link.attrib["name"] for link in ET.parse(urdf).getroot().findall("./link")}
    root = ET.parse(mjcf).getroot()
    pairs: list[tuple[str, str]] = []
    for exclude in root.findall("./contact/exclude"):
        first, second = exclude.attrib["body1"], exclude.attrib["body2"]
        first = _MJCF_TO_URDF_LINK.get(first, first)
        second = _MJCF_TO_URDF_LINK.get(second, second)
        if first not in links or second not in links:
            continue
        pairs.append((first, second))
    return tuple(pairs)


def sanitize_decomposed_collision_bodies(
    mesh_data: dict,
    link_names: list[str] | tuple[str, ...],
    disabled_links: set[str] | frozenset[str] = DISABLED_COLLISION_LINKS,
) -> dict:
    """Remove upstream placeholder bodies for links without collision meshes.

    ``lygra.mesh.get_urdf_mesh_decomposed`` records one body id for every
    object returned by ``RobotMesh``.  For a link with no collision geometry,
    the upstream code can still append an empty placeholder mesh.  The body
    id is then visible to the self-collision pair builder even though the
    corresponding GaiaPro MJCF link has no collision geom.

    Keep the mesh arrays untouched and only clear the link-to-body mapping for
    explicitly disabled links.  This preserves the upstream indexing contract
    while preventing empty placeholders from becoming collision pairs.
    """
    required = {"vi", "link_body_id"}
    missing = required.difference(mesh_data)
    if missing:
        raise ValueError(f"decomposed mesh data missing keys: {sorted(missing)}")
    if len(link_names) == 0:
        raise ValueError("link_names must not be empty")

    vertex_index = np.asarray(mesh_data["vi"])
    if vertex_index.ndim != 1 or len(vertex_index) < 1:
        raise ValueError("decomposed mesh data vi must be a 1-D index array")
    body_count = len(vertex_index) - 1
    body_map = mesh_data["link_body_id"]
    sanitized = dict(mesh_data)
    sanitized["link_body_id"] = {key: list(value) for key, value in body_map.items()}

    for link_name in disabled_links:
        if link_name not in link_names:
            raise ValueError(f"disabled collision link missing from upstream tree: {link_name}")
        link_id = link_names.index(link_name)
        body_ids = sanitized["link_body_id"].get(link_id, [])
        for body_id in body_ids:
            if not isinstance(body_id, (int, np.integer)) or not 0 <= int(body_id) < body_count:
                raise ValueError(f"invalid body id {body_id!r} for disabled link {link_name}")
            start, end = vertex_index[int(body_id):int(body_id) + 2]
            if int(end) != int(start):
                raise ValueError(
                    f"disabled link {link_name} has non-empty collision body {body_id}"
                )
        sanitized["link_body_id"][link_id] = []
    return sanitized


def prepare_urdf(destination: Path) -> Path:
    """Resolve package meshes and use the same convex collision files as MuJoCo.

    Absolute paths are generated *at runtime*, never saved in tracked source.
    """
    root = ET.parse(URDF)
    links = {link.attrib["name"] for link in root.findall("./link")}
    joints = [joint.attrib["name"] for joint in root.findall("./joint") if joint.attrib.get("type") != "fixed"]
    if set(joints) != set(JOINT_NAMES) or len(joints) != len(JOINT_NAMES):
        raise ValueError("GaiaPro URDF joint set differs from the 21-joint contract")
    if not set(FINGERTIP_LINKS + (BASE_LINK,)).issubset(links):
        raise ValueError("GaiaPro contact links missing from URDF")
    if set(FINGERTIP_PAD_NORMALS) != set(FINGERTIP_LINKS):
        raise ValueError("contact-field pad normals must cover exactly the fingertip links")

    prefix = "package://Gaiapro_Right/meshes/"
    for link in root.findall("./link"):
        if link.attrib["name"] in DISABLED_COLLISION_LINKS:
            for collision in link.findall("collision"):
                link.remove(collision)
        for tag in ("visual", "collision"):
            for mesh in link.findall(f"./{tag}/geometry/mesh"):
                name = mesh.attrib["filename"]
                if not name.startswith(prefix):
                    raise ValueError(f"Unsupported mesh URI: {name}")
                if tag == "collision":
                    # The MuJoCo robot uses these convex meshes for physical contacts.
                    filename = f"{link.attrib['name']}_collision_cvx.obj"
                else:
                    filename = name.removeprefix(prefix)
                path = ASSET_ROOT / "meshes" / filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                mesh.attrib["filename"] = str(path.resolve())
    destination.parent.mkdir(parents=True, exist_ok=True)
    root.write(destination, encoding="utf-8", xml_declaration=True)
    return destination


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepared_object_sidecar(mesh: Path) -> Path:
    return mesh.with_name(mesh.name + ".source.json")


def export_hammer_object_mesh(destination: Path) -> Path:
    """Write the hammer's baked visual mesh as the OBJ the upstream search loads.

    The vertices come from the same MjSpec the training scene builds
    (``get_hammer_cfg``), so the frame upstream reports object poses in is exactly
    the frame the 32-column cache stores them in: metres, origin at the shared
    bbox centre. Handing upstream the authored STL instead would express every
    pose in a different frame -- millimetres, origin at the butt -- and nothing
    downstream would notice.

    Written on every run rather than shipped as an asset: the mesh depends on
    ``HAMMER_HANDLE_CROSS_SCALE``, and a checked-in copy would go stale silently.
    A sidecar records the hashes of this file and of every input it was baked
    from, so ``verify_prepared_object_mesh`` can tell a current file from one
    whose asset was edited since -- which is the one way this pair of commands
    can go wrong quietly.
    """
    # Imported here: the assets package reaches into mujoco's spec layer, which
    # only exists in the project environment. That import is the reason this runs
    # under --prepare-only and not on the search itself -- the upstream
    # interpreter has no mujoco.
    try:
        from stella_reorientation.assets.objects.inhand_object import hammer_cfg
    except ModuleNotFoundError as exc:
        # Almost always "no module named mujoco" from running this command under
        # the upstream interpreter by mistake.
        raise RuntimeError(
            _PREPARE_HINT.format(object_mesh=destination)
        ) from exc

    spec = hammer_cfg.get_hammer_cfg().spec_fn()
    mesh = spec.mesh("hammer_visual")
    vertices = np.asarray(mesh.uservert, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(mesh.userface, dtype=np.int64).reshape(-1, 3)
    if vertices.size == 0 or faces.size == 0:
        raise ValueError("hammer_visual is empty")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("hammer_visual has out-of-range face indices")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        stream.write("# Plastic hammer, metres, origin at the shared bbox centre.\n")
        stream.write("# Generated from hammer_cfg.get_hammer_cfg(); do not edit.\n")
        for x, y, z in vertices:
            # repr() is the shortest round-tripping form: the spec stores these as
            # float32, so a fixed number of decimals would truncate on the way back
            # and the file would no longer hash equal to the mesh it came from.
            # float() first: repr() of a numpy scalar carries its dtype wrapper.
            stream.write(f"v {float(x)!r} {float(y)!r} {float(z)!r}\n")
        for a, b, c in faces:
            # MjSpec face indices are 0-based; OBJ's are 1-based.
            stream.write(f"f {a + 1} {b + 1} {c + 1}\n")

    # Hash the inputs, not the constants: HAMMER_HANDLE_CROSS_SCALE lives inside
    # hammer_cfg, so hashing the module covers every knob that reshapes the mesh,
    # and the STL covers the geometry underneath it. Recording paths lets the
    # verifier re-check them without importing (and so without mujoco).
    sources = [
        Path(hammer_cfg.__file__).resolve(),
        Path(hammer_cfg.HAMMER_STL).resolve(),
    ]
    _prepared_object_sidecar(destination).write_text(
        json.dumps(
            {
                "object_id": "hammer",
                "mesh": destination.name,
                "mesh_sha256": _sha256_file(destination),
                "sources": [
                    {"path": str(path), "sha256": _sha256_file(path)} for path in sources
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def verify_prepared_object_mesh(mesh: Path) -> None:
    """Fail loudly unless ``mesh`` is the OBJ ``export_hammer_object_mesh`` wrote.

    The upstream search runs under an interpreter without mujoco, so it can only
    read the prepared file -- it cannot rebuild it to compare. This checks what is
    checkable from the bytes: the mesh still hashes to what the export recorded,
    and none of the assets it was baked from have changed since. A stale object
    here is silent by construction (upstream reports poses in whatever frame the
    mesh it loaded defines), so it has to be refused rather than warned about.
    """
    sidecar = _prepared_object_sidecar(mesh)
    if not mesh.is_file() or not sidecar.is_file():
        raise RuntimeError(_PREPARE_HINT.format(object_mesh=mesh))
    try:
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        recorded_mesh_sha = recorded["mesh_sha256"]
        recorded_sources = recorded["sources"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"Prepared object sidecar is unreadable: {sidecar}\n" + _PREPARE_HINT.format(object_mesh=mesh)
        ) from exc

    if _sha256_file(mesh) != recorded_mesh_sha:
        raise RuntimeError(
            f"Prepared object mesh {mesh} does not match its sidecar (edited since export).\n"
            + _PREPARE_HINT.format(object_mesh=mesh)
        )
    for source in recorded_sources:
        path = Path(source["path"])
        if not path.is_file() or _sha256_file(path) != source["sha256"]:
            raise RuntimeError(
                f"The hammer asset changed after the object mesh was prepared: {path}\n"
                "Grasps searched against the old geometry would be exported in the old frame.\n"
                + _PREPARE_HINT.format(object_mesh=mesh)
            )


def resolve_object(name: str, destination_dir: Path, *, write_missing: bool) -> tuple[Path, str]:
    """Return the mesh path upstream should search against, and its object id.

    The id is written into every exported candidate, so it has to name the object
    whose mesh frame the poses are expressed in.

    ``write_missing`` is true only under ``--prepare-only``. The search itself runs
    under the upstream interpreter, so it can read the prepared hammer but not
    rebuild it; it verifies the file instead of trusting it.
    """
    if name == "prism":
        return PRISM_OBJECT, "hexagonal_prism_40x50"
    if name == "hammer":
        mesh = destination_dir / "plastic_hammer.obj"
        if write_missing:
            return export_hammer_object_mesh(mesh), "hammer"
        verify_prepared_object_mesh(mesh)
        return mesh, "hammer"
    raise ValueError(f"unknown object {name!r}; expected one of {OBJECT_CHOICES}")


def make_robot_interface(base_class: type, urdf: Path) -> type:
    """Build an upstream RobotInterface without importing or vendoring it here."""

    class GaiaPro(base_class):
        def get_default_urdf_path(self):
            return str(urdf)

        def get_white_list_pairs(self):
            return [list(pair) for pair in self_collision_whitelist_pairs(urdf)]

        def get_canonical_space(self):
            # Provisional base-frame workspace; must be checked against contact-field FK.
            return (
                np.array([0.055, -0.025, 0.065], dtype=np.float32),
                np.array([0.100, 0.025, 0.140], dtype=np.float32),
            )

        def get_contact_field_config(self):
            # All four upstream reference hands (shadow, leap, allegro, dclaw)
            # register the palm as a static contact surface and disable the
            # back-facing normals on their movable links. Leaving either out is
            # not a neutral choice: ContactField.sample_static_contact_geometry
            # returns None when no static patch exists, which silently skips the
            # whole n_static = n * use_static_prob half of sample_object_pose_kernel.
            # With fingertips as the only contract surface the search can never
            # seat the object against the palm, so it has to over-curl the fingers
            # to close -- exactly the postures the self-collision filter rejects.
            return {
                "type": "v1",
                "movable_link": {
                    link: {"disabled_normal": [(-pad, np.pi / 2)]}
                    for link, pad in FINGERTIP_PAD_NORMALS.items()
                },
                "static_link": {
                    BASE_LINK: {"allowed_normal": [(PALM_CONTACT_NORMAL[None, :], np.pi / 4)]}
                },
            }

        def get_active_joints(self):
            return list(JOINT_NAMES)

        def get_base_link(self):
            return BASE_LINK

        def get_static_links(self):
            return [BASE_LINK]

        def get_mesh_scale(self):
            return 1.0

    return GaiaPro


def export_geometric_candidates(
    result: dict, world_from_base: np.ndarray, output: Path, object_id: str
) -> int:
    """Export paired post-filter contacts and poses; never a scanner/cache input."""
    q = np.asarray(result["q"], dtype=np.float64)
    poses = np.asarray(result["object_pose"], dtype=np.float64)
    transform = np.asarray(world_from_base, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != len(JOINT_NAMES):
        raise ValueError(f"Expected q shape (N, 21); got {q.shape}")
    if poses.shape != (len(q), 4, 4):
        raise ValueError(f"Expected object poses shape ({len(q)}, 4, 4); got {poses.shape}")
    if transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError("world_from_base must be a homogeneous 4x4 transform")
    if not np.isfinite(q).all() or not np.isfinite(poses).all() or not np.isfinite(transform).all():
        raise ValueError("Non-finite grasp output")
    contacts = {}
    link_ids = result.get("contact_link_id")
    if link_ids is None:
        raise ValueError("Missing contact_link_id")
    link_ids = np.asarray(link_ids)
    if (
        link_ids.ndim != 2
        or link_ids.shape[0] != len(q)
        or link_ids.shape[1] < 1
        or not np.issubdtype(link_ids.dtype, np.integer)
        or (link_ids < 0).any()
    ):
        raise ValueError("contact_link_id must be nonnegative integers with shape (N, K)")
    link_names = result.get("link_names")
    if not isinstance(link_names, (tuple, list)) or not link_names or not all(isinstance(name, str) for name in link_names):
        raise ValueError("Missing or invalid upstream link_names")
    if len(set(link_names)) != len(link_names) or BASE_LINK not in link_names:
        raise ValueError("upstream link_names must be unique and include the GaiaPro base")
    if link_ids.size and link_ids.max() >= len(link_names):
        raise ValueError("contact_link_id outside upstream link_names")
    if any(link_names[int(index)] not in FINGERTIP_LINKS for index in link_ids.flat):
        raise ValueError("contact_link_id is not an enabled fingertip")
    for key in ("target_pos", "target_normal", "contact_pos", "contact_normal"):
        if key not in result:
            raise ValueError(f"Missing {key}")
        values = np.asarray(result[key], dtype=np.float64)
        if values.shape != (*link_ids.shape, 3) or not np.isfinite(values).all():
            raise ValueError(f"{key} must be finite with shape (N, K, 3)")
        contacts[key] = values
    rows = []
    for index, angles in enumerate(q):
        pose = poses[index]
        world_pose = transform @ pose
        rotation = Rotation.from_matrix(world_pose[:3, :3]).as_quat()  # xyzw
        base_rotation = Rotation.from_matrix(pose[:3, :3]).as_quat()  # xyzw
        rows.append(
            {
                "stage": "geometric_candidate_only",
                "object_id": object_id,
                "joint_names": list(JOINT_NAMES),
                "q_rad": angles.tolist(),
                # Both frames, because the two consumers want different ones and
                # the conversion is not something a reader can check: the training
                # cache and the importer beside it speak
                # object_local_to_hand_base_frame, while a world pose is what the
                # search itself produced. Writing only the world pose would make
                # every downstream step reconstruct ``inv(world_from_base) @ p``
                # from a transform it has to be trusted to have picked correctly.
                "object_pos_base_m": pose[:3, 3].tolist(),
                "object_quat_base_wxyz": base_rotation[[3, 0, 1, 2]].tolist(),
                "object_pos_m": world_pose[:3, 3].tolist(),
                "object_quat_wxyz": rotation[[3, 0, 1, 2]].tolist(),
                "source": "lightning_grasp_contact_field",
                # Target points are on the object, expressed in the upstream hand base.
                # Refined hand contacts are expressed in their respective link frames.
                "contact_target_pos_base_m": contacts["target_pos"][index].tolist(),
                "contact_target_normal_base": contacts["target_normal"][index].tolist(),
                "contact_pos_link_m": contacts["contact_pos"][index].tolist(),
                "contact_normal_link": contacts["contact_normal"][index].tolist(),
                # Upstream tree indices are not stable robot link names or MuJoCo IDs.
                "contact_link_id_upstream": link_ids[index].tolist(),
                "contact_link_names": [link_names[int(link_id)] for link_id in link_ids[index]],
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return len(rows)
