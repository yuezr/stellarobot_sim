# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""ONNX export for a ``WorldModelRunner`` checkpoint.

Two graphs, both from the same file:

``policy.onnx``
    ``obs -> actions``. The submodules are named ``obs_normalizer`` and ``mlp``
    so the graph has the same shape and the same node names as
    ``tasks/pose_reach/tooling/onnx_export_core.py`` produces for the PPO
    actor, and whatever already consumes that file can consume this one.

``world_model.onnx``
    ``(x, u, context, disturbance) -> (x1, contact)``. The startup context is an
    **explicit input** rather than a baked-in constant: it changes every episode
    (it is the domain randomisation) and every environment differs, so folding
    it into the graph would export one environment's physics. ``contact`` comes
    out as a logit vector, exactly as the module returns it -- the sigmoid is
    the caller's, and a graph that silently applies it is harder to compare
    against the PyTorch module.

Both are verified against the PyTorch module with onnxruntime before being
written, at a *non-zero* input: an all-zero batch would pass a comparison
between two graphs that both do nothing useful.

The weights are read out of the checkpoint's ``meta`` -- widths and depths come
from the run's own config, not from a constant here, so a run trained with a
different architecture exports itself rather than failing on a shape error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stella_reorientation.rl.world_model.networks import Actor, WorldModel
from stella_reorientation.rl.world_model.state import integrate

__all__ = ["export_actor", "export_world_model", "main"]

_ONNX_OPSET_VERSION = 13


class _ActorExport(nn.Module):
  """``Actor`` with the attribute names the ONNX tooling already knows."""

  def __init__(self, actor: Actor):
    super().__init__()
    self.obs_normalizer = actor.norm
    self.mlp = actor.net

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return torch.tanh(self.mlp(self.obs_normalizer(obs)))


class _WorldModelExport(nn.Module):
  """``WorldModel``, unrolled into the four input blocks it actually reads.

  ``WorldModel.forward`` takes the packed ``dynamics`` vector; the pack itself is
  a concatenation, so exporting the module as-is would ask a caller to know the
  context width. Splitting it here keeps the onnx signature stable across runs
  whose domain randomisation changed -- the context just gets wider.
  """

  def __init__(self, world: WorldModel):
    super().__init__()
    self.dynamics_layout = world.dynamics_layout
    self.obs_normalizer = world.norm
    self.delta_normalizer = world.delta_norm
    self.mlp = world.net

  def forward(
    self,
    x: torch.Tensor,
    u: torch.Tensor,
    context: torch.Tensor,
    disturbance: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    layout = self.dynamics_layout
    features = self.obs_normalizer(
      torch.cat((layout.pack(x, context, disturbance), u), -1)
    )
    delta, contact = self.mlp(features).split(
      (layout.state.delta_dim, self.contact_channels), -1
    )
    scale = self.delta_normalizer.std()
    return integrate(layout.state, x, delta * scale + self.delta_normalizer.mean), contact

  @property
  def contact_channels(self) -> int:
    """The contact head's width, read off the last layer rather than passed in."""
    return self.mlp[-1].out_features - self.dynamics_layout.state.delta_dim


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
  return torch.load(path, map_location=device, weights_only=False)


def _build(checkpoint: dict, device):
  meta = checkpoint["meta"]
  config = meta["config"]
  actor = Actor(
    meta["obs_dim"], meta["action_dim"], hidden=tuple(config["actor_hidden"])
  ).to(device)
  actor.load_state_dict(checkpoint["actor"])
  actor.eval()
  world = None
  if "world" in checkpoint:
    world = WorldModel(
      meta["dynamics"],
      control_dim=meta["action_dim"],
      contact_dim=meta["contact_dim"],
      hidden=tuple(config["wm_hidden"]),
      amp=False,
    ).to(device)
    world.load_state_dict(checkpoint["world"])
    world.eval()
  return actor, world, meta


def _export(module: nn.Module, inputs: tuple[torch.Tensor, ...], path: Path, names) -> None:
  torch.onnx.export(
    module,
    inputs,
    str(path),
    export_params=True,
    opset_version=_ONNX_OPSET_VERSION,
    input_names=names[0],
    output_names=names[1],
    dynamic_axes=names[2],
    dynamo=False,
  )
  print(f"  wrote {path}")


def _verify(path: Path, module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> float:
  """Run both and return the largest absolute difference.

  Comparing against the PyTorch module on the same inputs is the only check that
  says "the graph computes the same function". Shape inspection would pass for a
  graph that dropped a residual, and an all-zero input would pass for one that
  predicted nothing.
  """
  import onnxruntime as ort

  session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  feeds = {
    item.name: tensor.numpy()
    for item, tensor in zip(session.get_inputs(), inputs, strict=True)
  }
  got = session.run([item.name for item in session.get_outputs()], feeds)
  with torch.no_grad():
    expected = module(*inputs)
  if not isinstance(expected, tuple):
    expected = (expected,)
  worst = 0.0
  for value, reference in zip(got, expected, strict=True):
    worst = max(worst, float(np.abs(value - reference.detach().numpy()).max()))
  return worst


def export_actor(checkpoint: dict, out_dir: str | Path, filename: str = "policy.onnx") -> Path:
  actor, _, meta = _build(checkpoint, torch.device("cpu"))
  module = _ActorExport(actor).eval()
  # Non-zero: a policy whose first layer reads nothing still passes a zero input.
  dummy = torch.full((1, meta["obs_dim"]), 0.1)
  path = Path(out_dir) / filename
  _export(
    module,
    (dummy,),
    path,
    (["obs"], ["actions"], {}),
  )
  error = _verify(path, module, (dummy,))
  print(f"  obs {tuple(dummy.shape)} -> actions; max |onnx - torch| = {error:.3e}")
  if error > 1e-4:
    raise RuntimeError(f"actor export disagrees with torch by {error:.3e}")
  return path


def export_world_model(
  checkpoint: dict, out_dir: str | Path, filename: str = "world_model.onnx"
) -> Path:
  _, world, meta = _build(checkpoint, torch.device("cpu"))
  if world is None:
    raise ValueError("this checkpoint has no world model to export")
  module = _WorldModelExport(world).eval()
  layout = world.dynamics_layout
  dummy = (
    torch.full((2, layout.state.dim), 0.1),
    torch.full((2, meta["action_dim"]), 0.1),
    torch.full((2, layout.context_dim), 0.5),
    torch.full((2, layout.disturbance_dim), 0.01),
  )
  path = Path(out_dir) / filename
  # The batch axis stays dynamic here: nothing downstream consumes this graph,
  # and a fixed batch would be a restriction on a file used for inspection.
  dynamic = {name: {0: "batch"} for name in ("x", "u", "context", "disturbance", "x1", "contact")}
  _export(
    module,
    dummy,
    path,
    (
      ["x", "u", "context", "disturbance"],
      ["x1", "contact"],
      dynamic,
    ),
  )
  error = _verify(path, module, dummy)
  print(
    f"  x{tuple(dummy[0].shape)} u{tuple(dummy[1].shape)} "
    f"context{tuple(dummy[2].shape)} disturbance{tuple(dummy[3].shape)} "
    f"-> x1, contact; max |onnx - torch| = {error:.3e}"
  )
  if error > 1e-4:
    raise RuntimeError(f"world model export disagrees with torch by {error:.3e}")
  return path


def main() -> int:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("checkpoint", help="a model_*.pt written by WorldModelRunner")
  parser.add_argument("--out-dir", default=None, help="default: the checkpoint's directory")
  parser.add_argument("--actor-filename", default="policy.onnx")
  parser.add_argument("--wm-filename", default="world_model.onnx")
  parser.add_argument(
    "--skip-world-model", action="store_true", help="export the actor only"
  )
  args = parser.parse_args()

  checkpoint_path = Path(args.checkpoint)
  if not checkpoint_path.exists():
    print(f"error: no such checkpoint: {checkpoint_path}", file=sys.stderr)
    return 1
  out_dir = Path(args.out_dir) if args.out_dir else checkpoint_path.parent
  out_dir.mkdir(parents=True, exist_ok=True)

  print(f"loading {checkpoint_path}")
  checkpoint = load_checkpoint(checkpoint_path)
  print(f"iteration {checkpoint.get('iteration')}")

  print("actor:")
  export_actor(checkpoint, out_dir, args.actor_filename)
  if not args.skip_world_model:
    print("world model:")
    export_world_model(checkpoint, out_dir, args.wm_filename)
  return 0


if __name__ == "__main__":  # pragma: no cover
  raise SystemExit(main())
