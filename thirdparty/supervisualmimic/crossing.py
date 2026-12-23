"""The obstacles a reference crosses, and whether a robot crossed them too.

Where a robot ends a clip says little about a policy that is steered by
direction commands: one that crossed every obstacle and stopped a stride short
did what it was asked. PHP scores its policy by the crossing alone: a trial
succeeds when the robot traverses the obstacle and goes on beyond it without
falling. This module scores the same on clips of any number of obstacles.

A clip's boxes are not its obstacles: an obstacle can be built of several boxes,
and boxes can stand beside the path. An obstacle is a stretch of the clip over
which the reference is above boxes, together with those boxes. A robot has
crossed it once it has been above one of them and has then left them all,
``beyond`` metres past the point where the reference left, along the direction
the reference left in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch


# Standalone footprint geometry from terrain/boxes.py.
def _yaw_cos_sin(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Cosine and sine of the yaw of a z-axis rotation quaternion (wxyz)."""
  w, z = quat[..., 0], quat[..., 3]
  return w * w - z * z, 2.0 * w * z


def _to_local(points: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
  """``points`` (..., 3) in the frame of ``box`` (..., 10), broadcast together."""
  rel = points - box[..., 0:3]
  cos, sin = _yaw_cos_sin(box[..., 3:7])
  x = cos * rel[..., 0] + sin * rel[..., 1]
  y = -sin * rel[..., 0] + cos * rel[..., 1]
  return torch.stack([x, y, rel[..., 2]], dim=-1)


def footprint(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
  """Whether (B, P, K) each of ``points_xy`` (B, P, 2) lies over each of ``boxes``
  (B, K, 10), at any height. No point lies over a box below the ground, as the
  padding is."""
  points = torch.cat([points_xy, torch.zeros_like(points_xy[..., :1])], dim=-1)
  local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
  inside = (local[..., :2].abs() <= 0.5 * boxes[:, None, :, 7:9]).all(dim=-1)
  return inside & (_top(boxes) > 0.0)[:, None, :]


def _top(boxes: torch.Tensor) -> torch.Tensor:
  """Height (..., K) of the top face of ``boxes`` (..., K, 10)."""
  return boxes[..., 2] + 0.5 * boxes[..., 9]


@dataclass(frozen=True)
class CrossingCfg:
  gap: float = 0.5
  """Seconds the reference can be off the boxes without leaving its obstacle."""
  beyond: float = 0.5
  """Metres past the reference's point of leaving that a robot has to get."""


class Obstacles(NamedTuple):
  """The obstacles of a batch of clips, padded to the most that one of them has
  (M, which can be 0). Frames count from the start of the clip's path."""

  exists: torch.Tensor
  """(B, M) bool; the other entries of a padding row mean nothing."""
  first: torch.Tensor
  """(B, M) frame at which the reference comes above the obstacle."""
  last: torch.Tensor
  """(B, M) last frame at which it is above it."""
  boxes: torch.Tensor
  """(B, M, K) bool: which of the clip's boxes make it up."""
  exit_point: torch.Tensor
  """(B, M, 2) where the reference is, along the ground, once it has left."""
  exit_heading: torch.Tensor
  """(B, M, 2) unit vector along which it leaves."""


def find_obstacles(
  path: torch.Tensor, lengths: torch.Tensor, boxes: torch.Tensor, gap: int
) -> Obstacles:
  """The obstacles on the reference paths ``path`` (B, T, 2), of which clip
  ``b`` has ``lengths[b]`` frames, over ``boxes`` (B, K, 10). The reference
  stays on an obstacle while it is off the boxes for at most ``gap`` frames."""
  num_clips, num_frames = path.shape[:2]
  frames = torch.arange(num_frames, device=path.device)
  above = footprint(path, boxes) & (frames < lengths[:, None])[..., None]
  spans: list[list[tuple[int, int]]] = []
  for clip_above in above.any(dim=-1).cpu():
    on = clip_above.nonzero().flatten()
    cuts = ((on[1:] - on[:-1]) > gap + 1).nonzero().flatten() + 1
    groups = torch.tensor_split(on, cuts.tolist()) if on.numel() > 0 else ()
    spans.append([(int(group[0]), int(group[-1])) for group in groups])

  most = max(len(clip_spans) for clip_spans in spans)
  shape = (num_clips, most)
  obstacles = Obstacles(
    exists=torch.zeros(shape, dtype=torch.bool, device=path.device),
    first=torch.zeros(shape, dtype=torch.long, device=path.device),
    last=torch.zeros(shape, dtype=torch.long, device=path.device),
    boxes=torch.zeros(*shape, boxes.shape[1], dtype=torch.bool, device=path.device),
    exit_point=torch.zeros(*shape, 2, device=path.device),
    exit_heading=torch.zeros(*shape, 2, device=path.device),
  )
  half = max(gap // 2, 1)
  for clip, clip_spans in enumerate(spans):
    final = int(lengths[clip]) - 1
    for slot, (first, last) in enumerate(clip_spans):
      after = min(last + 1, final)
      heading = path[clip, min(after + half, final)] - path[clip, max(after - half, 0)]
      if heading.norm() < 1e-3:
        # The reference stops as it leaves: take the way it came across.
        heading = path[clip, after] - path[clip, first]
      obstacles.exists[clip, slot] = True
      obstacles.first[clip, slot] = first
      obstacles.last[clip, slot] = last
      obstacles.boxes[clip, slot] = above[clip, first : last + 1].any(dim=0)
      obstacles.exit_point[clip, slot] = path[clip, after]
      obstacles.exit_heading[clip, slot] = heading / heading.norm().clamp(min=1e-6)
  return obstacles


class Crossings:
  """Which of its clip's ``obstacles`` each robot of a batch has crossed, over
  the clips' ``boxes`` (B, K, 10)."""

  def __init__(self, obstacles: Obstacles, boxes: torch.Tensor, beyond: float) -> None:
    self._obstacles = obstacles
    self._boxes = boxes
    self._beyond = beyond
    self._entered = torch.zeros_like(obstacles.exists)
    self._crossed = torch.zeros_like(obstacles.exists)

  def update(self, robot_xy: torch.Tensor, active: torch.Tensor) -> None:
    """Record where the ``active`` (B,) robots are, ``robot_xy`` (B, 2) along the
    ground in the frame of their boxes."""
    obstacles = self._obstacles
    above = footprint(robot_xy[:, None], self._boxes)[:, 0]
    on = (above[:, None, :] & obstacles.boxes).any(dim=-1)
    past = robot_xy[:, None] - obstacles.exit_point
    past = (past * obstacles.exit_heading).sum(dim=-1) >= self._beyond
    live = active[:, None] & obstacles.exists
    self._entered |= live & on
    self._crossed |= live & self._entered & ~on & past

  @property
  def count(self) -> torch.Tensor:
    """How many obstacles (B,) each clip has."""
    return self._obstacles.exists.sum(dim=-1)

  @property
  def crossed(self) -> torch.Tensor:
    """How many of them (B,) each robot has crossed."""
    return self._crossed.sum(dim=-1)

  @property
  def crossed_mask(self) -> torch.Tensor:
    """Which of them (B,) each robot has crossed, as the bits of an integer: bit
    ``m`` is the ``m``-th obstacle along the clip."""
    bits = 2 ** torch.arange(self._crossed.shape[1], device=self._crossed.device)
    return (self._crossed.long() * bits).sum(dim=-1)
