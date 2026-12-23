"""Give a robot its direction commands the way a person steering it would.

A clip's commands are a recording: so long forward, so long turning left. A
robot that follows them by the clock turns where the clock says, which is the
wrong place as soon as it is a little slow or a little off, and from there it
can run past the next obstacle. PHP's policy is not scored that way. Its
commands come from a person who looks at where the robot is.

``Commander`` stands in for that person. The clip's reference path is its route.
It keeps the point of the route the robot has reached and gives the command the
clip has at that point. On a straight leg, while the robot is off the route or
heading away from it, it gives the command of the same gait that turns back.
Near an obstacle it leaves the clip's command alone: the body turns over a climb
in ways that are no error. It reads the route and where the robot is, and gives
one of PHP's commands: the policy is given no more than before.

On a straight leg the point is where the robot is along the route. Through a
turn it is where the robot's heading is: the turn is given until the robot has
come round as far as the reference had, however far it has got. A point that
waited for a robot to reach a place would keep one that is inside a tight turn
turning for good. Where the reference stands or climbs, neither says anything,
and the point moves on with time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .crossing import Obstacles

# Direction table from terrain/command.py, independent of mjlab.
DIRECTION_TURN_RATE = (0, 0, 45, 90, -45, -90, 0, 45, 90, -45, -90, 0, 0, 0, 0)
DIRECTION_LEFT_OF = (0, 2, 3, 3, 1, 4, 7, 8, 8, 6, 9, 11, 12, 13, 14)
DIRECTION_RIGHT_OF = (0, 4, 1, 2, 5, 5, 9, 6, 7, 10, 10, 11, 12, 13, 14)

_STAND, _WALK, _RUN = 0, 1, 6
"""The commands that stand, walk straight on and run straight on."""


@dataclass(frozen=True)
class CommanderCfg:
  enabled: bool = False
  window: float = 0.5
  """Seconds of route ahead of the robot's point on it in which the nearest
  point is looked for. The reference sways and steps back by a few frames,
  mostly as it lands, and the point has to get past those."""
  reach: int = 2
  """Frames by which the point can advance in one control step: a robot is at
  most this many times as fast as its reference."""
  slow: float = 0.25
  """Ground speed of the reference in m/s under which it is going nowhere, as
  when it stands or climbs. There the robot's point advances with time."""
  moving: float = 0.5
  """Speed it has to reach to be going somewhere again: after a landing it
  shuffles on the spot a little faster than ``slow``."""
  stride: float = 0.2
  """Seconds either side of a frame over which the route's direction and speed
  are taken."""
  turned: float = math.radians(10.0)
  """Radians short of the reference's heading at which a robot has come round
  far enough for its point to move on through a turn."""
  gain: float = 1.0
  """Speed in m/s at which the robot is sent back to the route, per metre off
  it."""
  approach: float = math.radians(30.0)
  """Largest angle to the route at which it is sent back."""
  engage: float = math.radians(15.0)
  """Heading error in radians from which a straight command is swapped for a
  turn. A stride swings the heading by up to some 10 degrees."""
  release: float = math.radians(5.0)
  """Error below which the clip's command is given as it is."""
  smooth: float = 0.2
  """Seconds over which the heading error is averaged."""
  lead: float = 0.75
  """Metres of route before an obstacle over which the clip's command is given
  as it is."""
  trail: float = 0.75
  """The same after an obstacle."""
  time_limit: float = 1.5
  """Times its clip's length that a robot has to finish its route."""


def _settles(low: torch.Tensor, below: torch.Tensor) -> torch.Tensor:
  """The frames (B, T) of every stretch that stays ``below`` (B, T) and holds a
  ``low`` (B, T) frame: ``low`` with hysteresis, in both directions of time."""

  def after(low: torch.Tensor, below: torch.Tensor) -> torch.Tensor:
    frames = torch.arange(low.shape[1], device=low.device).expand_as(low)
    never = torch.full_like(frames, -1)
    last_low = torch.where(low, frames, never).cummax(dim=1).values
    last_break = torch.where(below, never, frames).cummax(dim=1).values
    return below & (last_low > last_break)

  return after(low, below) | after(low.flip(1), below.flip(1)).flip(1)


class Commander:
  """The commands of ``cfg``'s commander for a batch of robots stepped every
  ``step_dt`` seconds."""

  def __init__(self, cfg: CommanderCfg, step_dt: float, device: str) -> None:
    self.cfg = cfg
    self._step_dt = step_dt
    self._turn_sign = torch.tensor(DIRECTION_TURN_RATE, device=device).sign()
    self._left_of = torch.tensor(DIRECTION_LEFT_OF, device=device)
    self._right_of = torch.tensor(DIRECTION_RIGHT_OF, device=device)
    self._window = torch.arange(round(cfg.window / step_dt) + 1, device=device)

  def reset(
    self,
    path: torch.Tensor,
    heading: torch.Tensor,
    commands: torch.Tensor,
    lengths: torch.Tensor,
    obstacles: Obstacles,
  ) -> None:
    """Put every robot at the start of its route: the reference's path ``path``
    (B, T, 2) and ``heading`` (B, T) in radians, with the command ``commands``
    (B, T) of every frame, of which route ``b`` has ``lengths[b]`` frames, and
    the ``obstacles`` on it."""
    cfg = self.cfg
    num_routes, num_frames = commands.shape
    frames = torch.arange(num_frames, device=path.device).expand(num_routes, -1)
    self.last = lengths - 1
    self._path = path
    self._heading = heading
    self._commands = commands
    self._rows = torch.arange(num_routes, device=path.device)

    # The direction and speed of travel around each frame.
    stride = max(round(cfg.stride / self._step_dt), 1)
    ahead = torch.minimum(frames + stride, self.last[:, None])
    behind = (frames - stride).clamp(min=0)
    travel = self._at(path, ahead) - self._at(path, behind)
    seconds = (ahead - behind).clamp(min=1) * self._step_dt
    self._speed = travel.norm(dim=-1) / seconds
    self._tangent = torch.atan2(travel[..., 1], travel[..., 0])
    self._timed = _settles(self._speed < cfg.slow, self._speed < cfg.moving)
    self._timed |= commands == _STAND
    # Which way a frame turns: 1 to the left, -1 to the right, 0 where the
    # heading does not say how far the robot has got.
    self._turn = self._turn_sign[commands] * ~self._timed

    step = (path[:, 1:] - path[:, :-1]).norm(dim=-1)
    travelled = torch.cat([torch.zeros_like(step[:, :1]), step.cumsum(dim=1)], dim=1)
    near = torch.zeros_like(self._timed)
    for slot in range(obstacles.exists.shape[1]):
      first = travelled.gather(1, obstacles.first[:, slot : slot + 1])
      last = travelled.gather(1, obstacles.last[:, slot : slot + 1])
      within = (travelled >= first - cfg.lead) & (travelled <= last + cfg.trail)
      near |= obstacles.exists[:, slot : slot + 1] & within
    straight = (commands == _WALK) | (commands == _RUN)
    self._steers = straight & ~self._timed & ~near

    self.frame = torch.zeros_like(lengths)
    self._error = torch.zeros(num_routes, device=path.device)
    self._swap = torch.zeros_like(lengths)

  @staticmethod
  def _at(table: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """Rows (B, N, ...) of ``table`` (B, T, ...) at ``frames`` (B, N)."""
    rows = torch.arange(table.shape[0], device=table.device)[:, None]
    return table[rows, frames]

  def __call__(
    self, robot_xy: torch.Tensor, yaw: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """For robots at ``robot_xy`` (B, 2) in the frame of their routes, heading
    ``yaw`` (B,) radians: the frame (B,) of the route each has reached and the
    index (B,) of the command to give it."""
    cfg, rows = self.cfg, self._rows

    # Towards the nearest point of the route ahead; where the reference is going
    # nowhere, position says nothing and the point moves on with time.
    here = self.frame
    ahead = torch.minimum(here[:, None] + self._window, self.last[:, None])
    offset = self._at(self._path, ahead) - robot_xy[:, None]
    nearest = ahead[rows, offset.norm(dim=-1).argmin(dim=-1)]
    nearest = torch.minimum(nearest, here + cfg.reach)
    onward = torch.maximum(nearest, here + self._timed[rows, here])
    # Through a turn the point waits for the robot to come round, and for no
    # more than that.
    turn = self._turn[rows, here]
    short = self._heading[rows, here] - yaw
    short = turn * torch.atan2(short.sin(), short.cos())
    through = torch.where(short > cfg.turned, here, torch.maximum(nearest, here + 1))
    frame = torch.where(turn != 0, through, onward).clamp(max=self.last)
    self.frame = frame

    # Head as the reference does, turned towards the route by how far the robot
    # is off it.
    tangent = self._tangent[rows, frame]
    offset = robot_xy - self._path[rows, frame]
    left = tangent.cos() * offset[:, 1] - tangent.sin() * offset[:, 0]
    speed = self._speed[rows, frame].clamp(min=cfg.slow)
    back = torch.atan(cfg.gain * left / speed).clamp(-cfg.approach, cfg.approach)
    # Positive when the robot has to turn further left.
    error = self._heading[rows, frame] - back - yaw
    error = torch.atan2(error.sin(), error.cos())
    steers = self._steers[rows, frame]
    blend = 1.0 if cfg.smooth <= 0.0 else min(self._step_dt / cfg.smooth, 1.0)
    error = self._error + blend * (error - self._error)
    self._error = error = torch.where(steers, error, torch.zeros_like(error))

    swap = self._swap
    swap = torch.where(error > cfg.engage, torch.ones_like(swap), swap)
    swap = torch.where(error < -cfg.engage, -torch.ones_like(swap), swap)
    swap = torch.where(swap * error < cfg.release, torch.zeros_like(swap), swap)
    self._swap = swap = torch.where(steers, swap, torch.zeros_like(swap))

    command = self._commands[rows, frame]
    held = torch.where(swap > 0, self._left_of[command], command)
    held = torch.where(swap < 0, self._right_of[command], held)
    return frame, held
