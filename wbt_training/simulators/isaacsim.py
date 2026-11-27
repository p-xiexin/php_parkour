"""PHP's IsaacSim adapter; import only after the simulation app starts."""

from holosoma.simulator.isaacsim.isaacsim import IsaacSim as HolosomaIsaacSim

from wbt_training.utils.isaacsim_clock import install_physics_clock_fix


class IsaacSim(HolosomaIsaacSim):
    """Preserve the control clock and reset actuator history on teleports.

    The class name intentionally matches the simulator config's isaacsim
    name, as required by Holosoma's simulator-type validation.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        install_physics_clock_fix(self.sim)

    def set_dof_state_tensor_robots(self, env_ids=None, dof_states=None):
        super().set_dof_state_tensor_robots(env_ids, dof_states)
        # Episode and clip teleports must discard delayed actuator commands.
        # Implicit G1 actuators have a no-op reset.
        for actuator in self._robot.actuators.values():
            actuator.reset(env_ids)
            if not actuator.is_implicit_model:
                selected = slice(None) if env_ids is None else env_ids
                # A state flush can compute actuators before the next policy step.
                # Seed that step with the new pose, never the previous clip's target.
                self._robot.set_joint_position_target(
                    self._robot.data.joint_pos[selected][:, actuator.joint_indices],
                    joint_ids=actuator.joint_indices,
                    env_ids=env_ids,
                )
