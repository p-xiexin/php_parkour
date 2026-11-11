from types import SimpleNamespace as NS

import torch

from wbt_training.supermimic.replay import valid_sequence_starts, heldout_masks
from wbt_training.supermimic.world_model import vector_quat, quat_mul, state_delta, integrate, WorldModel


def test_sequences_never_cross_reset_clip_frame_or_layout():
    frame = torch.arange(8)[:, None].repeat(1, 5)
    episode = torch.zeros_like(frame)
    clip = torch.zeros_like(frame)
    terrain = torch.zeros_like(frame)
    done = torch.zeros_like(frame, dtype=torch.bool)
    episode[3:, 0] = 1
    clip[3:, 1] = 1
    frame[3:, 2] += 10
    terrain[3:, 3] = 1
    done[2, 4] = True
    starts = valid_sequence_starts(episode, clip, frame, terrain, done, 4)
    assert not (starts[:, 0] < 3).any()
    assert (starts[:, 0] == 3).sum() == 5
    # Ending on a terminal transition is valid; continuing through it is not.
    assert len(valid_sequence_starts(episode, clip, frame, terrain, done, 1)) == 40


def test_validation_never_shares_clip_or_layout_with_training():
    clip, terrain = torch.meshgrid(torch.arange(10), torch.arange(10), indexing="ij")
    train, val = heldout_masks(clip, terrain)
    assert not set(clip[train].tolist()) & set(clip[val].tolist())
    assert not set(terrain[train].tolist()) & set(terrain[val].tolist())
    assert train.any() and val.any()


def test_local_increment_roundtrip_and_quaternion_sign():
    torch.manual_seed(5)
    s = torch.randn(20, 71)
    s[:, 3:7] = vector_quat(torch.randn(20, 3))
    d = torch.randn(20, 70)*.1
    nxt = integrate(s, d)
    torch.testing.assert_close(state_delta(s, nxt), d, atol=1e-6, rtol=1e-5)
    nxt[:, 3:7] *= -1
    torch.testing.assert_close(state_delta(s, nxt), d, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(nxt[:, 3:7].norm(dim=-1), torch.ones(20))


def test_model_frozen_parameters_still_propagate_action_gradient():
    model = WorldModel(71, 29, 39, 33, hidden=(32, 16))
    torch.nn.init.normal_(model.network[-1].weight, std=.02)
    model.requires_grad_(False)
    state = torch.zeros(4, 71)
    state[:, 6] = 1
    action = torch.randn(4, 29, requires_grad=True)
    pred = model(state, action, torch.zeros(4, 39), torch.zeros(4, 33))
    errors = torch.stack((pred[:, :3].norm(dim=-1), pred[:, 7:10].norm(dim=-1),
                          pred[:, 13:16].norm(dim=-1)), -1)
    objective = pred[:, :3].sum()+torch.sigmoid(model.termination_logits(errors)).mean()
    objective.backward()
    assert action.grad is not None and torch.isfinite(action.grad).all()
    assert action.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def test_terminal_capture_precedes_auto_reset(monkeypatch):
    from wbt_training.supermimic import environment as module
    env = NS(value=torch.tensor([[1.]]), obs_buf_dict={"actor_obs": torch.tensor([[1.]])},
        rew_buf=torch.tensor([2.]), time_out_buf=torch.tensor([False]),
        termination_manager=NS(terminated=torch.tensor([True])),
        reward_manager=NS(_term_names=[], _term_cfgs=[]))
    monkeypatch.setattr(module, "snapshot", lambda e: {"state": e.value.clone()})
    env._compute_reward = lambda: None
    def step(action):
        env.value.fill_(3.)
        env._compute_reward()
        env.value.fill_(-7.)
        return env.obs_buf_dict, env.rew_buf, torch.tensor([True]), {}
    env.step = step
    original = env._compute_reward
    capture = module.TransitionCapture(env)
    current, terminal, reset, _, _ = capture.step(torch.ones(1, 1))
    assert current["state"].item() == 1
    assert terminal["state"].item() == 3
    assert reset["state"].item() == -7
    assert terminal["terminated"].item() and not terminal["truncated"].item()
    capture.close()
    assert env._compute_reward is original


def test_terrain_step_query_updates_with_predicted_position():
    from wbt_training.supermimic.geometry import TerrainScanner
    verts = torch.tensor([[-5., -5., 0.], [5., -5., 0.], [5., 5., 0.], [-5., 5., 0.],
                          [1., -1., .76], [2., -1., .76], [2., 1., .76], [1., 1., .76]])
    faces = torch.tensor([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    scanner = TerrainScanner(verts, faces, torch.tensor([[0., 0., 20.]]))
    s = torch.zeros(3, 71)
    s[:, 6] = 1
    s[:, 2] = .8
    s[:, 0] = torch.tensor([.9, 1.5, 2.1])
    pos, hit = scanner(s)
    torch.testing.assert_close(hit[:, 0, 2], torch.tensor([0., .76, 0.]))
    torch.testing.assert_close(pos[:, 2], torch.full((3,), .8))


def test_kinematic_joint_rotation_and_com_velocity():
    from wbt_training.supermimic.geometry import Kinematics
    urdf = '''<robot name="test"><link name="root"/><link name="tip">
      <inertial><origin xyz="1 0 0"/></inertial></link>
      <joint name="hinge" type="revolute"><parent link="root"/><child link="tip"/>
      <origin xyz="0 0 1"/><axis xyz="0 0 1"/></joint></robot>'''
    fk = Kinematics(urdf, ["hinge"], ["root", "tip"])
    s = torch.zeros(1, 15)
    s[:, 6] = 1
    s[:, 13] = torch.pi/2
    s[:, 14] = 2
    pos, quat, vel, ang = fk(s)
    torch.testing.assert_close(pos[0, 1], torch.tensor([0., 0., 1.]))
    torch.testing.assert_close(vel[0, 1], torch.tensor([-2., 0., 0.]), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ang[0, 1], torch.tensor([0., 0., 2.]))


def test_rotation_identity_has_finite_derivative():
    from wbt_training.supermimic.world_model import rotation_vector
    v = torch.zeros(2, 3, requires_grad=True)
    reconstructed = rotation_vector(vector_quat(v))
    reconstructed.sum().backward()
    torch.testing.assert_close(v.grad, torch.ones_like(v))


def test_terrain_piecewise_gradient_follows_selected_triangle():
    from wbt_training.supermimic.geometry import TerrainScanner
    verts = torch.tensor([[-5., -5., -5.], [5., -5., 5.], [0., 5., 0.]])
    scanner = TerrainScanner(verts, torch.tensor([[0, 1, 2]]), torch.tensor([[0., 0., 20.]]))
    s = torch.zeros(1, 71)
    s[:, 6] = 1
    s.requires_grad_(True)
    _, hits = scanner(s)
    hits[..., 2].sum().backward()
    torch.testing.assert_close(s.grad[:, 0], torch.ones(1))
    assert torch.isfinite(s.grad).all()


def test_eager_terrain_chunking_preserves_all_positions_and_piecewise_gradients():
    from wbt_training.supermimic.geometry import TerrainScanner
    vertices = torch.tensor([[-5.,-5.,-5.],[5.,-5.,5.],[0.,5.,0.]])
    scanner = TerrainScanner(vertices,torch.tensor([[0,1,2]]),torch.tensor([[0.,0.,20.]]))
    state = torch.zeros(257,71)
    state[:,0] = torch.linspace(-.4,.4,257)
    state[:,6] = 1
    state.requires_grad_(True)
    positions,hits = scanner(state)
    torch.testing.assert_close(positions,state[:,:3])
    torch.testing.assert_close(hits[:,0,2],state[:,0])
    hits[...,2].sum().backward()
    torch.testing.assert_close(state.grad[:,0],torch.ones(257))
    assert torch.isfinite(state.grad).all()


def test_terrain_does_not_expand_top_face_across_near_edge_ray():
    from wbt_training.supermimic.geometry import TerrainScanner
    # Frozen failing live ray: the upper face's barycentric v is -6.74e-7.
    # A permissive -1e-6 bound incorrectly raises the hit by 5.5 cm.
    vertices = torch.tensor([
        [-74.00041961669922, .8730297088623047, .7341815829277039],
        [-75.12682342529297, .20151296257972717, .7216028571128845],
        [-74.04898071289062, .1534160077571869, .7304622530937195],
        [-74.58222198486328, .9312910437583923, .7963346838951111],
        [-74.53287506103516, -.2063019722700119, .7673213481903076],
        [-73.81385040283203, -.1572570502758026, .7815573215484619],
    ])
    scanner = TerrainScanner(vertices, torch.tensor([[0, 1, 2], [3, 4, 5]]), torch.tensor([[0., 0., 20.]]))
    state = torch.zeros(1, 71)
    state[:, :3] = torch.tensor([-74.55828094482422, .3793678283691406, 1.])
    state[:, 6] = 1
    _, hits = scanner(state)
    torch.testing.assert_close(hits[:, 0, 2], torch.tensor([.7272108793258667]), atol=1e-6, rtol=0)


def test_reference_model_scales_and_predictions_are_fixed_without_refit_path():
    torch.manual_seed(123)
    model = WorldModel(71, 29, 39, 33, hidden=(32, 16))
    torch.nn.init.normal_(model.network[-1].weight, std=.02)
    state = torch.randn(20, 71)
    state[:, 3:7] = vector_quat(torch.randn(20, 3)*.1)
    action, terrain = torch.randn(20, 29), torch.randn(20, 39)
    context = torch.randn(20, 33)*.005
    context[:,0] = torch.rand(20)*.9+.3
    with torch.no_grad():
        scales = {name: value.clone() for name, value in model.spec.state_dict().items()}
        expected_state = model(state, action, terrain, context)
        actual_state = model(state, action, terrain, context)
    torch.testing.assert_close(actual_state, expected_state, atol=0, rtol=0)
    for name, value in scales.items():
        torch.testing.assert_close(model.spec.state_dict()[name], value, atol=0, rtol=0)
    assert not hasattr(model, "refit_preserving_function")
    assert not hasattr(model, "contact_network")


def test_terrain_ray_matches_isaac_yaw_at_large_coordinates_on_steep_face():
    # Frozen actual Isaac sensor hit: a one-ULP XY change caused 1.11 mm Z error.
    from wbt_training.supermimic.geometry import TerrainScanner
    vertices=torch.tensor([[185.85427856445312,117.42131042480469,0.],
        [185.8502655029297,117.12055969238281,0.],
        [185.85671997070312,117.14237213134766,.4498688280582428]])
    scanner=TerrainScanner(vertices,torch.tensor([[0,1,2]]),torch.tensor([[.7,.8,20.]]))
    state=torch.zeros(1,71)
    state[0,:7]=torch.tensor([184.86090087890625,116.76212310791016,.7275741100311279,
        .023312339559197426,-.022920051589608192,.23694461584091187,-.9709729552268982])
    _,hits=scanner(state)
    expected=torch.tensor([185.85108947753906,117.1488265991211,.03260993957519531])
    torch.testing.assert_close(hits[0,0],expected,atol=1e-5,rtol=0.)
