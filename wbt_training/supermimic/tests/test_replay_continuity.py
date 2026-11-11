import pytest
import torch

from wbt_training.supermimic.replay import (
    CONTINUITY_FIELD, OnlineReplay, physical_state_continuity, valid_sequence_starts,
)


def replay_with_push(*, ticks=8, push_at=4, quaternion_flip=False, change_index=7, device="cpu"):
    replay = OnlineReplay(8, 3, device=device)
    for tick in range(ticks):
        state = torch.zeros(3, 71)
        state[:, 0] = tick
        state[:, 6] = -1 if quaternion_flip and tick >= push_at else 1
        if not quaternion_flip and tick >= push_at:
            state[:, change_index] += .1
        current = {"state": state, "observation_base_quat": state[:, 3:7],
                   "scan_pos": state[:, :3], "scan_quat": state[:, 3:7],
                   "episode": torch.zeros(3, dtype=torch.long),
                   "clip": torch.tensor([0, 1, 2]), "terrain": torch.tensor([0, 1, 2]),
                   "frame": torch.full((3,), tick), "episode_step": torch.full((3,), tick)}
        nxt = state.clone()
        nxt[:, 0] += 1
        terminal = {"state": nxt, "terminated": torch.zeros(3, dtype=torch.bool),
                    "truncated": torch.zeros(3, dtype=torch.bool)}
        replay.append(current, terminal, torch.zeros(3, 1), torch.zeros(3, 1), torch.zeros(3, 1))
    return replay


@pytest.mark.parametrize("change_index", [0, 7, 10, 13, 42])
def test_mask_stops_before_external_physical_change_without_changing_termination(change_index):
    replay = replay_with_push(change_index=change_index)
    assert not replay.fields[CONTINUITY_FIELD][0].any()
    assert not replay.fields[CONTINUITY_FIELD][4].any()
    assert replay.fields[CONTINUITY_FIELD][1:4].all()
    sample = replay.sample_masked(24, 8)
    torch.testing.assert_close(sample["mask"], torch.tensor([[1., 1., 1., 1., 0., 0., 0., 0.]]).expand(24, -1))
    assert not sample["next/terminated"].any()
    assert not sample["next/truncated"].any()


@pytest.mark.parametrize("partition", ["train", "validation", "all"])
def test_complete_sampler_rejects_cross_push_but_can_start_after_it(partition):
    replay = replay_with_push()
    sample = replay.sample(256, 4, partition=partition, device="cpu")
    starts = sample["current/frame"][:, 0]
    assert set(starts.tolist()) == {0, 4}
    assert sample[CONTINUITY_FIELD][:, 1:].all()


def test_imagination_seeds_can_start_immediately_after_a_push():
    replay = replay_with_push()
    sample = replay.sample(512, 2, partition="all", imagination=True,
                           valid_imagination_start=lambda frame, horizon: torch.ones_like(frame, dtype=torch.bool),
                           max_episode_steps=100, device="cpu")
    assert (sample["current/frame"][:, 0] == 4).any()


def test_ring_wrap_snapshot_preserves_recorded_physical_boundaries():
    replay = replay_with_push(ticks=12, push_at=8)
    restored = OnlineReplay(8, 3)
    restored.load_state_dict(replay.state_dict())
    order = restored.order()
    assert torch.equal(restored.fields["current/frame"][order, 0], torch.arange(4, 12))
    torch.testing.assert_close(restored.fields[CONTINUITY_FIELD],replay.fields[CONTINUITY_FIELD],atol=0,rtol=0)
    assert restored.fields[CONTINUITY_FIELD][order[1:4]].all()
    assert not restored.fields[CONTINUITY_FIELD][order[4]].any()
    sample = restored.sample_masked(16, 8)
    torch.testing.assert_close(sample["mask"], torch.tensor([[1., 1., 1., 1., 0., 0., 0., 0.]]).expand(16, -1))
    sample = restored.sample(128, 4, partition="all", device="cpu")
    assert set(sample["current/frame"][:, 0].tolist()) == {4, 8}
    # A new collection compares against the newest pre-reset terminal, not
    # the stale slot that is about to be overwritten in the wrapped ring.
    newest = (restored.cursor-1) % restored.capacity
    current = {k.removeprefix("current/"): v[newest].clone() for k, v in restored.fields.items() if k.startswith("current/")}
    current["state"] = restored.fields["next/state"][newest].clone()
    current["frame"] += 1
    nxt = current["state"].clone()
    nxt[:, 0] += 1
    restored.append(current, {"state": nxt, "terminated": torch.zeros(3, dtype=torch.bool),
                             "truncated": torch.zeros(3, dtype=torch.bool)},
                    torch.zeros(3, 1), torch.zeros(3, 1), torch.zeros(3, 1))
    assert restored.fields[CONTINUITY_FIELD][newest+1 if newest+1 < 8 else 0].all()


@pytest.mark.parametrize("invalid",["missing","shape","dtype"])
def test_snapshot_without_current_continuity_schema_is_rejected(invalid):
    replay=replay_with_push(ticks=12,push_at=8)
    saved=replay.state_dict()
    saved["fields"]=dict(saved["fields"])
    if invalid=="missing":saved["fields"].pop(CONTINUITY_FIELD)
    elif invalid=="shape":saved["fields"][CONTINUITY_FIELD]=saved["fields"][CONTINUITY_FIELD][:-1]
    else:saved["fields"][CONTINUITY_FIELD]=saved["fields"][CONTINUITY_FIELD].float()
    restored=OnlineReplay(8,3)
    with pytest.raises(ValueError,match="physical continuity"):
        restored.load_state_dict(saved)
    assert not restored.size and not restored.fields


def test_quaternion_sign_change_is_not_a_physical_discontinuity():
    replay = replay_with_push(quaternion_flip=True)
    sample = replay.sample_masked(12, 8)
    assert sample["mask"].all()
    assert replay.fields[CONTINUITY_FIELD][1:].all()


def test_continuity_uses_absolute_tolerance_and_rejects_nonfinite_values():
    a = torch.zeros(4, 71)
    a[:, 6] = 1
    b = a.clone()
    b[0, 7] = .5e-5
    b[1, 7] = 2e-5
    b[2, 7] = torch.nan
    b[3, 7] = torch.inf
    assert physical_state_continuity(a, b).tolist() == [True, False, False, False]


def test_sequence_api_checks_continuity_but_keeps_final_terminal():
    frame = torch.arange(8)[:, None]
    zero = torch.zeros_like(frame)
    done = torch.zeros_like(frame, dtype=torch.bool)
    done[3] = True
    continuity = torch.ones_like(done)
    continuity[0] = False
    continuity[4] = False
    starts = valid_sequence_starts(zero, zero, frame, zero, done, 4, continuity=continuity)
    assert starts.tolist() == [[0, 0], [4, 0]]
    assert len(valid_sequence_starts(zero, zero, frame, zero, done, 1, continuity=continuity)) == 8
    with pytest.raises(ValueError, match="Continuity"):
        valid_sequence_starts(zero, zero, frame, zero, done, 4, continuity=continuity[:-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay device unavailable")
def test_cuda_replay_masks_external_push_and_survives_snapshot_roundtrip():
    replay = replay_with_push(device="cuda")
    assert replay.fields[CONTINUITY_FIELD].is_cuda
    sample = replay.sample_masked(16, 8, device="cpu")
    torch.testing.assert_close(sample["mask"], torch.tensor([[1., 1., 1., 1., 0., 0., 0., 0.]]).expand(16, -1))
    saved = replay.state_dict()
    saved["fields"] = {k: v.cpu() for k, v in saved["fields"].items()}
    restored = OnlineReplay(8, 3, device="cuda")
    restored.load_state_dict(saved)
    sample = restored.sample(64, 4, partition="validation", device="cpu")
    assert set(sample["current/frame"][:, 0].tolist()) == {0, 4}
