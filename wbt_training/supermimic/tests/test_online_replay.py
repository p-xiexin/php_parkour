import torch
import pytest

from wbt_training.supermimic.replay import OnlineReplay


def filled_replay(immutable_fields=()):
    replay = OnlineReplay(8, 6, immutable_fields=immutable_fields)
    for tick in range(12):
        state = torch.zeros(6, 71)
        state[:, 6] = 1
        state[:, 0] = tick
        current = {"state": state, "observation_base_quat": state[:, 3:7],
            "scan_pos": state[:, :3], "frame": torch.full((6,), tick),
            "episode": torch.zeros(6, dtype=torch.long), "clip": torch.arange(6),
            "terrain": torch.arange(6), "episode_step": torch.full((6,), tick),
            "context": torch.arange(42, dtype=torch.float32).reshape(6, 7)}
        next_state = state.clone()
        next_state[:, 0] += 1
        terminal = {"terminated": torch.zeros(6, dtype=torch.bool),
                    "truncated": torch.zeros(6, dtype=torch.bool), "state": next_state,
                    "context": current["context"].clone()}
        replay.append(current, terminal, torch.zeros(6, 4), torch.zeros(6, 5), torch.zeros(6, 2))
    return replay


def test_ring_chronology_sequences_and_heldout_partition():
    replay = filled_replay()
    sample = replay.sample(128, 4, partition="validation", device="cpu")
    assert (sample["current/clip"].remainder(5)==0).all()
    assert (sample["current/terrain"].remainder(5)==0).all()
    frame = sample["current/frame"]
    assert frame.min() >= 4 and frame.max() <= 11
    torch.testing.assert_close(frame[:, 1:]-frame[:, :-1], torch.ones(128, 3, dtype=torch.long))
    assert replay.bytes > 0


def test_imagination_rejects_reference_boundary_and_restores_replay():
    replay = filled_replay()
    ends = torch.zeros(30, dtype=torch.bool)
    ends[11] = True
    sample = replay.sample(128, 4, partition="all", imagination=True,
        motion_ends=ends, max_episode_steps=40, device="cpu")
    assert (sample["current/frame"]+4 < 11).all()
    restored = OnlineReplay(8, 6)
    restored.load_state_dict(replay.state_dict())
    assert restored.size == 8 and restored.cursor == 4
    torch.testing.assert_close(restored.order(), replay.order())
    for key in replay.fields:
        torch.testing.assert_close(restored.fields[key], replay.fields[key])


def test_masked_window_keeps_terminal_label_but_never_next_episode():
    replay = filled_replay()
    order = replay.order()
    # Every slot terminates at frame 7, then episode identity changes at 8.
    replay.fields["next/terminated"][order[3]].fill_(True)
    replay.fields["current/episode"][order[4:]] = 1
    sample = replay.sample_masked(100, 8, keys={"current/frame", "next/terminated"})
    torch.testing.assert_close(sample["mask"][:, :4], torch.ones(100, 4))
    assert not sample["mask"][:, 4:].any()
    assert sample["next/terminated"][:, 3].all()


def test_masked_start_cache_reused_then_invalidated_on_collection_and_restore():
    replay = filled_replay()
    replay.sample_masked(4, 2, partition="train")
    cached = replay._masked_start_cache[(2, "train")]
    replay.sample_masked(4, 2, partition="train")
    assert replay._masked_start_cache[(2, "train")] is cached
    newest = (replay.cursor-1) % replay.capacity
    current = {k.removeprefix("current/"): v[newest].clone() for k,v in replay.fields.items() if k.startswith("current/")}
    following = {k.removeprefix("next/"): v[newest].clone() for k,v in replay.fields.items() if k.startswith("next/")}
    current["frame"] += 1
    replay.append(current, following, replay.fields["actor_obs"][newest],
        replay.fields["critic_obs"][newest], replay.fields["policy_action"][newest])
    assert not replay._masked_start_cache
    sample = replay.sample_masked(256, 2, partition="train", keys={"current/frame"})
    assert sample["current/frame"].max() == 12
    replay.load_state_dict(replay.state_dict())
    assert not replay._masked_start_cache


def test_immutable_context_is_lossless_across_ring_sampling_save_restore_and_dense_import(tmp_path):
    immutable = ("current/context", "next/context")
    dense = filled_replay()
    replay = filled_replay(immutable)
    for key in dense.fields:
        torch.testing.assert_close(replay.fields[key], dense.fields[key], rtol=0, atol=0)
    a, b = (replay.fields[key] for key in immutable)
    assert a.stride(0) == b.stride(0) == 0
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    assert dense.bytes-replay.bytes == (8*2-1)*6*7*4
    sample = replay.sample_masked(32, 4, keys=set(immutable))
    expected = torch.arange(42, dtype=torch.float32).reshape(6, 7)[sample["env_id"]]
    for key in immutable:
        torch.testing.assert_close(sample[key], expected[:, None].expand(-1, 4, -1))
    path = tmp_path/"replay.pt"
    torch.save(replay.state_dict(), path)
    restored = OnlineReplay(8, 6)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.bytes == replay.bytes
    for key in replay.fields:
        torch.testing.assert_close(restored.fields[key], replay.fields[key], rtol=0, atol=0)
    old = dense.state_dict()
    old.pop("immutable_fields")
    imported = OnlineReplay(8, 6, immutable_fields=immutable)
    imported.load_state_dict(old)
    assert imported.bytes == replay.bytes
    changed = {k.removeprefix("current/"): v[0].clone() for k,v in replay.fields.items() if k.startswith("current/")}
    following = {k.removeprefix("next/"): v[0].clone() for k,v in replay.fields.items() if k.startswith("next/")}
    changed["context"][0, 0] += 1
    with pytest.raises(FloatingPointError, match="Immutable replay field changed"):
        replay.append(changed, following, torch.zeros(6,4), torch.zeros(6,5), torch.zeros(6,2))
