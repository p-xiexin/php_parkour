from wbt_training.supermimic.train import TrainingSchedule, read_config


def test_reference_update_to_data_ratio_and_resume_fraction():
    config = read_config()["training"]
    schedule = TrainingSchedule.from_config(config)
    assert [schedule.next_collection_steps() for _ in range(4)] == [2, 3, 2, 3]
    first = TrainingSchedule.from_config(config)
    first.next_collection_steps()
    restored = TrainingSchedule.from_config(config, collection_remainder=first.collection_remainder)
    assert restored.next_collection_steps() == first.next_collection_steps() == 3
    assert schedule.learning_rate(0) == 2e-4
