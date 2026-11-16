"""按更新/采集比例安排真实交互；优化器保持官方固定学习率。"""


class TrainingSchedule:
    def __init__(self, utd):
        self.utd = utd
        self.collection_remainder = 0.0

    def step(self, iteration):
        self.collection_remainder += 1 / self.utd
        steps = int(self.collection_remainder)
        self.collection_remainder -= steps
        return steps

    def state_dict(self):
        return {"collection_remainder": self.collection_remainder}

    def load_state_dict(self, state):
        self.collection_remainder = state["collection_remainder"]
