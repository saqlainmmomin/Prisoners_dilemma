import random
from strategies.base_strategy import Strategy

class ProbabilisticDefector(Strategy):
    def __init__(self, defect_prob=0.1):
        self.defect_prob = defect_prob

    def move(self, my_history, opponent_history):
        return 'D' if random.random() < self.defect_prob else 'C'
