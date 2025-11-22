import random
from strategies.base_strategy import Strategy

class ProbabilisticCooperator(Strategy):
    def __init__(self, coop_prob=0.1):
        self.coop_prob = coop_prob

    def move(self, my_history, opponent_history):
        return 'C' if random.random() < self.coop_prob else 'D'
