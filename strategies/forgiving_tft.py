import random
from strategies.base_strategy import Strategy

class ForgivingTitForTat(Strategy):
    def __init__(self, forgiveness_rate=0.2):
        self.forgiveness_rate = forgiveness_rate

    def move(self, my_history, opponent_history):
        if not opponent_history:
            return 'C'
        if opponent_history[-1] == 'D' and random.random() > self.forgiveness_rate:
            return 'D'
        return 'C'
