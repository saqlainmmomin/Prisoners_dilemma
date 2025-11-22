import random
from strategies.base_strategy import Strategy

class RandomWalk(Strategy):
    def __init__(self):
        self.bias = 0.5  # probability to cooperate

    def move(self, my_history, opponent_history):
        if not my_history:
            return 'C' if random.random() < self.bias else 'D'
        # Adjust bias based on last outcome
        if opponent_history[-1] == 'C' and my_history[-1] == 'C':
            self.bias = min(1.0, self.bias + 0.05)
        elif opponent_history[-1] == 'D' and my_history[-1] == 'D':
            self.bias = max(0.0, self.bias - 0.05)
        return 'C' if random.random() < self.bias else 'D'
