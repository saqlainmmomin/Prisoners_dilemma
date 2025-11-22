import random
from strategies.base_strategy import Strategy

class RandomStrategy(Strategy):
    def move(self, my_history, opponent_history):
        return random.choice(['C', 'D'])
