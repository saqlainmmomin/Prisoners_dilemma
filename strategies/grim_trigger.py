from strategies.base_strategy import Strategy

class GrimTrigger(Strategy):
    def move(self, my_history, opponent_history):
        if 'D' in opponent_history:
            return 'D'
        return 'C'
