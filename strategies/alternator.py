from strategies.base_strategy import Strategy

class Alternator(Strategy):
    def move(self, my_history, opponent_history):
        if not my_history:
            return 'C'
        return 'D' if my_history[-1] == 'C' else 'C'
