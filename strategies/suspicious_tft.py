from strategies.base_strategy import Strategy

class SuspiciousTitForTat(Strategy):
    def move(self, my_history, opponent_history):
        if not my_history:
            return 'D'
        return opponent_history[-1]
