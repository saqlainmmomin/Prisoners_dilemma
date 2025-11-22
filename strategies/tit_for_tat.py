from strategies.base_strategy import Strategy

class TitForTat(Strategy):
    def move(self, my_history, opponent_history):
        if not opponent_history:
            return 'C'
        return opponent_history[-1]
