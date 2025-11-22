from strategies.base_strategy import Strategy

class ReverseTitForTat(Strategy):
    def move(self, my_history, opponent_history):
        if not opponent_history:
            return 'D'
        return 'C' if opponent_history[-1] == 'D' else 'D'
