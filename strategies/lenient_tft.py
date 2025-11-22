from strategies.base_strategy import Strategy

class LenientTitForTat(Strategy):
    def move(self, my_history, opponent_history):
        if len(opponent_history) >= 2 and opponent_history[-2:] == ['D','D']:
            return 'D'
        return 'C'
