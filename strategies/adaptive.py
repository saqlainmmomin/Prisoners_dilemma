from strategies.base_strategy import Strategy

class Adaptive(Strategy):
    def move(self, my_history, opponent_history):
        if not opponent_history:
            return 'C'
        coop_rate = opponent_history.count('C') / len(opponent_history)
        if coop_rate < 0.5:
            return 'D'
        return 'C'
