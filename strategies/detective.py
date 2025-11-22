from strategies.base_strategy import Strategy

class Detective(Strategy):
    def move(self, my_history, opponent_history):
        probe = ['C','D','C','C']
        if len(my_history) < len(probe):
            return probe[len(my_history)]
        if 'D' not in opponent_history:
            return 'D'  # exploit naive cooperator
        return opponent_history[-1]  # TFT thereafter
