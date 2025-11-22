from strategies.base_strategy import Strategy

class AlwaysDefect(Strategy):
    def move(self, my_history, opponent_history):
        return 'D'
