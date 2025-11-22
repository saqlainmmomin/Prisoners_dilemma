from strategies.base_strategy import Strategy

class AlwaysCooperate(Strategy):
    def move(self, my_history, opponent_history):
        return 'C'
