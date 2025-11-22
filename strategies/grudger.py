from strategies.base_strategy import Strategy

class Grudger(Strategy):
    def move(self, my_history, opponent_history):
        if opponent_history.count('D') >= 2:
            return 'D'
        return 'C'
