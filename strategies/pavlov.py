from strategies.base_strategy import Strategy

class Pavlov(Strategy):
    def move(self, my_history, opponent_history):
        if not my_history:
            return 'C'
        last_me, last_them = my_history[-1], opponent_history[-1]
        if (last_me, last_them) in [('C','C'), ('D','D')]:
            return last_me      # stay
        else:
            return 'D' if last_me == 'C' else 'C'  # shift
