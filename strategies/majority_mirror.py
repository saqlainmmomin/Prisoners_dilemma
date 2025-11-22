from strategies.base_strategy import Strategy

class MajorityMirror(Strategy):
    def move(self, my_history, opponent_history):
        if not opponent_history:
            return 'C'
        coop = opponent_history.count('C')
        defect = opponent_history.count('D')
        return 'C' if coop >= defect else 'D'
