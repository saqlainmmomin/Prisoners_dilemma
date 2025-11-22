import random

# Payoff matrix
PAYOFFS = {
    ('C', 'C'): (3, 3),
    ('C', 'D'): (0, 5),
    ('D', 'C'): (5, 0),
    ('D', 'D'): (1, 1)
}

class IteratedPrisonersDilemma:
    def __init__(self, strategy_A, strategy_B, rounds=10):
        self.strategy_A = strategy_A
        self.strategy_B = strategy_B
        self.rounds = rounds
        self.history_A = []
        self.history_B = []
        self.scores = [0, 0]

    def play(self):
        """Simulate multiple rounds of the IPD between two strategies"""
        for _ in range(self.rounds):
            move_A = self.strategy_A.move(self.history_A, self.history_B)
            move_B = self.strategy_B.move(self.history_B, self.history_A)

            payoff_A, payoff_B = PAYOFFS[(move_A, move_B)]
            self.scores[0] += payoff_A
            self.scores[1] += payoff_B

            self.history_A.append(move_A)
            self.history_B.append(move_B)

        return self.scores, self.history_A, self.history_B
