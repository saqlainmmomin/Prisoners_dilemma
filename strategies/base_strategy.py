class Strategy:
    def move(self, my_history, opponent_history):
        """Decide whether to Cooperate ('C') or Defect ('D')."""
        raise NotImplementedError

    def name(self):
        """Return the name of the strategy."""
        return self.__class__.__name__
