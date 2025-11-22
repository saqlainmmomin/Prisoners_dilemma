# run_smoke.py
from tournament import run_tournament
from strategies.learning_agent import LearningAgent
from strategies.always_cooperate import AlwaysCooperate

if __name__ == "__main__":
    a = LearningAgent()
    b = AlwaysCooperate()
    results = run_tournament([a, b], rounds=200)
    print("Results:", results)
