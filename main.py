from strategies import learning_agent
from tournament import run_tournament
from strategies.always_cooperate import AlwaysCooperate
# from strategies.always_defect import AlwaysDefect
from strategies.tit_for_tat import TitForTat
# from strategies.random_strategy import RandomStrategy
from strategies.grim_trigger import GrimTrigger
from strategies.pavlov import Pavlov
# from strategies.forgiving_tft import ForgivingTitForTat
from strategies.grudger import Grudger
# from strategies.detective import Detective
# from strategies.adaptive import Adaptive
# from strategies.reverse_tft import ReverseTitForTat
# from strategies.probabilistic_defector import ProbabilisticDefector
# from strategies.probabilistic_cooperator import ProbabilisticCooperator
# from strategies.two_tit_for_tat import TwoTitForTat
# from strategies.alternator import Alternator
# from strategies.majority_mirror import MajorityMirror
# from strategies.suspicious_tft import SuspiciousTitForTat
# from strategies.lenient_tft import LenientTitForTat
# from strategies.random_walk import RandomWalk
#
from strategies.learning_agent import LearningAgent
agent = LearningAgent()
agent.load()



def main():
    strategies = [
        AlwaysCooperate(), TitForTat(),
        GrimTrigger(), Pavlov(), Grudger(), LearningAgent() 
    ]

    strategy_descriptions = {
        "AlwaysCooperate": "Always cooperates, trusting the opponent every round.",
        "AlwaysDefect": "Always defects, never trusts — exploits cooperators.",
        "TitForTat": "Starts with cooperation, then copies opponents previous move.",
        "GrimTrigger": "Cooperates until betrayed once, then defects forever.",
        "Pavlov": "Repeats last successful move; switches after loss.",
        "ForgivingTitForTat": "Mostly Tit-for-Tat, but occasionally forgives a defection.",
        "Grudger": "Cooperates until the opponent defects twice, then holds a grudge.",
        "Detective": "Probes early with mixed moves, then chooses best counterplay.",
        "Adaptive": "Starts cooperative, but defects if opponent defects more than 50%.",
        "ReverseTitForTat": "Does the opposite of the opponents previous move.",
        "ProbabilisticDefector": "Cooperates mostly but defects randomly with fixed chance.",
        "ProbabilisticCooperator": "Defects mostly but cooperates randomly with fixed chance.",
        "TwoTitForTat": "Defects only after two consecutive opponent defections.",
        "Alternator": "Alternates between cooperation and defection each round.",
        "MajorityMirror": "Imitates whichever move the opponent made most often so far.",
        "SuspiciousTitForTat": "Starts by defecting once, then behaves like Tit-for-Tat.",
        "LenientTitForTat": "Only retaliates after two consecutive defections by the opponent.",
        "RandomWalk": "Adjusts cooperation probability based on previous outcomes.",
        "LearningAgent" : "Adjusts cooperation probability based on previous outcomes."
    
         }


    results = run_tournament(
        strategies,
        rounds=10000,              # or however many you want
        visualize=False,         # disables UI
        strategy_descriptions=strategy_descriptions)

    print("\n🏁 Final Tournament Results:")
    for name, score in sorted(results.items(), key=lambda x: -x[1]):
        print(f"{name:20s}: {score}")
    
agent.save()

if __name__ == "__main__":
    main()