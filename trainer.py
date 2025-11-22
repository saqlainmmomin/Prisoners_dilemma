import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import time
from tournament import run_tournament
from strategies.learning_agent import LearningAgent
from strategies.tit_for_tat import TitForTat
from strategies.grim_trigger import GrimTrigger
from strategies.pavlov import Pavlov
from strategies.grudger import Grudger
from strategies.detective import Detective
from strategies.probabilistic_defector import ProbabilisticDefector
from strategies.probabilistic_cooperator import ProbabilisticCooperator
from strategies.suspicious_tft import SuspiciousTitForTat
#from strategies.random_strategy import RandomStrategy  
from ui import TournamentUI


def train_agent_over_tournaments(n_tournaments=300, rounds_per_match=50, visualize=False):
    agent = LearningAgent()
    agent.load()

    all_metrics = []
    first_place_count = 0
    top3_count = 0
    
    # Setup matplotlib for metrics plotting
    plt.ion()
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Initialize UI if visualization enabled
    ui = None
    if visualize:
        strategies = [
            TitForTat(),
            GrimTrigger(),
            Pavlov(),
            Grudger(),
            Detective(),
            ProbabilisticDefector(),
            ProbabilisticCooperator(),
            SuspiciousTitForTat(),
            #RandomStrategy(),
            agent
        ]
        ui = TournamentUI(strategies)

    for t in range(1, n_tournaments + 1):
        print(f"\n=== Tournament {t}/{n_tournaments} ===")

        # Create NEW strategy instances each tournament
        strategies = [
            TitForTat(),
            GrimTrigger(),
            Pavlov(),
            Grudger(),
            Detective(),
            ProbabilisticDefector(),
            ProbabilisticCooperator(),
            SuspiciousTitForTat(),
            #RandomStrategy(),
            agent  # Same agent instance to preserve learning
        ]

        results = run_tournament(
            strategies,
            rounds=rounds_per_match,
            visualize=visualize,
            strategy_descriptions={s.name(): s.__doc__ or "" for s in strategies},
            agent=agent,
            tournament_num=t,
            ui=ui
        )

        # --- Gather metrics ---
        agent_score = results[agent.name()]
        sorted_scores = sorted(results.items(), key=lambda x: -x[1])
        rank = [name for name, _ in sorted_scores].index(agent.name()) + 1
        mean_score = sum(results.values()) / len(results)
        max_score = sorted_scores[0][1]  # Highest score in tournament
        winner_name = sorted_scores[0][0]
        
        # Track win statistics
        if rank == 1:
            first_place_count += 1
        if rank <= 3:
            top3_count += 1
        
        if visualize and ui: 
            ui.update_win_stats(rank, winner_name, t)

        # Get agent stats
        stats = agent.get_stats()

        all_metrics.append({
            "Tournament": t,
            "AgentScore": agent_score,
            "AgentRank": rank,
            "MeanScore": mean_score,
            "MaxScore": max_score,
            "Winner": winner_name,
            "FirstPlaceCount": first_place_count,
            "Top3Count": top3_count,
            "Epsilon": stats["epsilon"],
            "CoopRate": stats["cooperation_rate"],
            "StatesExplored": stats["states_explored"]
        })

        print(f"Agent: Score={agent_score}, Rank={rank}/{len(strategies)}, "
              f"Winner: {winner_name} ({max_score})")
        print(f"Stats: 1st Place={first_place_count}/{t} ({first_place_count/t:.1%}), "
              f"Top 3={top3_count}/{t} ({top3_count/t:.1%})")

        # --- Update live chart ---
        df = pd.DataFrame(all_metrics)
        
        ax.clear()
        
        # Main score plot
        ax.plot(df["Tournament"], df["AgentScore"], label="Agent Score", 
                linewidth=2.5, color='#4A90E2', marker='o', markersize=3)
        ax.plot(df["Tournament"], df["MaxScore"], label="Winning Score", 
                linewidth=2, color='#F5A623', linestyle='--', marker='s', markersize=3)
        ax.plot(df["Tournament"], df["MeanScore"], label="Population Mean", 
                linewidth=1.5, color='#7ED321', linestyle=':', alpha=0.7)
        
        # Fill area between agent and winner
        ax.fill_between(df["Tournament"], df["AgentScore"], df["MaxScore"], 
                        alpha=0.15, color='orange', label='Gap to Winner')
        
        ax.set_xlabel("Tournament #", fontsize=12, fontweight='bold')
        ax.set_ylabel("Score", fontsize=12, fontweight='bold')
        ax.set_title(f"Learning Agent Performance - Tournament {t}/{n_tournaments}", 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        
        # Add statistics text box
        stats_text = (
            f"Win Rate: {first_place_count}/{t} ({first_place_count/t:.1%})\n"
            f"Top 3 Rate: {top3_count}/{t} ({top3_count/t:.1%})\n"
            f"Current Rank: {rank}/{len(strategies)}\n"
            f"Best Rank: {df['AgentRank'].min()}\n"
            f"Avg Rank: {df['AgentRank'].mean():.1f}"
        )
        
        # Position text box in upper left
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props, family='monospace')
        
        plt.tight_layout()
        plt.pause(0.1)

        agent.save()
        time.sleep(0.05)

    plt.ioff()
    plt.show()
    
    # Show final summary in UI if visualized
    if visualize and ui:
        ui.show_final_summary(results, 
                             {s.name(): s.__doc__ or "" for s in strategies},
                             agent=agent)

    # --- Save detailed metrics log ---
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    df_final = pd.DataFrame(all_metrics)
    df_final.to_csv(f"logs/training_metrics_{timestamp}.csv", index=False)
    
    # Print comprehensive summary statistics
    print("\n" + "="*70)
    print("TRAINING SUMMARY".center(70))
    print("="*70)
    print(f"\n{'PERFORMANCE METRICS':-^70}")
    print(f"  Final Agent Score:        {df_final['AgentScore'].iloc[-1]:>8}")
    print(f"  Final Winning Score:      {df_final['MaxScore'].iloc[-1]:>8}")
    print(f"  Gap to Winner:            {df_final['MaxScore'].iloc[-1] - df_final['AgentScore'].iloc[-1]:>8}")
    print(f"  Score Improvement:        {df_final['AgentScore'].iloc[-1] - df_final['AgentScore'].iloc[0]:>+8.0f}")
    
    print(f"\n{'RANKING STATISTICS':-^70}")
    print(f"  Final Rank:               {df_final['AgentRank'].iloc[-1]:>8}/{len(strategies)}")
    print(f"  Best Rank Achieved:       {df_final['AgentRank'].min():>8}")
    print(f"  Average Rank:             {df_final['AgentRank'].mean():>8.1f}")
    print(f"  Worst Rank:               {df_final['AgentRank'].max():>8}")
    
    print(f"\n{'WIN STATISTICS':-^70}")
    print(f"  First Place Finishes:     {first_place_count:>8}/{n_tournaments} ({first_place_count/n_tournaments:>6.1%})")
    print(f"  Top 3 Finishes:           {top3_count:>8}/{n_tournaments} ({top3_count/n_tournaments:>6.1%})")
    
    # Calculate streaks
    ranks = df_final['AgentRank'].tolist()
    current_top3_streak = 0
    max_top3_streak = 0
    temp_streak = 0
    
    for rank in ranks:
        if rank <= 3:
            temp_streak += 1
            max_top3_streak = max(max_top3_streak, temp_streak)
        else:
            temp_streak = 0
    
    # Current streak
    for rank in reversed(ranks):
        if rank <= 3:
            current_top3_streak += 1
        else:
            break
    
    print(f"  Longest Top 3 Streak:     {max_top3_streak:>8} tournaments")
    print(f"  Current Top 3 Streak:     {current_top3_streak:>8} tournaments")
    
    print(f"\n{'LEARNING METRICS':-^70}")
    print(f"  Final Cooperation Rate:   {df_final['CoopRate'].iloc[-1]:>7.1%}")
    print(f"  Final Exploration (ε):    {df_final['Epsilon'].iloc[-1]:>8.4f}")
    print(f"  States Explored:          {df_final['StatesExplored'].iloc[-1]:>8}")
    
    print(f"\n{'WINNER ANALYSIS':-^70}")
    winner_counts = df_final['Winner'].value_counts()
    print("  Most Successful Strategies:")
    for i, (strategy, count) in enumerate(winner_counts.head(5).items(), 1):
        print(f"    {i}. {strategy:25s} {count:>3} wins ({count/n_tournaments:>5.1%})")
    
    print("\n" + "="*70)
    print(f"📁 Training metrics saved to logs/training_metrics_{timestamp}.csv")
    print("="*70 + "\n")

    return all_metrics


if __name__ == "__main__":
    # Set visualize=True to see the UI in action
    train_agent_over_tournaments(n_tournaments=300, rounds_per_match=50, visualize=True)