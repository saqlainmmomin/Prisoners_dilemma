import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import time
from tournament import run_tournament
from strategies.dqn_agent import DQNAgent
from strategies.tit_for_tat import TitForTat
from strategies.grim_trigger import GrimTrigger
from strategies.pavlov import Pavlov
from strategies.grudger import Grudger
from strategies.detective import Detective
from strategies.probabilistic_defector import ProbabilisticDefector
from strategies.probabilistic_cooperator import ProbabilisticCooperator
from strategies.learning_agent import LearningAgent
from strategies.suspicious_tft import SuspiciousTitForTat
from ui import TournamentUI


def train_dqn_agent(n_tournaments=100, rounds_per_match=50, visualize=False):
    """Train DQN agent over multiple tournaments"""
    
    # Initialize DQN agent
    agent = DQNAgent(
        state_dim=23,  # Based on our encoding
        action_dim=2,
        hidden_dim=128,
        learning_rate=0.0015,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.5,
        epsilon_decay=0.995,
        buffer_capacity=50000,
        batch_size=64,
        target_update_freq=100
    )
    agent.load()
    
    all_metrics = []
    first_place_count = 0
    top3_count = 0
    
    # Setup matplotlib
    plt.ion()
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Initialize UI if visualization enabled
    ui = None
    if visualize:
        strategies = [
            TitForTat(), GrimTrigger(), Pavlov(), Grudger(),
            Detective(), ProbabilisticDefector(),
            ProbabilisticCooperator(), SuspiciousTitForTat(), LearningAgent(), 
            agent
        ]
        ui = TournamentUI(strategies)
    
    for t in range(1, n_tournaments + 1):
        print(f"\n{'='*70}")
        print(f"Tournament {t}/{n_tournaments}".center(70))
        print('='*70)
        
        # Create fresh opponent instances
        strategies = [
            TitForTat(), GrimTrigger(), Pavlov(), Grudger(),
            Detective(), ProbabilisticDefector(),
            ProbabilisticCooperator(), SuspiciousTitForTat(), LearningAgent(), agent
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
        
        # Gather metrics
        agent_score = results[agent.name()]
        sorted_scores = sorted(results.items(), key=lambda x: -x[1])
        rank = [name for name, _ in sorted_scores].index(agent.name()) + 1
        mean_score = sum(results.values()) / len(results)
        max_score = sorted_scores[0][1]
        winner_name = sorted_scores[0][0]
        
        if rank == 1:
            first_place_count += 1
        if rank <= 3:
            top3_count += 1
        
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
            "BufferSize": stats["buffer_size"],
            "AvgLoss": stats["avg_loss"]
        })
        
        print(f"\n📊 Results:")
        print(f"   Score: {agent_score} | Rank: {rank}/{len(strategies)} | Winner: {winner_name} ({max_score})")
        print(f"   1st Place: {first_place_count}/{t} ({first_place_count/t:.1%}) | Top 3: {top3_count}/{t} ({top3_count/t:.1%})")
        print(f"   ε={stats['epsilon']:.4f} | Coop={stats['cooperation_rate']:.2%} | Loss={stats['avg_loss']:.4f}")
        print(f"   Buffer: {stats['buffer_size']}/{50000}")
        
        # Update plots
        df = pd.DataFrame(all_metrics)
        
        # Plot 1: Scores
        ax1.clear()
        ax1.plot(df["Tournament"], df["AgentScore"], label="DQN Agent", linewidth=2.5, color='#4A90E2', marker='o', markersize=3)
        ax1.plot(df["Tournament"], df["MaxScore"], label="Winner", linewidth=2, color='#F5A623', linestyle='--', marker='s', markersize=3)
        ax1.plot(df["Tournament"], df["MeanScore"], label="Mean", linewidth=1.5, color='#7ED321', linestyle=':', alpha=0.7)
        ax1.fill_between(df["Tournament"], df["AgentScore"], df["MaxScore"], alpha=0.15, color='orange')
        ax1.set_xlabel("Tournament", fontweight='bold')
        ax1.set_ylabel("Score", fontweight='bold')
        ax1.set_title("DQN Agent Performance", fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Plot 2: Epsilon and Cooperation
        ax2.clear()
        ax2_twin = ax2.twinx()
        ax2.plot(df["Tournament"], df["Epsilon"], label="Epsilon", color='red', linewidth=2)
        ax2_twin.plot(df["Tournament"], df["CoopRate"], label="Cooperation Rate", color='green', linewidth=2)
        ax2.set_xlabel("Tournament", fontweight='bold')
        ax2.set_ylabel("Epsilon", color='red', fontweight='bold')
        ax2_twin.set_ylabel("Cooperation Rate", color='green', fontweight='bold')
        ax2.set_title("Exploration vs Exploitation", fontweight='bold')
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        ax2.grid(alpha=0.3)
        
        # Plot 3: Loss
        ax3.clear()
        if len(df["AvgLoss"]) > 1:
            ax3.plot(df["Tournament"], df["AvgLoss"], label="Avg Loss (100 steps)", color='purple', linewidth=2)
            ax3.set_xlabel("Tournament", fontweight='bold')
            ax3.set_ylabel("Loss", fontweight='bold')
            ax3.set_title("Training Loss", fontweight='bold')
            ax3.legend()
            ax3.grid(alpha=0.3)
        
        # Plot 4: Win Statistics
        ax4.clear()
        win_rate = [first_place_count / i if i > 0 else 0 for i in range(1, t+1)]
        top3_rate = [top3_count / i if i > 0 else 0 for i in range(1, t+1)]
        ax4.plot(range(1, t+1), win_rate, label="Win Rate", color='gold', linewidth=2.5)
        ax4.plot(range(1, t+1), top3_rate, label="Top 3 Rate", color='silver', linewidth=2.5)
        ax4.set_xlabel("Tournament", fontweight='bold')
        ax4.set_ylabel("Rate", fontweight='bold')
        ax4.set_title("Win Statistics", fontweight='bold')
        ax4.set_ylim(0, 1)
        ax4.legend()
        ax4.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.pause(0.1)
        
        # Save model periodically
        if t % 10 == 0:
            agent.save()
        
        time.sleep(0.05)
    
    plt.ioff()
    plt.show()
    
    # Final save
    agent.save()
    
    # Show final summary
    if visualize and ui:
        ui.show_final_summary(results, {s.name(): s.__doc__ or "" for s in strategies}, agent=agent)
    
    # Save metrics
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    df_final = pd.DataFrame(all_metrics)
    df_final.to_csv(f"logs/dqn_training_metrics_{timestamp}.csv", index=False)
    
    # Print summary
    print("\n" + "="*70)
    print("DQN TRAINING SUMMARY".center(70))
    print("="*70)
    print(f"\n{'PERFORMANCE':-^70}")
    print(f"  Final Score:              {df_final['AgentScore'].iloc[-1]:>8}")
    print(f"  Best Score:               {df_final['AgentScore'].max():>8}")
    print(f"  Avg Score (last 20):      {df_final['AgentScore'].iloc[-20:].mean():>8.1f}")
    
    print(f"\n{'RANKING':-^70}")
    print(f"  Final Rank:               {df_final['AgentRank'].iloc[-1]:>8}")
    print(f"  Best Rank:                {df_final['AgentRank'].min():>8}")
    print(f"  Avg Rank:                 {df_final['AgentRank'].mean():>8.1f}")
    
    print(f"\n{'WIN STATS':-^70}")
    print(f"  1st Place:                {first_place_count:>8}/{n_tournaments} ({first_place_count/n_tournaments:>6.1%})")
    print(f"  Top 3:                    {top3_count:>8}/{n_tournaments} ({top3_count/n_tournaments:>6.1%})")
    
    print(f"\n{'LEARNING':-^70}")
    print(f"  Final Epsilon:            {stats['epsilon']:>8.4f}")
    print(f"  Final Coop Rate:          {stats['cooperation_rate']:>7.1%}")
    print(f"  Buffer Size:              {stats['buffer_size']:>8}")
    print(f"  Final Avg Loss:           {stats['avg_loss']:>8.4f}")
    
    print("\n" + "="*70)
    
    return all_metrics


if __name__ == "__main__":
    # Train for 200 tournaments
    train_dqn_agent(n_tournaments=100, rounds_per_match=50, visualize=False)