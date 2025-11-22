from game import IteratedPrisonersDilemma, PAYOFFS
import itertools
import csv
from datetime import datetime
import os


def run_tournament(strategies, rounds=50, visualize=False, strategy_descriptions=None, agent=None, tournament_num=None, ui=None):
    results = {s.name(): 0 for s in strategies}
    
    # --- Run full tournament ---
    for strat_A, strat_B in itertools.combinations(strategies, 2):
        game = IteratedPrisonersDilemma(strat_A, strat_B, rounds)
        scores, hist_A, hist_B = [0, 0], [], []
        
        # Set opponent id if agents support it
        if hasattr(strat_A, "last_opponent"):
            strat_A.last_opponent = type(strat_B).__name__
        if hasattr(strat_B, "last_opponent"):
            strat_B.last_opponent = type(strat_A).__name__
        
        for round_num in range(rounds):
            # Agents select moves based on current histories
            moveA = strat_A.move(hist_A, hist_B)
            moveB = strat_B.move(hist_B, hist_A)
            payoffA, payoffB = PAYOFFS[(moveA, moveB)]
            
            # Append moves to histories FIRST to create actual next state
            hist_A.append(moveA)
            hist_B.append(moveB)
            
            # --- Reward feedback for LearningAgents ---
            # Check agent type and use appropriate learning interface
            if hasattr(strat_A, "learn_from_transition"):
                # DQN agent - needs full state encoding
                state_A = strat_A.encode_state(hist_A[:-1], hist_B[:-1]) if len(hist_A) > 1 else strat_A.encode_state([], [])
                next_state_A = strat_A.encode_state(hist_A, hist_B)
                done_A = (round_num == rounds - 1)
                strat_A.learn_from_transition(state_A, moveA, payoffA, next_state_A, done_A)
            elif hasattr(strat_A, "learn") and hasattr(strat_A, "get_state"):
                # Tabular Q-learning agent
                next_state_A = strat_A.get_state(hist_A, hist_B)
                strat_A.learn(payoffA, next_state_A)
            
            if hasattr(strat_B, "learn_from_transition"):
                # DQN agent
                state_B = strat_B.encode_state(hist_B[:-1], hist_A[:-1]) if len(hist_B) > 1 else strat_B.encode_state([], [])
                next_state_B = strat_B.encode_state(hist_B, hist_A)
                done_B = (round_num == rounds - 1)
                strat_B.learn_from_transition(state_B, moveB, payoffB, next_state_B, done_B)
            elif hasattr(strat_B, "learn") and hasattr(strat_B, "get_state"):
                # Tabular Q-learning agent
                next_state_B = strat_B.get_state(hist_B, hist_A)
                strat_B.learn(payoffB, next_state_B)
            
            # Update running scores
            scores[0] += payoffA
            scores[1] += payoffB
            
            # Update UI visualization if enabled
            if visualize and ui:
                temp_results = dict(results)
                temp_results[strat_A.name()] = temp_results.get(strat_A.name(), 0) + scores[0]
                temp_results[strat_B.name()] = temp_results.get(strat_B.name(), 0) + scores[1]
                ui.draw_frame(temp_results, pair=(strat_A.name(), strat_B.name()), 
                            moveA=moveA, moveB=moveB, agent=agent, tournament_num=tournament_num,
                            frame_counter=round_num)
        
        # Allow agents to finalize per-match (decay epsilon, terminal update)
        if hasattr(strat_A, "end_match"):
            strat_A.end_match()
        if hasattr(strat_B, "end_match"):
            strat_B.end_match()
        
        results[strat_A.name()] += scores[0]
        results[strat_B.name()] += scores[1]
    
    # --- Sort and display ---
    sorted_results = sorted(results.items(), key=lambda x: -x[1])
    top5 = sorted_results[:5]
    
    print("\nTOURNAMENT DASHBOARD")
    print("-" * 60)
    for i, (name, score) in enumerate(top5, start=1):
        desc = (strategy_descriptions or {}).get(name, "No description available.")
        print(f"{i}. {name:25s} | Score: {score:5d}")
        print(f"   ↳ {desc}")
        print("-" * 60)
    
    # --- Append results to master log ---
    append_to_master_log(sorted_results)
    
    return results


def append_to_master_log(sorted_results):
    """Append each tournament's results to a single CSV file with timestamp."""
    os.makedirs("logs", exist_ok=True)
    file_path = "logs/tournament_history.csv"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Prepare rows
    rows = [(timestamp, name, score) for name, score in sorted_results]
    
    file_exists = os.path.isfile(file_path)
    with open(file_path, "a", newline="") as f:
        writer = csv.writer(f)
        # Write header only once
        if not file_exists:
            writer.writerow(["Timestamp", "Strategy", "Score"])
        writer.writerows(rows)
    
    print(f"\nTournament results appended to: {file_path}")