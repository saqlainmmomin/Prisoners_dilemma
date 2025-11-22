import random
import numpy as np
import pickle
import os
from strategies.base_strategy import Strategy


class LearningAgent(Strategy):
    def __init__(self, alpha=0.16, gamma=0.97, epsilon=0.3, epsilon_min=0.001, epsilon_decay=0.998):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = {}
        self.prev_state = None
        self.prev_action = None
        self.last_opponent = None
        
        # Metrics
        self.total_reward = 0
        self.action_counts = {"C": 0, "D": 0}

    def name(self):
        return "LearningAgent"

    def get_state(self, my_history, opp_history):
        """Expanded state: last 2 moves + opponent cooperation rate + opponent ID"""
        if not my_history:
            return ("Start", self.last_opponent or "Unknown", 0.5)
        
        # Last 2 moves each (or pad with None)
        my_last_2 = tuple(my_history[-2:]) if len(my_history) >= 2 else (None,) + tuple(my_history[-1:])
        opp_last_2 = tuple(opp_history[-2:]) if len(opp_history) >= 2 else (None,) + tuple(opp_history[-1:])
        
        # Opponent cooperation rate (binned)
        opp_coop_rate = opp_history.count("C") / len(opp_history) if opp_history else 0.5
        opp_coop_bin = round(opp_coop_rate * 4) / 4  # Bin to 0, 0.25, 0.5, 0.75, 1.0
        
        # Include opponent identity
        opponent_id = self.last_opponent or "Unknown"
        
        return (my_last_2, opp_last_2, opp_coop_bin, opponent_id)

    def select_action(self, state):
        """Epsilon-greedy with fallback initialization"""
        if state not in self.q_table:
            self.q_table[state] = [3.0, 1.0]  # Optimistic initialization: favor cooperation
        
        if random.random() < self.epsilon:
            return random.choice(["C", "D"])
        
        return "C" if self.q_table[state][0] >= self.q_table[state][1] else "D"

    def update_q(self, reward, next_state):
        """Standard Q-learning update"""
        if self.prev_state is None:
            return

        if next_state not in self.q_table:
            self.q_table[next_state] = [3.0, 1.0]

        a_idx = 0 if self.prev_action == "C" else 1
        best_next = max(self.q_table[next_state])
        old = self.q_table[self.prev_state][a_idx]
        
        # Q-learning update
        self.q_table[self.prev_state][a_idx] = old + self.alpha * (
            reward + self.gamma * best_next - old
        )
        
        self.total_reward += reward

    def move(self, my_history, opponent_history):
        state = self.get_state(my_history, opponent_history)
        action = self.select_action(state)
        
        self.prev_state = state
        self.prev_action = action
        self.action_counts[action] += 1
        
        return action

    def learn(self, reward, next_state):
        self.update_q(reward, next_state)

    def end_match(self):
        """Called after each match—decay exploration"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path="logs/learning_agent_q.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "q_table": self.q_table,
            "epsilon": self.epsilon,
            "total_reward": self.total_reward,
            "action_counts": self.action_counts
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path="logs/learning_agent_q.pkl"):
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.q_table = data.get("q_table", {})
            self.epsilon = data.get("epsilon", self.epsilon)
            self.total_reward = data.get("total_reward", 0)
            self.action_counts = data.get("action_counts", {"C": 0, "D": 0})
            print(f"✅ Loaded Q-table: {len(self.q_table)} states, ε={self.epsilon:.3f}")
        else:
            print("ℹ️ No existing Q-table found. Starting fresh.")

    def get_stats(self):
        """Return diagnostic info"""
        total_actions = sum(self.action_counts.values())
        coop_rate = self.action_counts["C"] / total_actions if total_actions > 0 else 0
        return {
            "states_explored": len(self.q_table),
            "epsilon": self.epsilon,
            "cooperation_rate": coop_rate,
            "total_reward": self.total_reward
        }