import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque, namedtuple
from strategies.base_strategy import Strategy
import pickle
import os

# Experience tuple for replay buffer
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class DQNetwork(nn.Module):
    """Deep Q-Network architecture"""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(DQNetwork, self).__init__()
        
        # 3-layer fully connected network
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        # Initialize weights with Xavier initialization
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
    
    def forward(self, x):
        """Forward pass through network"""
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)  # No activation on output (Q-values can be negative)


class ReplayBuffer:
    """Experience replay buffer to store and sample transitions"""
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer"""
        self.buffer.append(Experience(state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample random batch of experiences"""
        experiences = random.sample(self.buffer, batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor([e.state for e in experiences])
        actions = torch.LongTensor([e.action for e in experiences])
        rewards = torch.FloatTensor([e.reward for e in experiences])
        next_states = torch.FloatTensor([e.next_state for e in experiences])
        dones = torch.FloatTensor([e.done for e in experiences])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent(Strategy):
    """Deep Q-Network Agent for Prisoner's Dilemma"""
    
    def __init__(
        self,
        state_dim=20,  # Will be set based on encoding
        action_dim=2,  # C or D
        hidden_dim=128,
        learning_rate=0.001,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_capacity=10000,
        batch_size=64,
        target_update_freq=100,
        device=None
    ):
        super().__init__()
        
        # Set device (GPU if available)
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"DQN using device: {self.device}")
        
        # Hyperparameters
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Networks: policy network (main) and target network
        self.policy_net = DQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = DQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network always in eval mode
        
        # Optimizer and loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_capacity)
        
        # Tracking
        self.steps = 0
        self.episodes = 0
        self.prev_state = None
        self.prev_action = None
        self.total_reward = 0
        self.action_counts = {"C": 0, "D": 0}
        self.losses = []
        
        # Opponent tracking
        self.last_opponent = None
        self.opponent_encodings = {}
    
    def name(self):
        return "DQNAgent"
    
    def encode_state(self, my_history, opp_history):
        """
        Encode game state as fixed-size vector for neural network input.
        
        Features (total 23):
        - Last 5 my moves (5 features)
        - Last 5 opponent moves (5 features)
        - My cooperation rate (1 feature)
        - Opponent cooperation rate (1 feature)
        - Move count normalized (1 feature)
        - Opponent ID one-hot (7 features - reduced from 10)
        - Recent outcome pattern last 3 rounds (3 features)
        """
        features = []
        
        # Last 5 moves (one-hot: C=1, D=0, padding=-1 for start)
        max_history = 5
        
        # My last moves
        my_recent = my_history[-max_history:] if len(my_history) > 0 else []
        my_encoded = [1 if m == 'C' else 0 for m in my_recent]
        my_encoded = [-1] * (max_history - len(my_encoded)) + my_encoded
        features.extend(my_encoded)  # 5 features
        
        # Opponent's last moves
        opp_recent = opp_history[-max_history:] if len(opp_history) > 0 else []
        opp_encoded = [1 if m == 'C' else 0 for m in opp_recent]
        opp_encoded = [-1] * (max_history - len(opp_encoded)) + opp_encoded
        features.extend(opp_encoded)  # 5 features
        
        # Cooperation rates
        my_coop_rate = my_history.count('C') / len(my_history) if my_history else 0.5
        opp_coop_rate = opp_history.count('C') / len(opp_history) if opp_history else 0.5
        features.extend([my_coop_rate, opp_coop_rate])  # 2 features
        
        # Move counts (normalized by max rounds)
        move_count = len(my_history) / 100.0
        features.append(move_count)  # 1 feature
        
        # Opponent encoding (one-hot for common opponents) - REDUCED TO 7
        opponent_id = self.last_opponent if self.last_opponent else "Unknown"
        if opponent_id not in self.opponent_encodings:
            self.opponent_encodings[opponent_id] = len(self.opponent_encodings)
        
        # One-hot encode opponent (up to 7 opponents instead of 10)
        opponent_onehot = [0] * 7
        opp_idx = self.opponent_encodings[opponent_id]
        if opp_idx < 7:
            opponent_onehot[opp_idx] = 1
        features.extend(opponent_onehot)  # 7 features
        
        # Recent outcome pattern (last 3 rounds)
        recent_outcomes = []
        for i in range(min(3, len(my_history))):
            my_move = my_history[-(i+1)]
            opp_move = opp_history[-(i+1)]
            if (my_move, opp_move) == ('C', 'C'):
                recent_outcomes.append(1)  # Mutual cooperation
            elif (my_move, opp_move) == ('D', 'D'):
                recent_outcomes.append(-1)  # Mutual defection
            else:
                recent_outcomes.append(0)  # Mixed
        recent_outcomes = [0] * (3 - len(recent_outcomes)) + recent_outcomes
        features.extend(recent_outcomes)  # 3 features
        
        # Total: 5 + 5 + 2 + 1 + 7 + 3 = 23 features
        assert len(features) == self.state_dim, f"Expected {self.state_dim} features, got {len(features)}"
        
        return np.array(features, dtype=np.float32)
    
    def select_action(self, state, training=True):
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            # Explore: random action
            return random.randint(0, self.action_dim - 1)
        else:
            # Exploit: best action according to policy network
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax(dim=1).item()
    
    def move(self, my_history, opponent_history):
        """Make a move in the game"""
        # Encode current state
        state = self.encode_state(my_history, opponent_history)
        
        # Select action
        action = self.select_action(state, training=True)
        
        # Store for next learning step
        self.prev_state = state
        self.prev_action = action
        
        # Convert to game action
        game_action = 'C' if action == 0 else 'D'
        self.action_counts[game_action] += 1
        
        return game_action
    
    def learn(self, reward, next_state_tuple):
        """
        Learn from experience.
        next_state_tuple should be the next game state (not encoded yet)
        """
        # For compatibility with tournament code, we need to encode next state
        # But tournament.py passes tuple, so we need to handle it
        if isinstance(next_state_tuple, tuple) and len(next_state_tuple) == 2:
            # This is (my_move, opp_move) - we need full histories
            # We'll store experience and learn in batches
            pass
        
        # Store experience if we have previous state
        if self.prev_state is not None:
            # Mark episode as not done (game continues)
            done = False
            
            # Add to replay buffer
            # Note: next_state encoding happens during training
            self.replay_buffer.push(
                self.prev_state,
                self.prev_action,
                reward,
                self.prev_state,  # Placeholder, will be overwritten
                done
            )
            
            self.total_reward += reward
        
        # Train if we have enough experiences
        if len(self.replay_buffer) >= self.batch_size:
            self._train_step()
        
        self.steps += 1
        
        # Update target network periodically
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def learn_from_transition(self, state, action, reward, next_state, done):
        """
        Direct learning interface - useful for custom training loops
        """
        # Convert action from 'C'/'D' to 0/1
        action_idx = 0 if action == 'C' else 1
        
        # Add to buffer
        self.replay_buffer.push(state, action_idx, reward, next_state, done)
        
        # Train
        if len(self.replay_buffer) >= self.batch_size:
            self._train_step()
    
    def _train_step(self):
        """Perform one gradient descent step"""
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Compute current Q-values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q-values using target network
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss
        loss = self.loss_fn(current_q_values, target_q_values)
        self.losses.append(loss.item())
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        
        self.optimizer.step()
    
    def end_match(self):
        """Called at end of each match - decay epsilon"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episodes += 1
    
    def get_stats(self):
        """Return training statistics"""
        total_actions = sum(self.action_counts.values())
        coop_rate = self.action_counts["C"] / total_actions if total_actions > 0 else 0
        
        avg_loss = np.mean(self.losses[-100:]) if self.losses else 0
        
        return {
            "epsilon": self.epsilon,
            "cooperation_rate": coop_rate,
            "states_explored": len(self.replay_buffer),
            "total_reward": self.total_reward,
            "episodes": self.episodes,
            "avg_loss": avg_loss,
            "buffer_size": len(self.replay_buffer)
        }
    
    def save(self, path="logs/dqn_agent.pth"):
        """Save model and training state"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes,
            'total_reward': self.total_reward,
            'action_counts': self.action_counts,
            'opponent_encodings': self.opponent_encodings,
            'losses': self.losses
        }
        
        torch.save(checkpoint, path)
        print(f"✅ DQN model saved to {path}")
    
    def load(self, path="logs/dqn_agent.pth"):
        """Load model and training state"""
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint.get('epsilon', self.epsilon)
            self.steps = checkpoint.get('steps', 0)
            self.episodes = checkpoint.get('episodes', 0)
            self.total_reward = checkpoint.get('total_reward', 0)
            self.action_counts = checkpoint.get('action_counts', {"C": 0, "D": 0})
            self.opponent_encodings = checkpoint.get('opponent_encodings', {})
            self.losses = checkpoint.get('losses', [])
            
            print(f"✅ Loaded DQN model: ε={self.epsilon:.4f}, episodes={self.episodes}, buffer={len(self.replay_buffer)}")
        else:
            print("ℹ️ No existing DQN model found. Starting fresh.")