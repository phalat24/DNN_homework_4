import gymnasium as gym
import numpy as np
import torch
from typing import Any, Tuple

from src.ReplayBuffer import ReplayBuffer
from src.Seeds import *
from src.networks.QNetwork import QNetwork
from src.parseArgs.ParseArgs import parse_args

class DQN:
  """Deep Q-Network trainer helper.

  Attributes:
    args: configuration object with expected attributes used throughout the class (see code usage).
    buffer: ReplayBuffer storing transitions (see `ReplayBuffer`).
    q_net: main QNetwork (policy) mapping states -> Q-values.
    q_target: target QNetwork used for stable updates.

  Notes on tensor/array shapes used by methods:
    - In evaluation: `state` is typically an array of shape (n_envs, state_dim). get_greedy_action accepts a torch.Tensor of shape (n_envs, state_dim) and returns an array of actions of shape (n_envs,).
    - In training updates: sampled `states`/`next_states` from the ReplayBuffer have shape (batch_size, n_envs, state_dim). Q-networks accept inputs with final-dimension == state_dim and return outputs with final-dimension == action_dim; after applying torch.max over dim=-1 the result has shape (batch_size, n_envs).
  """

  def __init__(self, args: parse_args) -> None:
    self.args = args
    self.discount = self.args.discount
    self.reset()
    self.annealing = False

  # Copying parameters of other DQN class by reference (for half epsion-greedy, half boltzmann task)
  def copy_reference(self, other: "DQN") -> None:
    self.buffer = other.buffer
    self.q_net = other.q_net
    self.q_target = other.q_target
    self.optimizer = other.optimizer

  # Annealing of epsilon and/or temperature
  def anneal(self, step: int) -> None:
    """(Optional) Update annealing schedules (epsilon/temperature) at a given step.

    Args:
      step: current training step (int)
    """
    pass

  # Greedy action
  def get_greedy_action(self, states: torch.Tensor) -> np.ndarray:
    """Return greedy actions for the provided states using the main Q-network.

    Args:
      states: torch.Tensor with shape (n_envs, state_dim) or generally (..., state_dim).
    Returns:
      numpy.ndarray of ints with shape (n_envs,) representing actions selected by argmax.
    """
    with torch.no_grad():
      action = torch.argmax(self.q_net(states), dim = -1).detach().cpu().numpy()
      return action

  # Exploration action choice
  def explore(self, states: torch.Tensor) -> np.ndarray:
    """Return exploratory actions. Current implementation chooses random discrete actions.

    Args:
      states: torch.Tensor of shape (n_envs, state_dim) (unused by current random policy but kept for API consistency).
    Returns:
      numpy.ndarray of ints with shape (n_envs,) with values in [0, action_dim).
    """
    # Random action choice
    action = np.random.randint(self.args.action_dim, size = self.args.n_seeds)
    return action

  # Update of the main critic
  def update(self) -> None:
    """Sample a batch from the replay buffer and perform one optimization step on the Q-network.

    Expected sampled tensor shapes (from ReplayBuffer.sample):
      - states: (batch_size, n_envs, state_dim)
      - actions: (batch_size, n_envs)
      - rewards: (batch_size, n_envs)
      - next_states: (batch_size, n_envs, state_dim)
      - terminals: (batch_size, n_envs)

    After passing next_states through q_target, q_next_states has shape (batch_size, n_envs) (max over action_dim).
    Targets and q_values are shaped (batch_size, n_envs) for MSE loss computation.
    """
    states, actions, rewards, next_states, terminals = self.buffer.sample()
    with torch.no_grad():
      q_next_states = torch.max(self.q_target(next_states), dim = -1)[0]
    ones_tensor = torch.ones_like(terminals).to(self.args.device)
    targets = rewards + (ones_tensor - terminals) * self.discount * q_next_states

    self.optimizer.zero_grad()
    q_values = self.q_net(states).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    loss = torch.mean((q_values - targets) ** 2)
    loss.backward()
    self.optimizer.step()
    self.last_loss = loss.item()

  # Update of the targer critic
  def update_target(self) -> None:
    """Copy parameters from the online Q-network to the target Q-network."""
    self.q_target.load_state_dict(self.q_net.state_dict())

  # Evaluation of the performance on test environments.
  def evaluate(self) -> Tuple[float, float]:
    """Evaluate current policy deterministically on vectorized eval envs.

    Returns:
      (mean_reward, std_reward) across the configured number of seeds/environments.

    Runtime shapes:
      - state: (n_envs, state_dim)
      - action: (n_envs,) returned by get_greedy_action
      - episode_reward: accumulated per-env rewards with shape (n_envs,)
    """
    eval_results = np.zeros(self.args.n_seeds)
    with torch.no_grad():
      eval_env = gym.make_vec(self.args.gym_id, num_envs = self.args.n_seeds, vectorization_mode="sync")
      eval_env.reset(seed = EVAL_SEED)
      for _ in range(self.args.n_evaluate_episodes):
        state, info = eval_env.reset()
        episode_reward = np.zeros(self.args.n_seeds)
        mask = np.ones(self.args.n_seeds)
        while np.sum(mask) > 0:
          action = self.get_greedy_action(torch.tensor(state).to(self.args.device))
          next_state, reward, terminal, truncated, _ = eval_env.step(action)
          episode_reward += mask * reward
          state = next_state
          mask *= (np.ones(self.args.n_seeds) - terminal) * (np.ones(self.args.n_seeds) - truncated)
        eval_results += episode_reward / self.args.n_evaluate_episodes
    return np.mean(eval_results), np.std(eval_results)

  # Resetting the algorithm
  def reset(self) -> None:
    self.buffer = ReplayBuffer(self.args)
    self.q_net = QNetwork(self.args).to(self.args.device) # main critic
    self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr = self.args.lr, eps = 1e-5)
    self.q_target = QNetwork(self.args).to(self.args.device) # target critic
    self.update_target()
    self.last_loss = 0.0

  # Training loop
  def train(self) -> Tuple[np.ndarray, np.ndarray]:
    """Run the main training loop.

    Returns:
      - eval_results_means: numpy array of evaluation means collected every eval_freq steps (shape (n_points,)).
      - eval_results_stds: numpy array of evaluation stds collected every eval_freq steps (shape (n_points,)).
    """
    eval_results_means = np.array([])
    eval_results_stds = np.array([])
    train_env = gym.make_vec(self.args.gym_id, num_envs = self.args.n_seeds, vectorization_mode="sync")
    state, info = train_env.reset(seed = TRAIN_SEED)
    mask = np.ones(self.args.n_seeds)
    for step in range(self.args.n_training_steps):
      action = self.explore(torch.tensor(state).to(self.args.device))
      if self.annealing:
        self.anneal(step)
      next_state, reward, terminal, truncated, _ = train_env.step(action)
      self.buffer.add(state, action, reward, next_state, terminal)
      state = next_state
      if step % self.args.eval_freq == 0:
          print(f"Training step: {step}")
          eval_mean, eval_std = self.evaluate()
          print(f"Eval mean: {eval_mean}; eval_std: {eval_std}")
          eval_results_means = np.append(eval_results_means, eval_mean)
          eval_results_stds = np.append(eval_results_stds, eval_std)
      if step >= self.args.init_steps:
        self.update()
        if step % self.args.target_update_freq == 0:
          self.update_target()
      mask *= (np.ones(self.args.n_seeds) - terminal) * (np.ones(self.args.n_seeds) - truncated)
      if np.sum(mask) == 0:
        state, info = train_env.reset()
        mask = np.ones(self.args.n_seeds)

    return eval_results_means, eval_results_stds

  def get_effective_step(self, step: int) -> int:
    """Get the effective training step, accounting for initial steps without updates.
    """
    return max(0, step - self.args.init_steps)