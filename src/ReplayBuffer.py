import numpy as np
import torch
from typing import Any, Tuple


class ReplayBuffer:
  """Fixed-size replay buffer storing parallel transitions for vectorized envs.

  The buffer stores transitions collected from `n_seeds` parallel environments.
  Stored numpy array shapes (for N = args.buffer_size):
    - states: (N, n_seeds, state_dim)  dtype=float32
    - actions: (N, n_seeds)            dtype=int64
    - rewards: (N, n_seeds)            dtype=float32
    - next_states: (N, n_seeds, state_dim)
    - terminals: (N, n_seeds)          dtype=int64 (0/1)

  Methods return torch tensors placed on `args.device` with shapes:
    - sample(): (batch_size, n_seeds, state_dim), (batch_size, n_seeds), ...
  """
  def __init__(self, args: Any):
    self.states = np.zeros((args.buffer_size, args.n_seeds, args.state_dim), dtype = np.float32)
    self.actions = np.zeros((args.buffer_size, args.n_seeds), dtype = np.int64)
    self.rewards = np.zeros((args.buffer_size, args.n_seeds), dtype = np.float32)
    self.next_states = np.zeros((args.buffer_size, args.n_seeds, args.state_dim), dtype = np.float32)
    self.terminals = np.zeros((args.buffer_size, args.n_seeds), dtype = np.int64)
    self.idx = 0
    self.current_size = 0
    self.args = args

  def add(self, state: np.ndarray, action: np.ndarray, reward: np.ndarray, next_state: np.ndarray, terminal: np.ndarray) -> None:
    """Add a single time-step of transitions for all parallel environments.

    Args:
      state: array with shape (n_seeds, state_dim)
      action: array with shape (n_seeds,)
      reward: array with shape (n_seeds,)
      next_state: array with shape (n_seeds, state_dim)
      terminal: array with shape (n_seeds,) (0/1)
    """
    if self.current_size < self.args.buffer_size:
      self.current_size += 1
    self.states[self.idx, :, :] = state
    self.actions[self.idx, :] = action
    self.rewards[self.idx, :] = reward
    self.next_states[self.idx, :, :] = next_state
    self.terminals[self.idx, :] = terminal
    self.idx = (self.idx + 1) % self.args.buffer_size

  def sample(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a minibatch of transitions as torch tensors on `args.device`.

    Returns:
      states: tensor of shape (batch_size, n_seeds, state_dim)
      actions: tensor of shape (batch_size, n_seeds)
      rewards: tensor of shape (batch_size, n_seeds)
      next_states: tensor of shape (batch_size, n_seeds, state_dim)
      terminals: tensor of shape (batch_size, n_seeds)
    """
    sample_idxs = np.random.permutation(self.current_size)[:self.args.batch_size]
    states = torch.from_numpy(self.states[sample_idxs]).to(self.args.device)
    actions = torch.from_numpy(self.actions[sample_idxs]).to(self.args.device)
    rewards = torch.from_numpy(self.rewards[sample_idxs]).to(self.args.device)
    next_states = torch.from_numpy(self.next_states[sample_idxs]).to(self.args.device)
    terminals = torch.from_numpy(self.terminals[sample_idxs]).to(self.args.device)

    return states, actions, rewards, next_states, terminals
