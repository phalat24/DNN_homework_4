import numpy as np
import torch
from typing import Any, Union

from src.networks.strategies.EpsilonGreedyWithAnnealingDQN import EpsilonGreedyWithAnnealingDQN


class MaxBoltzmannDQN(EpsilonGreedyWithAnnealingDQN):
  """Max-Boltzmann exploration strategy.

  Combines greedy actions with Boltzmann (softmax) exploration.
  """
  def __init__(self, args: Any) -> None:
    super(MaxBoltzmannDQN, self).__init__(args)
    self.temperature = 0.1 # investigate sensitivity

  def explore(self, states: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Choose action using Max-Boltzmann strategy.

    Args:
      states: observation tensor or array of shape (n_envs, state_dim).
    Returns:
      Numpy array of actions of shape (n_seeds,).
    """
    if isinstance(states, np.ndarray):
      states_tensor = torch.tensor(states).to(self.args.device)
    else:
      states_tensor = states.to(self.args.device)

    with torch.no_grad():
      greedy_action = self.get_greedy_action(states_tensor)

      q_values = self.q_net(states_tensor)
      probs = torch.softmax(q_values / self.temperature, dim=-1).cpu().numpy()

      boltzmann_action = np.array([np.random.choice(len(p), p=p) for p in probs])

    explore_mask = np.random.random(self.args.n_seeds) < self.epsilon
    return np.where(explore_mask, boltzmann_action, greedy_action)