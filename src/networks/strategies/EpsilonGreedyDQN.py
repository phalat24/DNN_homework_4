import numpy as np
from typing import Any, Union
import torch

from src.networks.DQN import DQN


class EpsilonGreedyDQN(DQN):
  """Epsilon-greedy exploration strategy built on top of `DQN`.

  Behavior and shapes:
    - `states` argument accepted by `explore` can be a numpy array or torch.Tensor with shape
      (n_envs, state_dim).
    - `explore` returns a numpy.ndarray of shape (n_envs,) containing integer actions.

  Attributes:
    - epsilon: probability of choosing a random action per environment.
  """
  def __init__(self, args: Any, epsilon: float = 0.1) -> None:
    super(EpsilonGreedyDQN, self).__init__(args)
    self.epsilon = float(epsilon)  # exploration probability

  def explore(self, states: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
      """Return actions selected with epsilon-greedy policy.

      Args:
        states: array-like or tensor with shape (n_envs, state_dim). If numpy array, it will be
                converted to a torch.Tensor and moved to `self.args.device` before being passed
                to the Q-network.

      Returns:
        numpy.ndarray of shape (n_envs,) with integer actions in [0, action_dim).
      """
      # Ensure we pass a torch.Tensor to `get_greedy_action`, which expects one
      if isinstance(states, np.ndarray):
        states_tensor = torch.tensor(states).to(getattr(self.args, "device", "cpu"))
      else:
        # assume it's already a torch.Tensor
        states_tensor = states.to(getattr(self.args, "device", "cpu"))

      greedy_actions = self.get_greedy_action(states_tensor)
      # greedy_actions is expected to be a numpy.ndarray of shape (n_envs,)

      random_actions = np.random.randint(self.args.action_dim, size=self.args.n_seeds)

      explore_mask = np.random.random(self.args.n_seeds) < self.epsilon
      final_actions = np.where(explore_mask, random_actions, greedy_actions)

      return final_actions

  def reset(self) -> None:
      super(EpsilonGreedyDQN, self).reset()
      if hasattr(self.args, "epsilon"):
          self.epsilon = float(self.args.epsilon)
