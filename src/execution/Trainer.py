import numpy as np
import torch
from typing import Tuple, List, Dict, Any

from src.networks.DQN import DQN


class Trainer:
    """Helper class for running DQN training with reproducible seeds and hyperparameter sweeps.

    Methods:
      - train_dqn(dqn): Run a single DQN training run.
      - train_dqn_hyperparameter_sweep(...): Run training across multiple hyperparameter settings
        for sensitivity analysis.

    Notes on shapes:
      - DQN.train returns two 1-D numpy arrays: (n_points,) for means and stds of evaluations.
    """
    def __init__(self, train_seed: int):
        self.train_seed = train_seed

    def train_dqn(self, dqn: DQN) -> Tuple[np.ndarray, np.ndarray]:
        """Run a full DQN training run.

        Args:
            dqn: initialized DQN object
        Returns:
            Tuple of (eval_results_means, eval_results_stds) both numpy arrays with shape (n_points,)
        """
        self.set_seed(self.train_seed)
        dqn.reset()
        result_mean, result_std = dqn.train()
        print(result_mean)
        return result_mean, result_std

    def train_dqn_hyperparameter_sweep(
        self,
        dqn: DQN,
        hyperparameter_list: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run DQN training across multiple hyperparameter settings.

        Returns:
            A tuple containing:
            - all_results: List of result dicts for each hyperparameter set.
            - best_hyperparams: The set of hyperparameters that achieved the highest final reward.
        """

        all_results = []
        best_reward = -float('inf')
        best_hyperparams = None

        for hyperparams in hyperparameter_list:
            print(f"Training with hyperparameters: {hyperparams}")

            for param, value in hyperparams.items():
                setattr(dqn.args, param, value)
            result_mean, result_std = self.train_dqn(dqn)

            # Use the last evaluation mean as the performance metric
            final_reward = result_mean[-1] if len(result_mean) > 0 else -float('inf')

            if final_reward > best_reward:
                best_reward = final_reward
                best_hyperparams = hyperparams

            all_results.append({
                "hyperparameters": hyperparams,
                "eval_means": result_mean,
                "eval_stds": result_std,
            })

        return all_results, best_hyperparams

    @staticmethod
    def set_seed(seed: int) -> None:
        """Set random seeds for reproducibility.

        Args:
            seed: The seed value to use for torch, cuda, and numpy.
        """
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)