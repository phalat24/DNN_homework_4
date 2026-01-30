import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Sequence, Tuple, Any, Dict, List

from src.parseArgs.ParseArgs import parse_args


class Plotter:
    """Utility class for smoothing and plotting training/evaluation results.

    Usage:
      plotter = Plotter(args)
      plotter.plot_smooth(result_means, result_stds)

    Shapes and expectations:
      - result_means / result_stds: sequences of length n_points containing per-eval mean/std scalars.
      - Many plotting methods accept lists of such sequences for multi-curve plotting.
      - `eval_freq` is a scalar used to scale the x-axis: xs = np.arange(len(result_means)) * eval_freq.

    The constructor accepts an `args` object that may contain `eval_freq`.
    You can also pass `eval_freq` directly to the plotting methods.
    """

    def __init__(self, args: Optional[parse_args] = None, weight: float = 0.9, figsize: Tuple[float, float] = (12.8, 9.6), verbose: bool = False):
        self.args = args
        self.weight = float(weight)
        self.figsize = figsize
        self.verbose = bool(verbose)

    def smooth(self, data: Sequence[float], weight: Optional[float] = None) -> np.ndarray:
        """Apply exponential smoothing to a sequence of numbers.

        Args:
            data: sequence of numeric values (list/np.ndarray).
            weight: smoothing weight in [0,1). If None uses the instance weight.
        Returns:
            np.ndarray of smoothed values (same length as input).
        """
        if weight is None:
            weight = self.weight
        data_arr = np.asarray(data, dtype=float)
        if data_arr.size == 0:
            return data_arr
        smooth_data = np.copy(data_arr)
        for index in range(1, len(data_arr)):
            smooth_data[index] = smooth_data[index - 1] * weight + data_arr[index] * (1.0 - weight)
        return smooth_data

    def _get_eval_freq(self, eval_freq: Optional[float]) -> float:
        if eval_freq is not None:
            return float(eval_freq)
        if self.args is not None and hasattr(self.args, "eval_freq"):
            return float(getattr(self.args, "eval_freq"))
        raise ValueError("eval_freq must be provided either via args or as an argument to the method")

    def plot_smooth(self, result_means: Sequence[float], result_stds: Sequence[float], eval_freq: Optional[float] = None, color: str = "blue", label: str = "smoothed_rewards") -> None:
        """Plot a single smoothed curve with a shaded std band.

        Keeps behavior similar to the previous module-level function.

        Args:
          result_means: sequence of length n_points (per-eval mean reward scalars)
          result_stds: sequence of length n_points (per-eval std reward scalars)
          eval_freq: scalar frequency to multiply the x-axis indices by
        """
        result_means = np.asarray(result_means, dtype=float)
        result_stds = np.asarray(result_stds, dtype=float)

        if result_means.size == 0:
            if self.verbose:
                print("plot_smooth: no data to plot")
            return

        eval_freq = self._get_eval_freq(eval_freq)

        smooth_result_means = self.smooth(result_means)
        smooth_result_stds = self.smooth(result_stds)

        if self.verbose:
            print(smooth_result_means)
            print(smooth_result_stds)

        xs = np.arange(len(result_means)) * eval_freq
        if self.verbose:
            print(xs)

        plt.figure(figsize=self.figsize)
        plt.plot(xs, smooth_result_means, color=color)
        plt.fill_between(xs, smooth_result_means - smooth_result_stds, smooth_result_means + smooth_result_stds, alpha=0.2, label=label, color=color)
        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
        plt.tight_layout()
        plt.show()
        plt.clf()

    def plot_smooth_many(self, result_means_list: Sequence[Sequence[float]], result_stds_list: Sequence[Sequence[float]], names_list: Sequence[str], colours_list: Sequence[str], eval_freq: Optional[float] = None) -> None:
        """Plot multiple smoothed curves on the same figure.

        Each element in result_means_list should correspond to the same-indexed name and colour.

        Args:
          result_means_list: list of sequences (each length n_points)
          result_stds_list: list of sequences (each length n_points)
          names_list: list of labels for the legend
          colours_list: list of colours for each curve
          eval_freq: scalar frequency to multiply the x-axis indices by
        """
        eval_freq = self._get_eval_freq(eval_freq)

        plt.figure(figsize=self.figsize)
        for result_means, result_stds, name, colour in zip(result_means_list, result_stds_list, names_list, colours_list):
            result_means = np.asarray(result_means, dtype=float)
            result_stds = np.asarray(result_stds, dtype=float)
            if result_means.size == 0:
                if self.verbose:
                    print(f"plot_smooth_many: skipping empty series {name}")
                continue
            smooth_result_means = self.smooth(result_means)
            smooth_result_stds = self.smooth(result_stds)
            if self.verbose:
                print(smooth_result_means)
                print(smooth_result_stds)
            xs = np.arange(len(result_means)) * eval_freq
            if self.verbose:
                print(xs)
            plt.plot(xs, smooth_result_means, color=colour)
            plt.fill_between(xs, smooth_result_means - smooth_result_stds, smooth_result_means + smooth_result_stds, alpha=0.2, color=colour, label=f"smoothed_rewards_{name}")

        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
        plt.tight_layout()
        plt.show()
        plt.clf()

    def plot_results(self, result_mean: Sequence[float], result_std: Sequence[float]) -> None:
        self.plot_smooth(result_mean, result_std)

    def plot_results_many(self, result_means_list: Sequence[Sequence[float]], result_stds_list: Sequence[Sequence[float]], name_list: Sequence[str], colours_list: Sequence[str]) -> None:
        self.plot_smooth_many(result_means_list, result_stds_list, name_list, colours_list)

    def plot_sweep_results(self, all_results: List[Dict[str, Any]], eval_freq: Optional[float] = None) -> None:
        """Plot comparison curves from hyperparameter sweep results.

        Args:
            all_results: List of result dicts from train_dqn_hyperparameter_sweep.
            eval_freq: scalar frequency to multiply the x-axis indices by. If None, tries to get it from self.args.
        """
        eval_freq = self._get_eval_freq(eval_freq)
        colours = plt.cm.tab10.colors

        self.plot_smooth_many(
            result_means_list=[res["eval_means"] for res in all_results],
            result_stds_list=[res["eval_stds"] for res in all_results],
            names_list=[str(res["hyperparameters"]) for res in all_results],
            colours_list=[colours[i % len(colours)] for i in range(len(all_results))],
            eval_freq=eval_freq
        )


# Provide module-level convenience instance and function names for minimal refactor in existing code
_plotter_instance = None


def get_plotter():
    global _plotter_instance
    if _plotter_instance is None:
        _plotter_instance = Plotter()
    return _plotter_instance


def plot_results(result_mean, result_std):
    get_plotter().plot_results(result_mean, result_std)


def plot_results_many(result_means_list, result_stds_list, name_list, colours_list):
    get_plotter().plot_results_many(result_means_list, result_stds_list, name_list, colours_list)


def plot_sweep_results(all_results, eval_freq=None):
    get_plotter().plot_sweep_results(all_results, eval_freq)
