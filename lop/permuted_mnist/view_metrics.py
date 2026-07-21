import pickle
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch

def main():
    if len(sys.argv) != 2:
        print("Usage: python plot_metrics_subplots.py data_file.pkl")
        sys.exit(1)

    file = sys.argv[1]
    with open(file, "rb") as f:
        data = pickle.load(f)

    num_tasks = data['ranks'].shape[0]
    x = np.arange(num_tasks)

    metrics = ["ranks", "effective_ranks", "approximate_ranks",
               "abs_approximate_ranks", "dead_neurons", "weight_mag_sum"]

    fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True)
    axes = axes.flatten()

    for i, key in enumerate(metrics):
        if key not in data:
            continue
        arr = data[key]
        if isinstance(arr, torch.Tensor):
            arr = arr.numpy()
        if key == "weight_mag_sum":
            arr = arr.reshape(num_tasks, -1).mean(axis=1)  # fix shape mismatch
        elif arr.ndim > 1:
            arr = arr.mean(axis=tuple(range(1, arr.ndim)))
        axes[i].plot(x, arr, label=key, color="C0")
        axes[i].set_title(key)
        axes[i].grid(True, linestyle="--", alpha=0.6)
        axes[i].legend()

    for j in range(len(metrics), len(axes)):
        fig.delaxes(axes[j])  # remove unused subplots

    axes[-2].set_xlabel("Task Index")
    axes[-1].set_xlabel("Task Index")
    fig.suptitle("Matrix Indicators Across Tasks", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig("metrics02.png", dpi=300)
    print("Saved plot to metrics02.png")

if __name__ == "__main__":
    main()
