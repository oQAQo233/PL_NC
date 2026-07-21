import pickle
import sys
import matplotlib.pyplot as plt
import numpy as np

def load_all_records(file):
    records = []
    with open(file, "rb") as f:
        while True:
            try:
                records.append(pickle.load(f))
            except EOFError:
                break
    return records

def main():
    if len(sys.argv) != 2:
        print("Usage: python plot_nc.py nc_file")
        sys.exit(1)

    file = sys.argv[1]
    records = load_all_records(file)

    tasks = [r[0] for r in records]
    nc1 = [r[1] for r in records]
    nc2 = [r[2] for r in records]
    nc3 = [r[3] for r in records]
    nc4 = [r[4] for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    axes[0].plot(tasks, nc1, marker="o")
    axes[0].set_title("NC1")
    axes[0].set_xlabel("Task")
    axes[0].set_ylabel("Value")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(tasks, nc2, marker="o")
    axes[1].set_title("NC2")
    axes[1].set_xlabel("Task")
    axes[1].set_ylabel("Value")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    axes[2].plot(tasks, nc3, marker="o")
    axes[2].set_title("NC3")
    axes[2].set_xlabel("Task")
    axes[2].set_ylabel("Value")
    axes[2].grid(True, linestyle="--", alpha=0.6)

    axes[3].plot(tasks, nc4, marker="o")
    axes[3].set_title("NC4")
    axes[3].set_xlabel("Task")
    axes[3].set_ylabel("Value")
    axes[3].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("nc02.png", dpi=300)
    print("Saved plot to nc02.png")

if __name__ == "__main__":
    main()
