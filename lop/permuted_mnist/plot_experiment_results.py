# -*- coding: utf-8 -*-
import os
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from matplotlib import rcParams
import numpy as np

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
rcParams['figure.figsize'] = (10, 6)

def get_data_path():
    save_dir = '/home/jxqi/PL_NC/lop/permuted_mnist/data/bp/std_net/0/'
    file_0 = os.path.join(save_dir, '0.csv')
    file_0_0 = os.path.join(save_dir, '0_0.csv')
    for f in [file_0, file_0_0]:
        if not os.path.exists(f):
            pass
    return file_0, file_0_0

def plot_0_csv(file_0):
    df = pd.read_csv(file_0)
    task_idx = df['task_idx'].values
    save_dir = os.path.dirname(file_0)
    min_task = task_idx.min()
    max_task = task_idx.max()

    plt.figure()
    accuracy = df['recent_accuracy'].values
    plt.plot(task_idx, accuracy, color='#1f77b4', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Task Number', fontsize=12)
    plt.ylabel('Recent Accuracy', fontsize=12)
    plt.title('Accuracy vs Task Number', fontsize=14, fontweight='bold')
    
    plt.xticks(range(min_task, max_task + 1))
    y_min, y_max = accuracy.min(), accuracy.max()
    y_pad = (y_max - y_min) * 0.05
    plt.ylim(y_min - y_pad, y_max + y_pad)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '0_accuracy_vs_task.png'), dpi=300)
    plt.close()
    print("0_accuracy_vs_task.png")

    plt.figure()
    rank_cols = [col for col in df.columns if col.startswith('approx_rank_')]
    colors = ['#ff7f0e', '#2ca02c', '#d62728']
    labels = [f'Rank (Layer {i+1})' for i in range(len(rank_cols))]
    for i, (col, color, label) in enumerate(zip(rank_cols, colors, labels)):
        rank_data = df[col].values
        plt.plot(task_idx, rank_data, color=color, linewidth=2, label=label, marker='s', markersize=3)
    plt.xlabel('Task Number', fontsize=12)
    plt.ylabel('Approximate Rank', fontsize=12)
    plt.title('Approximate Rank of 3 Layers vs Task Number', fontsize=14, fontweight='bold')
    
    plt.xticks(range(min_task, max_task + 1))
    all_rank_data = df[rank_cols].values.flatten()
    y_min, y_max = all_rank_data.min(), all_rank_data.max()
    y_pad = (y_max - y_min) * 0.05
    plt.ylim(y_min - y_pad, y_max + y_pad)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '0_ranks_vs_task.png'), dpi=300)
    plt.close()
    print("0_ranks_vs_task.png")

    plt.figure()
    dead_cols = [col for col in df.columns if col.startswith('dead_neurons_')]
    labels = [f'Dead Neurons (Layer {i+1})' for i in range(len(dead_cols))]
    for i, (col, color, label) in enumerate(zip(dead_cols, colors, labels)):
        dead_data = df[col].values
        plt.plot(task_idx, dead_data, color=color, linewidth=2, label=label, marker='^', markersize=3)
    plt.xlabel('Task Number', fontsize=12)
    plt.ylabel('Number of Dead Neurons', fontsize=12)
    plt.title('Dead Neurons of 3 Layers vs Task Number', fontsize=14, fontweight='bold')
    
    plt.xticks(range(min_task, max_task + 1))
    all_dead_data = df[dead_cols].values.flatten()
    y_min, y_max = all_dead_data.min(), all_dead_data.max()
    y_pad = (y_max - y_min) * 0.05 if (y_max - y_min) != 0 else 1
    plt.ylim(y_min - y_pad, y_max + y_pad)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '0_dead_neurons_vs_task.png'), dpi=300)
    plt.close()
    print("0_dead_neurons_vs_task.png")

    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    axs = axs.flatten()
    nc_cols = ['nc1', 'nc2', 'nc3', 'nc4']
    nc_titles = ['NC1', 'NC2', 'NC3', 'NC4']
    nc_colors = ['#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    for i, (col, title, color, ax) in enumerate(zip(nc_cols, nc_titles, nc_colors, axs)):
        nc_data = df[col].values
        ax.plot(task_idx, nc_data, color=color, linewidth=2, marker='o', markersize=3)
        ax.set_xlabel('Task Number', fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(f'{title} vs Task Number', fontsize=12, fontweight='bold')
        
        ax.set_xticks(range(min_task, max_task + 1))
        y_min, y_max = nc_data.min(), nc_data.max()
        y_pad = (y_max - y_min) * 0.05
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '0_nc_values_vs_task.png'), dpi=300)
    plt.close()
    print("0_nc_values_vs_task.png")

def plot_0_0_csv(file_0_0, target_task):
    df = pd.read_csv(file_0_0)
    df_task = df[df['task_idx'] == target_task].copy()
    if df_task.empty:
        raise ValueError(f"{target_task} ")
    save_dir = os.path.dirname(file_0_0)
    mini_batch_size = 1
    df_task['sample_count'] = df_task['iter'] * mini_batch_size + 1

    sample_count = df_task['sample_count'].values
    nc1 = df_task['nc1'].values
    nc2 = df_task['nc2'].values
    nc3 = df_task['nc3'].values
    nc4 = df_task['nc4'].values
    accuracy = df_task['full_accuracy'].values

    fig, ax1 = plt.subplots(figsize=(12, 6))
    colors_nc = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    labels_nc = ['NC1', 'NC2', 'NC3', 'NC4']
    for data, color, label in zip([nc1, nc2, nc3, nc4], colors_nc, labels_nc):
        ax1.plot(sample_count, data, color=color, linewidth=2, label=label, marker='s', markersize=3)
    ax1.set_xlabel('Sample Count', fontsize=12)
    ax1.set_ylabel('NC Values', fontsize=12, color='#1f77b4')
    ax1.tick_params(axis='y', labelcolor='#1f77b4')

    all_nc_data = np.concatenate([nc1, nc2, nc3, nc4])
    y1_min, y1_max = all_nc_data.min(), all_nc_data.max()
    y1_pad = (y1_max - y1_min) * 0.05
    ax1.set_ylim(y1_min - y1_pad, y1_max + y1_pad)

    ax2 = ax1.twinx()
    ax2.plot(sample_count, accuracy, color='#1f77b4', linewidth=2, label='Full Accuracy', marker='o', markersize=3)
    ax2.set_ylabel('Full Accuracy', fontsize=12, color='#1f77b4')
    ax2.tick_params(axis='y', labelcolor='#1f77b4')

    y2_min, y2_max = accuracy.min(), accuracy.max()
    y2_pad = (y2_max - y2_min) * 0.05
    ax2.set_ylim(y2_min - y2_pad, y2_max + y2_pad)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)

    plt.title(f'Task {target_task}: NC Values & Accuracy vs Sample Count', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'0_0_task_{target_task}_nc_accuracy.png'), dpi=300)
    plt.close()
    print(f"0_0_task_{target_task}_nc_accuracy.png")

def main():
    parser = argparse.ArgumentParser(description='Plot experiment results from 0.csv and 0_0.csv')
    parser.add_argument('--mode', required=True, choices=['0', '0_0'],
                        help='Mode: "0" for plotting 0.csv; "0_0" for plotting 0_0.csv (need --task)')
    parser.add_argument('--task', type=int, help='Target task number for 0_0.csv (required when mode=0_0)')
    args = parser.parse_args()

    file_0, file_0_0 = get_data_path()

    if args.mode == '0':
        plot_0_csv(file_0)
    elif args.mode == '0_0':
        if args.task is None:
            raise ValueError('Mode "0_0" requires --task (target task number)')
        plot_0_0_csv(file_0_0, args.task)
    print("over!")

if __name__ == '__main__':
    main()
