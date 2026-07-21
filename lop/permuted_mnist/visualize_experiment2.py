#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import matplotlib.pyplot as plt
import argparse
from matplotlib.ticker import MaxNLocator
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Configure fonts
plt.rcParams["font.family"] = ["Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False  


def plot_available_data(pickle_path, save_dir):
    print("\n=== Starting data processing ===")
    
    # Check file existence
    print(f"1. Checking input file: {pickle_path}")
    if not os.path.exists(pickle_path):
        print(f"ERROR: File not found")
        return
    print("   File exists")

    # Load data
    print("2. Loading data...")
    try:
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        print(f"   Loaded data. Type: {type(data)}")
    except Exception as e:
        print(f"ERROR: Load failed: {str(e)}")
        return

    # Validate data structure
    print("3. Validating data...")
    if not isinstance(data, dict):
        print(f"ERROR: Data is not a dictionary")
        return
    
    available_keys = list(data.keys())
    print(f"   Available keys: {available_keys}")

    # Create output directory
    print(f"4. Preparing output directory: {save_dir}")
    try:
        os.makedirs(save_dir, exist_ok=True)
        abs_save_dir = os.path.abspath(save_dir)
        print(f"   Output directory: {abs_save_dir}")
    except Exception as e:
        print(f"ERROR: Directory creation failed: {str(e)}")
        return

    # Generate plots based on available keys
    print("5. Generating plots...")
    try:
        # Plot 1: Accuracies over iterations
        if 'accuracies' in data:
            plt.figure(figsize=(12, 6))
            plt.plot(data['accuracies'], alpha=0.7)
            plt.title('Accuracies Over Iterations')
            plt.xlabel('Iteration')
            plt.ylabel('Accuracy')
            plt.ylim(0, 1.05)
            plt.grid(True, linestyle='--', alpha=0.7)
            
            acc_path = os.path.join(abs_save_dir, 'accuracies_over_time.png')
            plt.savefig(acc_path, dpi=300)
            plt.close()
            print(f"   Saved accuracies plot: {acc_path}")
        else:
            print("   'accuracies' key not found - skipping accuracy plot")

        # Plot 2: Weight magnitude sum
        if 'weight_mag_sum' in data:
            plt.figure(figsize=(12, 6))
            plt.plot(data['weight_mag_sum'], color='purple', alpha=0.7)
            plt.title('Weight Magnitude Sum Over Iterations')
            plt.xlabel('Iteration')
            plt.ylabel('Weight Magnitude Sum')
            plt.grid(True, linestyle='--', alpha=0.7)
            
            weight_path = os.path.join(abs_save_dir, 'weight_magnitude_sum.png')
            plt.savefig(weight_path, dpi=300)
            plt.close()
            print(f"   Saved weight magnitude plot: {weight_path}")
        else:
            print("   'weight_mag_sum' key not found - skipping weight plot")

        # Plot 3: Rank metrics (4 subplots)
        rank_keys = ['ranks', 'effective_ranks', 'approximate_ranks', 'dead_neurons']
        available_rank_keys = [k for k in rank_keys if k in data]
        
        if available_rank_keys:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Neural Network Rank Metrics', fontsize=16)
            
            # Determine number of hidden layers from 'ranks' if available
            num_layers = 1
            if 'ranks' in data and hasattr(data['ranks'], 'shape'):
                num_layers = data['ranks'].shape[1]

            for i, key in enumerate(available_rank_keys):
                if i >= 4:  # Limit to 4 subplots
                    break
                ax = axes[i//2, i%2]
                # Plot each layer if data is 2D
                if hasattr(data[key], 'shape') and len(data[key].shape) == 2:
                    for layer in range(min(num_layers, 5)):  # Limit to 5 layers max
                        ax.plot(data[key][:, layer], label=f'Layer {layer+1}')
                else:
                    ax.plot(data[key], label=key)
                ax.set_title(key.replace('_', ' ').title())
                ax.set_xlabel('Measurement Step')
                ax.set_ylabel('Value')
                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.7)
            
            rank_path = os.path.join(abs_save_dir, 'rank_metrics.png')
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(rank_path, dpi=300)
            plt.close()
            print(f"   Saved rank metrics plot: {rank_path}")
        else:
            print("   No rank-related keys found - skipping rank plots")

        print("6. Plot generation complete")

    except Exception as e:
        print(f"ERROR: Plot generation failed: {str(e)}")
        return


def main():
    parser = argparse.ArgumentParser(description='Plot using available data keys')
    parser.add_argument('--task_end', type=str,
                        help='Path to data file',
                        default='/home/jxqi/PL_NC/lop/permuted_mnist/data/bp/std_net/0/0')
    parser.add_argument('--save_dir', type=str,
                        help='Directory to save plots',
                        default='./experiment_plots')
    
    args = parser.parse_args()
    plot_available_data(args.task_end, args.save_dir)


if __name__ == '__main__':
    main()
