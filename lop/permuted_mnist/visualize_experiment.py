import os
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from matplotlib.ticker import MaxNLocator



plt.rcParams["font.family"] = ["Arial", "Helvetica", "Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False  


def plot_task_end_data(csv_path, save_dir):
    
    if not os.path.exists(csv_path):
       
        return

   
    df = pd.read_csv(csv_path)
    
    os.makedirs(save_dir, exist_ok=True)

   
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('NC Metrics at Task Completion', fontsize=16)  

    nc_metrics = ['nc1', 'nc2', 'nc3', 'nc4']  
    for i, metric in enumerate(nc_metrics):
        ax = axes[i//2, i%2] 
        
        ax.plot(df['task_idx'], df[metric], marker='o', linestyle='-', markersize=4)
        ax.set_title(f'{metric} vs. Task Index') 
        ax.set_xlabel('Task Index')              
        ax.set_ylabel(metric)                    
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  
        ax.grid(True, linestyle='--', alpha=0.7)  

    plt.tight_layout(rect=[0, 0, 1, 0.96])  
    save_path = os.path.join(save_dir, 'nc_metrics_per_task.png')
    plt.savefig(save_path, dpi=300)  
    plt.close() 

    
    plt.figure(figsize=(12, 6))
    
    plt.plot(
        df['task_idx'], 
        df['recent_accuracy'], 
        marker='s', 
        color='orange', 
        linestyle='-', 
        markersize=4
    )
    plt.title('Average Accuracy at Task Completion')  
    plt.xlabel('Task Index')                          
    plt.ylabel('Average Accuracy')                    
    plt.ylim(0, 1.05)  
    plt.xaxis.set_major_locator(MaxNLocator(integer=True))  
    plt.grid(True, linestyle='--', alpha=0.7)  

    save_path = os.path.join(save_dir, 'recent_accuracy_per_task.png')
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    
    parser = argparse.ArgumentParser(description='Visualize task end data (0 file)')
    parser.add_argument(
        '--task_end', 
        type=str, 
        help='Path to task_end_file (CSV)',
        default='/home/jxqi/PL_NC/lop/permuted_mnist/data/bp/std_net/0/0'  
    )
    parser.add_argument(
        '--save_dir', 
        type=str, 
        help='Directory to save plots',
        default='./experiment_plots'  
    )
    args = parser.parse_args()

   
    plot_task_end_data(args.task_end, args.save_dir)


if __name__ == '__main__':
    main()