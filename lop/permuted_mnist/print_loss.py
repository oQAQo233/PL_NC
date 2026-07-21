import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ==================== 用户配置区域 ====================
csv_path = "/home/jxqi/PL_NC/lop/permuted_mnist/fashion_2/0_0.csv"          # 请修改为实际文件路径
threshold = 0.56                           # 准确率阈值
poly_degree = 1                            # 拟合多项式阶数（1为线性）
# ====================================================

def compute_threshold_epochs(csv_path, threshold):
    """
    读取 0_0.csv，计算每个任务达到阈值所需的记录行数，并转换为训练轮数（行数/2）
    返回：task_list (任务ID列表), epochs_list (对应所需轮数)
    """
    df = pd.read_csv(csv_path)
    df = df.sort_values(['task_idx', 'iter'])
    
    task_list = []
    epochs_list = []
    
    for task_idx, group in df.groupby('task_idx'):
        mask = group['full_accuracy'] >= threshold
        if mask.any():
            pos = mask.idxmax()
            record_count = (group.index <= pos).sum()
            epochs = record_count / 2.0
        else:
            epochs = np.nan
        
        task_list.append(task_idx)
        epochs_list.append(epochs)
    
    return task_list, epochs_list

def plot_bar_with_trend(task_list, epochs_list, output_path, poly_degree):
    """绘制柱状图，并叠加拟合趋势线"""
    # 过滤未达标任务（仅用于拟合）
    valid_mask = ~np.isnan(epochs_list)
    x_valid = np.array(task_list)[valid_mask]
    y_valid = np.array(epochs_list)[valid_mask]
    
    plt.figure(figsize=(12, 6))
    
    # 绘制柱状图（所有任务，包括未达标的显示为空）
    bars = plt.bar(task_list, epochs_list, color='steelblue', edgecolor='black', alpha=0.7, label='Epochs to threshold')
    
    # 在柱子上方显示数值（非NaN）
    for bar, e in zip(bars, epochs_list):
        if not np.isnan(e):
            plt.text(bar.get_x() + bar.get_width()/2., e + 0.1, f'{e:.1f}', 
                     ha='center', va='bottom', fontsize=8)
    
    # 绘制拟合趋势线（仅基于达标任务）
    if len(x_valid) >= poly_degree + 1:
        coeffs = np.polyfit(x_valid, y_valid, poly_degree)
        poly_func = np.poly1d(coeffs)
        # 连续折线覆盖所有任务x范围
        x_fit = np.linspace(min(task_list), max(task_list), 200)
        y_fit = poly_func(x_fit)
        plt.plot(x_fit, y_fit, 'r-', linewidth=2, label=f'Trend (deg={poly_degree})')
        # 可选：显示拟合方程（线性）
        if poly_degree == 1:
            eq_text = f"Trend: y = {coeffs[0]:.4f}x + {coeffs[1]:.4f}"
            plt.text(0.05, 0.95, eq_text, transform=plt.gca().transAxes, 
                     fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.xlabel('Task Index', fontsize=12)
    plt.ylabel(f'Training Epochs to Reach {threshold*100:.0f}% Accuracy', fontsize=12)
    plt.title('Epochs Required per Task to Reach Accuracy Threshold', fontsize=14)
    plt.xticks(task_list)
    
    # 设置纵轴刻度间隔为 0.5
    y_min, y_max = plt.ylim()
    y_min = max(0, y_min)  # 从0开始
    y_max = np.ceil(y_max / 0.5) * 0.5  # 向上取整到0.5的倍数
    plt.yticks(np.arange(y_min, y_max + 0.5, 0.5))
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
    print(f"图表已保存至: {output_path}")

if __name__ == "__main__":
    print(f"读取文件: {csv_path}")
    tasks, epochs = compute_threshold_epochs(csv_path, threshold)
    
    print("\n任务 | 达到阈值所需轮数")
    print("-" * 35)
    for t, e in zip(tasks, epochs):
        status = f"{e:.1f}" if not np.isnan(e) else "Never reached"
        print(f" {t:3d} | {status}")
    
    # 输出图片保存到与输入CSV相同的文件夹
    output_dir = os.path.dirname(csv_path)
    if not output_dir:
        output_dir = '.'
    output_image = os.path.join(output_dir, f"epochs_to_threshold_per_task.png")
    
    plot_bar_with_trend(tasks, epochs, output_image, poly_degree)