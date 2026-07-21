import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ==================== 用户配置区域 ====================
csv_path = "/home/jxqi/PL_NC/lop/permuted_mnist/12/0.csv"          # 请修改为实际文件路径
output_image = None                      # 若为None则自动保存到csv同目录下，文件名固定
# ====================================================

def plot_approx_rank_trend(csv_path, output_image=None):
    # 读取数据
    df = pd.read_csv(csv_path)
    
    # 提取任务索引和三层近似秩
    tasks = df['task_idx'].values
    rank1 = df['approx_rank_1'].values
    rank2 = df['approx_rank_2'].values
    rank3 = df['approx_rank_3'].values
    
    # 创建图形
    plt.figure(figsize=(12, 6))
    
    # 绘制原始折线
    plt.plot(tasks, rank1, marker='o', linestyle='-', linewidth=2, markersize=4, label='Hidden Layer 1')
    plt.plot(tasks, rank2, marker='s', linestyle='-', linewidth=2, markersize=4, label='Hidden Layer 2')
    plt.plot(tasks, rank3, marker='^', linestyle='-', linewidth=2, markersize=4, label='Hidden Layer 3')
    
    # 添加线性趋势线（基于所有点的一阶多项式拟合）
    for rank, label, color in zip([rank1, rank2, rank3],
                                   ['Layer 1 trend', 'Layer 2 trend', 'Layer 3 trend'],
                                   ['C0', 'C1', 'C2']):
        # 线性拟合：polyfit degree=1
        coeffs = np.polyfit(tasks, rank, 1)
        poly = np.poly1d(coeffs)
        x_fit = np.linspace(tasks.min(), tasks.max(), 100)
        y_fit = poly(x_fit)
        plt.plot(x_fit, y_fit, '--', linewidth=1.5, color=color, alpha=0.7, label=label)
    
    # 设置坐标轴
    plt.xlabel('Task Index', fontsize=12)
    plt.ylabel('Approximate Rank', fontsize=12)
    plt.title('Approximate Rank over Sequential Tasks', fontsize=14)
    
    # 横轴每5个任务标一次
    xticks = np.arange(0, tasks.max()+1, 5)
    plt.xticks(xticks)
    
    # 纵轴范围 0~200
    plt.ylim(0, 200)
    
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    
    # 保存图片
    if output_image is None:
        output_dir = os.path.dirname(csv_path)
        if not output_dir:
            output_dir = '.'
        output_image = os.path.join(output_dir, 'approx_rank_trend.png')
    plt.savefig(output_image, dpi=150)
    print(f"图表已保存至: {output_image}")
    
    plt.show()

if __name__ == "__main__":
    plot_approx_rank_trend(csv_path, output_image)