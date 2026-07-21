import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ---------------------- 配置参数 ----------------------
# 你的主代码保存数据的根目录（请根据你的实际路径修改）
BASE_SAVE_DIR = "12/"  # 对应online_expr函数里的save_dir
JOINT_RESULTS_DIR = os.path.join(BASE_SAVE_DIR, "joint_results")
NUM_TASKS = 30  # 你的实验任务数，和主代码里保持一致

# ---------------------- 读取数据 ----------------------
def read_continual_data():
    """读取持续学习（Continual）的等角性和等范数性"""
    path = os.path.join(BASE_SAVE_DIR, "0.csv")
    df = pd.read_csv(path)
    # 取所有任务的最终数据
    isotropy = df["isotropy"].values
    equinormity = df["equinormity"].values
    task_indices = df["task_idx"].values
    return isotropy, equinormity, task_indices

def read_joint_data():
    """读取联合训练（Joint）的等角性和等范数性"""
    path = os.path.join(JOINT_RESULTS_DIR, f"joint_model_per_task_accuracy_{NUM_TASKS}_tasks.csv")
    df = pd.read_csv(path)
    isotropy = df["isotropy"].values
    equinormity = df["equinormity"].values
    task_indices = df["task_idx"].values
    return isotropy, equinormity, task_indices

def read_independent_data():
    """读取独立学习（Independent）的等角性和等范数性"""
    path = os.path.join(BASE_SAVE_DIR, "independent_final_results.csv")
    df = pd.read_csv(path)
    isotropy = df["isotropy"].values
    equinormity = df["equinormity"].values
    task_indices = df["task_idx"].values
    return isotropy, equinormity, task_indices

# 读取三种模式的数据
cont_iso, cont_equi, cont_tasks = read_continual_data()
joint_iso, joint_equi, joint_tasks = read_joint_data()
indep_iso, indep_equi, indep_tasks = read_independent_data()

# ---------------------- 绘图 ----------------------
plt.figure(figsize=(10, 8), dpi=120)

# 颜色映射：任务索引从0到NUM_TASKS渐变
cmap = plt.cm.coolwarm
norm = plt.Normalize(vmin=0, vmax=NUM_TASKS)

# 1. 持续学习：圆形标记
sc_cont = plt.scatter(
    cont_iso, cont_equi,
    c=cont_tasks, cmap=cmap, norm=norm,
    marker='o', s=60, alpha=0.8, label='Continual'
)

# 2. 联合训练：方形标记
sc_joint = plt.scatter(
    joint_iso, joint_equi,
    c=joint_tasks, cmap=cmap, norm=norm,
    marker='s', s=60, alpha=0.8, label='Joint'
)

# 3. 独立学习：三角形标记
sc_indep = plt.scatter(
    indep_iso, indep_equi,
    c=indep_tasks, cmap=cmap, norm=norm,
    marker='^', s=60, alpha=0.8, label='Independent'
)

# ---------------------- 美化图表 ----------------------
plt.title("Isotropy ↔ Equinormity (by Task & Training Method)", fontsize=14, fontweight='bold')
plt.xlabel("Equiangularity (Isotropy)", fontsize=12, fontweight='semibold')
plt.ylabel("Equinormity", fontsize=12, fontweight='semibold')

# 添加图例
handles = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#6379ea', markersize=10, label='Continual'),
    plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='#5a67d8', markersize=10, label='Joint'),
    plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='#667eea', markersize=10, label='Independent')
]
plt.legend(handles=handles, title="Training Method", loc='upper left', fontsize=10)

# 添加颜色条
cbar = plt.colorbar(sc_cont)
cbar.set_label('Task Index', fontsize=11)

# 添加网格
plt.grid(alpha=0.3, linestyle='--')

# 保存图片
plt.tight_layout()
plt.savefig(os.path.join(BASE_SAVE_DIR, "isotropy_equinormity_plot.png"), dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ 绘图完成！图片已保存至：{os.path.join(BASE_SAVE_DIR, 'isotropy_equinormity_plot.png')}")