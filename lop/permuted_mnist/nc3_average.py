import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ====================== 配置 ======================
SAVE_ROOT = "0/"
PREPROCESS_PATH = os.path.join(SAVE_ROOT, "unified_tsne_preprocessed.pkl")
OUTPUT_GIF = os.path.join(SAVE_ROOT, "nc3_evolution.gif")

# ====================== 加载统一降维数据 ======================
with open(PREPROCESS_PATH, "rb") as f:
    data = pickle.load(f)
vec2d = data["vec2d"]
meta = data["meta"]
all_tasks_data = data["all_tasks_data"]

# 提取所有任务 ID
task_list = sorted({d["task"] for d in meta})
n_tasks = len(task_list)
colors = plt.cm.plasma(np.linspace(0, 1, n_tasks))

# ====================== 动图：累积显示平均中心 & 平均权重 ======================
fig, ax = plt.subplots(figsize=(8, 8))

def update(frame):
    ax.clear()

    # 绘制 0 ~ 当前 frame 的所有任务
    for task_frame in range(frame + 1):
        target_task = task_list[task_frame]
        
        # 取出这个任务的所有点索引
        idx = [i for i, d in enumerate(meta) if d["task"] == target_task]
        xy = vec2d[idx]
        m = [meta[i] for i in idx]

        # 分离 class_center (type=0) 和 classifier_weight (type=1)
        centers = []
        weights = []
        for p, mt in zip(xy, m):
            if mt["type"] == 0:
                centers.append(p)
            if mt["type"] == 1:
                weights.append(p)

        centers = np.array(centers)
        weights = np.array(weights)

        # 计算平均值（你原来的逻辑）
        center_mean = centers.mean(axis=0)
        weight_mean = weights.mean(axis=0)

        color = colors[task_frame]

        ax.scatter(center_mean[0], center_mean[1], 
                   color=color, s=150, marker='o', edgecolor='black')
        ax.scatter(weight_mean[0], weight_mean[1], 
                   color=color, s=150, marker='s', edgecolor='black')
        ax.plot([center_mean[0], weight_mean[0]], 
                [center_mean[1], weight_mean[1]], 
                color=color, linewidth=3, alpha=0.8)

    ax.set_title(f"NC3 Evolution (Task 0 ~ Task {task_list[frame]})", fontsize=14)
    ax.set_xlabel("t-SNE Dim 1")
    ax.set_ylabel("t-SNE Dim 2")
    ax.grid(alpha=0.3)
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)

ani = FuncAnimation(fig, update, frames=n_tasks, interval=500)
ani.save(OUTPUT_GIF, writer='pillow', dpi=150)
plt.close()

print(f"✅ 动图已保存：{OUTPUT_GIF}")