import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import gc

# ====================== 配置 ======================
SAVE_ROOT = "0/"
PREPROCESS_PATH = os.path.join(SAVE_ROOT, "unified_tsne_preprocessed.pkl")
OUTPUT_GIF = os.path.join(SAVE_ROOT, "task_samples_evolution.gif")
colors = plt.cm.tab10(np.linspace(0, 1, 10))

# ====================== 加载统一预处理结果 ======================
with open(PREPROCESS_PATH, "rb") as f:
    data = pickle.load(f)
vec2d = data["vec2d"]
meta = data["meta"]
all_tasks_data = data["all_tasks_data"]
print(f"✅ 加载统一降维数据，总点数：{len(vec2d)}")

# ====================== 按任务/类型筛选 ======================
task_list = sorted({d["task"] for d in meta})
x_min, x_max = vec2d[:,0].min()-5, vec2d[:,0].max()+5
y_min, y_max = vec2d[:,1].min()-5, vec2d[:,1].max()+5

# ====================== 动图 ======================
fig, ax = plt.subplots(figsize=(10,10))

def update(frame):
    ax.clear()
    target_task = task_list[frame]
    idx = [i for i,d in enumerate(meta) if d["task"] == target_task]
    xy = vec2d[idx]
    m = [meta[i] for i in idx]

    W = []; S = []; C = []
    for p, mt in zip(xy, m):
        if mt["type"] == 1:
            W.append((p, mt["class"]))
        if mt["type"] == 2:
            S.append((p, mt["class"]))

    # 画权重
    for (p, c) in W:
        ax.scatter(p[0], p[1], color=colors[c], s=250, marker="o", edgecolors="black", linewidth=2)
    # 画样本
    for (p, c) in S:
        ax.scatter(p[0], p[1], color=colors[c], s=25, alpha=0.6)

    ax.set_title(f"Task {target_task} | Weight + Samples", fontsize=16)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(alpha=0.3)
    return ax,

ani = FuncAnimation(fig, update, frames=len(task_list), interval=1000, blit=False)
ani.save(OUTPUT_GIF, writer="pillow", dpi=150)
plt.close("all")
gc.collect()
print(f"🎉 动图保存：{OUTPUT_GIF}")