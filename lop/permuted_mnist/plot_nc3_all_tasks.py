import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ====================== 配置 ======================
SAVE_ROOT = "0/"
PREPROCESS_PATH = os.path.join(SAVE_ROOT, "unified_tsne_preprocessed.pkl")
OUTPUT_GIF = os.path.join(SAVE_ROOT, "nc3_task_evolution.gif")

# ====================== 加载统一降维 ======================
with open(PREPROCESS_PATH, "rb") as f:
    data = pickle.load(f)
vec2d = data["vec2d"]
meta = data["meta"]
all_tasks_data = data["all_tasks_data"]

task_list = sorted({d["task"] for d in meta})
n_tasks = len(task_list)
colors = plt.cm.tab10(np.linspace(0, 1, 10))  # 和你第一段代码完全一致
x_min, x_max = vec2d[:,0].min()-5, vec2d[:,0].max()+5
y_min, y_max = vec2d[:,1].min()-5, vec2d[:,1].max()+5

# ====================== 动图 ======================
fig, ax = plt.subplots(figsize=(8,8))

def update(frame):
    ax.clear()
    target_task = task_list[frame]
    idx = [i for i,d in enumerate(meta) if d["task"] == target_task]
    xy = vec2d[idx]
    m = [meta[i] for i in idx]
    #color = colors[frame]

    CC = []
    W = []
    for p, mt in zip(xy, m):
        if mt["type"] == 0:
            CC.append(p)
        if mt["type"] == 1:
            W.append(p)
    CC = np.array(CC)
    W = np.array(W)

    # ax.scatter(CC[:,0], CC[:,1], color=color, s=150, marker="o", edgecolor="black", linewidth=1.5)
    # ax.scatter(W[:,0], W[:,1], color=color, s=150, marker="s", edgecolor="black", linewidth=1.5)
    # for i in range(10):
    #     ax.plot([CC[i,0], W[i,0]], [CC[i,1], W[i,1]], color=color, linewidth=3, alpha=0.8)


    # 按类别绘制 CC（圆点）
    for i, p in enumerate(CC):
        ax.scatter(p[0], p[1], color=colors[i], s=150, marker="o", edgecolor="black", linewidth=1.5)
    # 按类别绘制 W（方块）
    for i, p in enumerate(W):
        ax.scatter(p[0], p[1], color=colors[i], s=150, marker="s", edgecolor="black", linewidth=1.5)
    # 按类别绘制连线
    for i in range(10):
        ax.plot([CC[i,0], W[i,0]], [CC[i,1], W[i,1]], color=colors[i], linewidth=3, alpha=0.8)

    ax.set_title(f"Task {target_task} NC3 Alignment", fontsize=16)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(alpha=0.3)

ani = FuncAnimation(fig, update, frames=n_tasks, interval=900, blit=False)
ani.save(OUTPUT_GIF, writer="pillow", dpi=150)
plt.close()
print(f"🎉 动图保存：{OUTPUT_GIF}")