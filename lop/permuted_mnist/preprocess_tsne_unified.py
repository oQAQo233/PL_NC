import os
import pickle
import numpy as np
from sklearn.manifold import TSNE

# ====================== 路径配置 ======================
SAVE_ROOT = "0/"
DATA_DIR = os.path.join(SAVE_ROOT, "nc3_saved_data")
SAVE_PATH = os.path.join(SAVE_ROOT, "unified_tsne_preprocessed.pkl")

# ====================== 加载所有任务 ======================
all_tasks_data = []
for fname in sorted(os.listdir(DATA_DIR)):
    if fname.startswith("nc3_data_task_") and fname.endswith(".pkl"):
        path = os.path.join(DATA_DIR, fname)
        with open(path, "rb") as f:
            data = pickle.load(f)
        all_tasks_data.append(data)

all_tasks_data = sorted(all_tasks_data, key=lambda x: x["task_idx"])
print(f"✅ 加载 {len(all_tasks_data)} 个任务")

# ====================== 收集全部三类点 ======================
all_vectors = []
meta = []  # 保存每个点的元信息：task, type, class_id

# ✅ 给10个类的权重生成固定高维偏移（只生成一次，全局统一）
weight_offset = np.eye(10, 200) * 10  # 10个正交的高维偏移，每个偏移10倍单位向量
# 偏移量10是经验值，足够拉开权重，又不影响样本分布

for task_data in all_tasks_data:
    task_idx = task_data["task_idx"]
    cc = task_data["class_centers"]        # [10,D]
    w  = task_data["classifier_weights"]   # [10,D]  <=== 我们检查这个
    f  = task_data["sample_features"]      # [2000,D]
    l  = task_data["sample_labels"]        # [2000]

    # ====================== 🛠️ 调试语句：检查权重是否全一样 ======================
    print(f"\n========== TASK {task_idx} 权重检查 ==========")
    print(f"权重 shape: {w.shape}")
    print(f"第 0 个权重前8个值: {w[0, :8]}")
    print(f"第 1 个权重前8个值: {w[1, :8]}")
    print(f"第 2 个权重前8个值: {w[2, :8]}")
    # 计算 0号 和 1号权重的差异（如果接近0，说明完全一样）
    diff = np.abs(w[0] - w[1]).sum()
    print(f"0号 vs 1号权重总差值: {diff:.6f}  (越小说明越一样)")
    # ============================================================================

    # 1. 类中心 (type=0)
    for c in range(10):
        all_vectors.append(cc[c])
        meta.append({
            "task": task_idx,
            "type": 0,  # center
            "class": c
        })

    # 2. 分类器权重 (type=1)
    for c in range(10):
        all_vectors.append(w[c] + weight_offset[c])
        meta.append({
            "task": task_idx,
            "type": 1,  # weight
            "class": c
        })

    # 3. 样本点 (type=2)
    for i in range(len(f)):
        all_vectors.append(f[i])
        meta.append({
            "task": task_idx,
            "type": 2,   # sample
            "class": int(l[i])
        })

all_vectors = np.array(all_vectors)
print(f"\n📦 总降维点数：{len(all_vectors)}")

# ====================== 统一 t-SNE 降维 ======================
print("🔁 开始统一 t-SNE 降维（只需运行一次）...")
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    early_exaggeration=24,  # 🔥 拉开簇
    n_iter_without_progress=2000,  # 旧版参数名，替代 n_iter
    random_state=42,
    init="pca"
)
vec2d = tsne.fit_transform(all_vectors)
print("✅ 统一降维完成！")

# ====================== 保存 ======================
save_dict = {
    "vec2d": vec2d,
    "meta": meta,
    "all_tasks_data": all_tasks_data
}

with open(SAVE_PATH, "wb") as f:
    pickle.dump(save_dict, f)

print(f"\n💾 统一降维结果已保存：{SAVE_PATH}")
print("🎉 现在两个绘图代码可以共用这份数据了！")