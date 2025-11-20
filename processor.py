import os
import json
import matplotlib.pyplot as plt
import numpy as np

# 【配置】：你的 JSON 文件目录
JSON_DIR = "./"

# 自动收集所有 JSON 文件
files = [f for f in os.listdir(JSON_DIR) if f.endswith(".json")]

# 数据结构：metrics[approach][metric_name] = { concurrency: value }
metrics = {}

# 从文件名提取 approach，例如：
# vllm_router_batch_32.json  → approach="vllm-router"
# vllm_native_batch_64.json  → approach="vllm-native"
def extract_approach(filename):
    if "router" in filename:
        return "vllm-router"
    if "native" in filename:
        return "vllm-native"
    if "vllm-d" in filename:
        return "vllm-d"
    return "unknown"

# 从文件名提取 batch_size
def extract_batch(filename):
    parts = filename.split("_")
    for p in parts:
        if p.isdigit():
            return int(p)
    return None

# 读取 JSON 并填充数据
for fname in files:
    path = os.path.join(JSON_DIR, fname)
    with open(path, "r") as f:
        j = json.load(f)

    approach = extract_approach(fname)
    batch = j["max_concurrency"]

    if approach not in metrics:
        metrics[approach] = {
            "Req/S": {},
            "Output Tok/S": {},
            "Peak Output Tok/S": {},
            "Total Tok/S": {},
            "Mean Ttft": {},
            "P99 Ttft": {},
            "Mean Tpot": {},
            "Mean Itl": {}
        }

    # 写入指标
    metrics[approach]["Req/S"][batch] = j["request_throughput"]
    metrics[approach]["Output Tok/S"][batch] = j["output_throughput"]
    metrics[approach]["Peak Output Tok/S"][batch] = j["max_output_tokens_per_s"]
    metrics[approach]["Total Tok/S"][batch] = j["total_token_throughput"]
    metrics[approach]["Mean Ttft"][batch] = j["mean_ttft_ms"]
    metrics[approach]["P99 Ttft"][batch] = j["p99_ttft_ms"]
    metrics[approach]["Mean Tpot"][batch] = j["mean_tpot_ms"]
    metrics[approach]["Mean Itl"][batch] = j["mean_itl_ms"]

# ---------- 绘图 ----------
plt.style.use("ggplot")
fig, axs = plt.subplots(3, 3, figsize=(18, 12))
fig.suptitle("Performance Comparison Across Routing Approaches", fontsize=18)

metric_names = [
    "Req/S",
    "Output Tok/S",
    "Peak Output Tok/S",
    "Total Tok/S",
    "Mean Ttft",
    "P99 Ttft",
    "Mean Tpot",
    "Mean Itl",
]

axes_positions = [(i, j) for i in range(3) for j in range(3)]

for metric, ax_pos in zip(metric_names, axes_positions):
    ax = axs[ax_pos]
    for approach, data in metrics.items():
        xs = sorted(data[metric].keys())
        ys = [data[metric][x] for x in xs]
        ax.plot(xs, ys, marker="o", label=approach)

    ax.set_title(metric)
    ax.set_xlabel("Max Request Concurrency")
    ax.set_ylabel(metric)
    ax.legend()

fig.delaxes(axs[2][2])

plt.tight_layout()
plt.show()

