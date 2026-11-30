# NB-Recall · FindingDory

提交3在逐帧记忆上构建交互事件图，用物体、位置和时间之间的关系查找目标帧。基础模型为 `Qwen2.5-VL-3B-Instruct`。

## 高层任务评测

在 FindingDory 公开 validation 上完成 100 个 episode 的 Habitat/PDDL 本地评测，成功 **4,057 / 5,866** 题，**HL-SR 为 69.2%**。

| 模型或方案 | 任务数 | 成功数 | HL-SR |
|---|---:|---:|---:|
| Qwen2.5-VL-7B-Instruct | — | — | 15.1% |
| GPT-4o | — | — | 27.3% |
| 官方 Qwen SFT（3B） | — | — | 52.4% |
| **NB-Recall 事件图（3B）** | **5,866** | **4,057** | **69.2%** |

与论文报告的原版 Qwen2.5-VL-7B 相比高 **54.0 个百分点**，与官方 Qwen SFT 相比高 **16.7 个百分点**。差值使用未舍入的分数。 [FindingDory 论文表 4](https://arxiv.org/html/2506.15635v2#A4.T4) · [分题型与逐题结果](results/submission3_summary.json)

## 训练与推理

1. **Stage A 建库 LoRA**逐帧记录物体、观察和事件，追加到记忆库并保留历史状态。
2. **Stage B Trust Heads**分别估计证据的可靠性和新鲜度，控制何时重观察。
3. **Stage C 答题 LoRA**独立训练，从检索得到的详细记忆和 96 帧时间线中选择目标帧。
4. **事件图检索**将拿取、放置等相关帧连成事件，并关联对象、起点、终点和属性。时间题通过可见时钟索引定位，顺序和重访等任务可通过事件时间线查询。
5. 将选出的帧交给 Habitat/PDDL 评测程序，按每道任务的高层成功条件计分。

## 复现

在已有完整「提交3」归档的机器上，用当前仓库的代码创建实验副本。归档提供模型权重、缓存记忆、数据、仿真资产和运行环境。

```bash
python3 scripts/prepare_collaboration_workspace.py \
  --archive /path/to/提交3 \
  --out /path/to/nb-recall-eval \
  --mode evaluate
cd /path/to/nb-recall-eval
bash scripts/submission3_pipeline.sh hl
```

新目录预载冻结预测，可以直接跑仿真。重新训练时用 `--mode retrain`，再按 Stage A、B、C、事件图增强和评测的顺序运行。 [全流程运行说明](docs/全流程运行说明.md) · [归档清单](docs/提交3归档清单.json) · [冻结预测](results/submission3_predictions.json) · [第三方代码说明](THIRD_PARTY.md)
