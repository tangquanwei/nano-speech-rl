# nano-speech-rl

![assert/nano-speech-rl.png](https://github.com/tangquanwei/nano-speech-rl)

**最小可用的 Speech LLM 强化学习框架** —— 基于 [Qwen3-ASR-0.6B](https://modelscope.cn/models/Qwen/Qwen3-ASR-0.6B)，在 Ascend NPU / CUDA / CPU 上自适应运行，用序列级 reward（CER/WER、hotword F1）直接优化不可微的语音识别指标。

[![python](https://img.shields.io/badge/python-3.10-blue)]()
[![transformers](https://img.shields.io/badge/transformers-4.57.6-green)]()
[![hardware](https://img.shields.io/badge/NPU-Ascend-orange)]()

> 设计文档（含完整公式推导）见 [docs/design_rl_framework.md](docs/design_rl_framework.md)，当前进度与路线图见 [TODO.md](TODO.md)。

---

## 为什么做这个

WER/CER 是离散编辑距离，**不可微**，无法直接反向传播。但 policy gradient 不要求 reward 可微：

```
∇J(θ) = E_ŷ~π_θ [ R(x, ŷ, y*) · ∇log π_θ(ŷ|x) ]
```

模型自由生成转录 → 用整句质量打分 → 提高好候选的概率。这个框架把这条链路压缩成五个模块、单卡同步、几百行核心代码，作为理解 Speech RL 的起点（而不是一上来就 PPO + 分布式）。

## 特性

- **五模块最小框架**：`policy` / `sampler` / `reward` / `trajectory` / `trainer`，每个文件一个职责
- **RL 算法**：REINFORCE（组内 baseline）与 PPO（clip + 多 epoch）可选，GRPO 式组内标准化 advantage
- **混合 CER/WER reward**：中文逐字、英文按词、去标点、忽略大小写，可选 hotword F1 加权
- **稳定训练三件套**：RL + 0.1·SFT 辅助损失 + 0.01·KL（冻结 reference policy）
- **硬件自适应**：`npu_compat` 统一 NPU（hccl）/ CUDA（nccl）/ CPU，零硬编码
- **完整数据工具链**：manifest 生成、说话人级切分、统计、评估、难例过滤

## 架构

```mermaid
flowchart LR
    A[音频批次] --> B[Sampler<br/>group rollout<br/>每条语音采 G 个候选]
    B --> C[Reward<br/>1 - min(CER,1)<br/>+ hotword F1]
    C --> D[组内标准化<br/>advantage]
    D --> E[Policy.score<br/>重算生成 token logprob]
    E --> F[REINFORCE / PPO<br/>+ 0.1·SFT + 0.01·KL]
    F --> G[参数更新]
    G -.-> B
```

```
speech_rl/
├── npu_compat.py   # 设备兼容层：NPU / CUDA / CPU 统一接口
├── policy.py       # SpeechPolicy：generate_group / score / sft_loss
├── sampler.py      # group rollout（必须 sampling，greedy 无探索）
├── reward.py       # 混合 CER/WER + hotword F1
├── trajectory.py   # Trajectory + 组内 advantage + collate（token 对齐约定）
├── trainer.py      # REINFORCE / PPO + KL + SFT 训练循环
├── dataset.py      # JSONL manifest 数据集
└── train.py        # CLI 入口
```

## 快速开始

### 1. 安装

```bash
# ① torch + torch_npu 按硬件环境单独安装（Ascend 定制 wheel，pyproject 故意不声明）
#    参考：https://www.hiascend.com/developer/download/community/result?module=pt

# ② 克隆后以 editable 方式安装本项目（自动带入 transformers==4.57.6 / qwen-asr / soundfile）
git clone <your-repo-url> nano-speech-rl
cd nano-speech-rl
pip install -e .

# 开发模式（附带 pytest / ruff）
pip install -e ".[dev]"
```

> ⚠️ **不要升级 transformers 5.x** —— 5.x 内置的 qwen3_asr 与本 checkpoint 权重 key 不匹配，`pyproject.toml` 已锁定 4.57.6。

验证安装：

```bash
python speech_rl/npu_compat.py   # 打印设备信息（NPU/CUDA/CPU 自动探测），并做一次 matmul 冒烟
```

### 2. 模型

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen3-ASR-0.6B --local_dir models/Qwen3-ASR-0.6B
```

### 3. 冒烟测试（30 秒验证整套训练循环）

```bash
python -m speech_rl.train --smoke --max-steps 2
```

### 4. 数据

支持两种 JSONL manifest：

```json
{"key": "IC0001W0001", "path": "/abs/path.wav", "target": "参考转录"}
{"audio": "/abs/path.wav", "text": "参考转录", "language": "Chinese", "hotwords": ["热词"]}
```

本项目已内置 AISHELL-2（iOS 通道，718h / 1347 说话人）的完整处理管线：

```bash
python scripts/build_multitask_manifest.py        # trans.txt + wav.scp → multitask.jsonl
python scripts/split_manifest.py                  # 按说话人切分 train/dev/test（零重叠）
python scripts/data_stats.py                      # 时长/文本/说话人统计
```

### 5. 训练

```bash
python -m speech_rl.train \
    --data data/AISHELL2/train_hard.jsonl \
    --batch-size 4 --group-size 8 \
    --rl-loss reinforce --sft-coef 0.1 --kl-coef 0.01 \
    --lr 2e-6 --max-steps 500 \
    --save-dir runs/ckpt --save-every 100 \
    --log-dir runs/exp1
```

关键参数：`--rl-loss {reinforce,ppo}` `--group-size`（每条语音采样数）`--hotword-coef` `--full-finetune`（默认冻结 186M 参数的 audio tower）。

### 6. 评估

```bash
python scripts/evaluate.py --data data/AISHELL2/test.jsonl \
    --batch-size 32 --output runs/eval_test.jsonl
```

### 7. 难例挖掘（curriculum）

基线模型在全量数据上 81.6% 完全正确——大部分 group 会"全对无梯度"（σ=0）。先采样评估、过滤出模型做错的样本再训练：

```bash
python scripts/evaluate.py --data data/AISHELL2/train.jsonl --sample 60000 \
    --output runs/eval_train60k.jsonl
python scripts/filter_hard_samples.py --predictions runs/eval_train60k.jsonl \
    --output data/AISHELL2/train_hard.jsonl
```

## 实验结果

**Qwen3-ASR-0.6B zero-shot 基线**（AISHELL2-iOS test，3569 句 / 7 说话人，greedy）：

| 指标 | 值 |
|---|---|
| CER | **3.18%** |
| 完全正确率 | 81.6% |
| CER > 0.5 的句子 | 0.4% |

高错误样本集中在字母拼读型英文缩写与中英混合专名——正是 hotword-aware RL 要优化的问题（见 [TODO.md](TODO.md) P1 实验矩阵）。

## 训练监控

指标实时写入 `runs/*/metrics.jsonl`：`reward_mean/std`、`error_rate`、`rl/sft/kl`、`entropy`、`response_length`、`grad_norm`、`clip_fraction`。四个关键诊断信号：

| 症状 | 含义 |
|---|---|
| reward 升但 CER 不降 | reward hacking 或归一化不一致 |
| KL 快速上升 | 偏离 reference 太快：降 lr / 加 KL 系数 |
| entropy → 0 | 探索塌缩 |
| response_length 骤减 | 模型学会截短逃避错误 |

## 路线图

- **P0** 训练内嵌 dev 评估、checkpoint resume、500 步长训验证
- **P1** hotword 对比实验矩阵（纯 SFT / +WER / +hotword / +两者）
- **P2** 数字 ITN、长度惩罚、hallucination 惩罚、语义 reward
- **P3** 多卡分布式 rollout、vLLM 加速采样、全量 66 万条训练

详见 [TODO.md](TODO.md)。

## 致谢

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) — 基座模型与官方推理包
- [AISHELL-2](https://www.aishelltech.com/aishell_2) — 训练数据
- 框架设计参考 GRPO（[arXiv:2402.03300](https://arxiv.org/abs/2402.03300)）与 PPO（[arXiv:1707.06347](https://arxiv.org/abs/1707.06347)）
