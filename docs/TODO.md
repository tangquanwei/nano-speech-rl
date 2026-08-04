# TODO

> 原始 RL 框架设计文档已移至 `docs/design_rl_framework.md`（含全部公式推导与模块说明）。
> 本文件是当前进度的活文档，随开发更新。

## 当前状态（2026-08-03）

**环境**
- torch 2.5.1 + torch_npu，8×Ascend NPU 可用
- transformers **必须 4.57.6** + `qwen-asr` 0.0.6（官方包自带 qwen3_asr modeling 并注册 Auto 类）
- ⚠️ transformers 5.x（含 5.14.1 内置 qwen3_asr）权重 key 与本 checkpoint 不匹配，不可用

**模型与基线**
- `models/Qwen3-ASR-0.6B`，zero-shot greedy：**test CER 3.18%**，完全正确率 81.6%
- 高错误样本集中在：字母拼读型英文缩写（SKR/BOJZ）、中英混合专名 → 与 hotword 研究方向吻合

**框架（`speech_rl/`，已端到端验证）**
- 五模块齐全：policy / sampler / reward / trajectory / trainer，另有 dataset / train / npu_compat
- REINFORCE ✅、PPO（clip + 多 epoch）✅、GRPO 式组内 advantage ✅、KL + SFT 辅助损失 ✅
- 难例集 20 步验证训练：KL 稳定（±0.004）、entropy 不塌、response_length 正常、RL 梯度有流

**数据（`data/AISHELL2/`，677,226 条 iOS 通道，718 小时，1347 说话人）**
- `train.jsonl` 660,105 / `dev.jsonl` 13,552 / `test.jsonl` 3,569（按说话人切分，零重叠）
- `train_hard.jsonl` 12,522 条难例（6 万采样 greedy 评估，ER>0 过滤，占 20.9%）
- 工具：`scripts/build_multitask_manifest.py` / `split_manifest.py` / `data_stats.py` / `evaluate.py` / `filter_hard_samples.py`

---

## P0：工程闭环

- [ ] 训练内嵌 dev 评估：`--eval-every N`，greedy 解码 dev 子集算 CER，用于选模/早停
- [ ] 长训验证：train_hard + batch 4 × group 8 + 500 步 + lr 2e-6，训练前后各跑一次 dev CER 对比
- [ ] checkpoint resume（`--resume` 加载 policy + optimizer state + step 计数）
- [ ] `entity_f1` 指标进 trainer（reward 已支持，未入日志）

## P1：核心实验（原 §20 研究问题）

> sequence-level RL 是否能让 Speech LLM 更好地利用检索到的 hotword，同时不增加普通词替换和 hallucination？

- [ ] 构造带 hotword 的训练数据（从 reference 挖掘专名/缩写，或合成中英混合实体）
- [ ] 对比实验矩阵：
  1. 纯 SFT
  2. SFT + WER reward
  3. SFT + hotword reward
  4. SFT + WER + hotword reward
- [ ] 错误类型分解统计：insertion / deletion / substitution / entity substitution

## P2：Reward 进阶

- [ ] 数字规范化（ITN："二十一点" ↔ "21点" 等价，目前会虚高 ER）
- [ ] `P_len` 异常长度惩罚、`R_format` 格式奖励
- [ ] hallucination 惩罚（无声/音乐段落的虚报检测）
- [ ] 语义 reward

## P3：规模化

- [ ] 多卡分布式 rollout（`npu_compat` 已留 hccl/LOCAL_RANK 接口）
- [ ] PPO 多 epoch 真正复用 rollout 数据（当前 ppo_epochs 默认 1）
- [ ] vLLM/SGLang 加速采样（qwen-asr 自带 vLLM 后端）
- [ ] 全量 train.jsonl（66 万条）训练

---

## 关键设计决策（防踩坑）

1. **token 对齐**：`response_mask[i, prompt_len-1+j] = 1`，logits 位置 p 预测 token p+1（见 `trajectory.py` docstring）
2. **score() 只算模型生成 token 的 logprob**，禁止用 reference 计算 RL logprob（两条数据路径不可混淆）
3. **组内 σ=0 无梯度**：全对/全错组不贡献梯度 → 用难例 curriculum 保证 reward 方差
4. **grad_norm 普遍 20~450（clip 前）**：SFT 路径主导梯度，长训可考虑 sft-coef 降到 0.05 或 lr 升到 2e-6
5. rollout 必须 sampling（temperature 0.7 / top_p 0.95），greedy 无探索
