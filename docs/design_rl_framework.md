**不要一上来写 PPO/GRPO + 分布式 rollout**。

训练 Speech LLM 做 ASR，最合理的学习路线是：

$$
\boxed{
\text{SFT ASR}
\rightarrow
\text{Sequence-level REINFORCE}
\rightarrow
\text{带 baseline 的 RL}
\rightarrow
\text{PPO/GRPO}
\rightarrow
\text{分布式框架}
}
$$

其中第一个真正可运行的 RL 框架，只需要五个模块：

```text
Speech Policy
Sampler
Reward
Trajectory
Trainer
```

---

# 一、先明确任务是什么

给定语音：

$$
x
$$

模型生成转录文本：

$$
y=(y_1,y_2,\dots,y_T)
$$

其中：

* $x$：语音特征，例如 log-Mel；
* $y_t$：第 $t$ 个文本 token；
* $T$：输出长度；
* $y^\ast$：人工标注转录文本；
* $\pi_\theta$：参数为 $\theta$ 的 Speech LLM。

模型定义的概率是：

$$
\pi_\theta(y\mid x)
===================

\prod_{t=1}^{T}
\pi_\theta(y_t\mid x,y_{<t})
$$

ASR 的普通监督训练是：

$$
\mathcal L_{\mathrm{SFT}}
=========================

-\sum_{t=1}^{T}
\log \pi_\theta(y_t^\ast\mid x,y_{<t}^\ast)
$$

即 teacher forcing：

> 每一步都把正确历史文本喂给模型，让它预测下一个正确 token。

RL 则不同：

$$
\hat y\sim\pi_\theta(\cdot\mid x)
$$

模型必须先自己生成完整结果 $\hat y$，再根据整句质量获得 reward。

---

# 二、为什么 ASR 可以使用 RL

WER 本身不可微。

$$
\operatorname{WER}
==================

\frac{S+D+I}{N}
$$

其中：

* $S$：substitution，替换词数；
* $D$：deletion，删除词数；
* $I$：insertion，插入词数；
* $N$：参考文本词数。

例如：

```text
reference: I want to buy a red car
hypothesis: I want buy the blue car
```

编辑操作可能包括：

* 删除 `to`；
* 把 `a` 替换为 `the`；
* 把 `red` 替换为 `blue`。

WER 是离散编辑距离，无法直接对模型参数求梯度。

但 policy gradient 不需要 reward 可微：

$$
\nabla_\theta J(\theta)
=======================

\mathbb E_{\hat y\sim\pi_\theta}
\left[
R(x,\hat y,y^\ast)
\nabla_\theta\log\pi_\theta(\hat y\mid x)
\right]
$$

只要求：

* $\log\pi_\theta(\hat y\mid x)$ 对参数可微；
* reward 能为完整输出打分。

所以 WER 可以直接作为黑盒 reward。

---

# 三、你的最小模型应该长什么样

不要从真正的大型 Speech LLM 开始。

最小原型建议：

```text
音频
 ↓
Speech Encoder
 ↓
Acoustic hidden states
 ↓
Projection / Adapter
 ↓
Autoregressive Text Decoder
 ↓
Transcript tokens
```

形式上：

$$
H=\operatorname{Encoder}_{\phi}(x)
$$

$$
Z=\operatorname{Projector}_{\psi}(H)
$$

$$
p(y_t\mid x,y_{<t})
===================

\operatorname{Decoder}*{\omega}(Z,y*{<t})
$$

全部参数为：

$$
\theta={\phi,\psi,\omega}
$$

其中：

* $\phi$：语音编码器参数；
* $\psi$：连接语音和文本空间的 projector 参数；
* $\omega$：语言模型 decoder 参数。

Hugging Face 的 `SpeechEncoderDecoderModel` 本身就是这种组合：预训练语音 encoder 可以连接自回归文本 decoder，但跨注意力层可能需要下游训练。([Hugging Face][1])

第一次实现时，建议：

* 语音 encoder 冻结；
* LLM 主体冻结；
* 只训练 projector 和 LoRA；
* 使用一个已经完成 ASR SFT 的 checkpoint；
* 不要从随机初始化开始做 RL。

因为 RL 是在已有能力附近调整输出分布，不适合从零学习声学—文本对齐。

---

# 四、最小 RL 框架的五个模块

目录可以写成：

```text
speech_rl/
├── policy.py
├── sampler.py
├── reward.py
├── trajectory.py
├── trainer.py
├── dataset.py
└── train.py
```

---

# 五、模块一：Policy

Policy 只需要提供两个接口：

```python
class SpeechPolicy:
    def generate(audio, ...):
        """采样 transcript。"""

    def score(audio, token_ids):
        """重新计算给定 transcript 中每个 token 的 log probability。"""
```

注意 `generate()` 和 `score()` 是两件事。

## generate

负责从当前策略采样：

$$
\hat y\sim\pi_{\theta_{\text{old}}}(\cdot\mid x)
$$

输出：

```python
{
    "token_ids": [...],
    "text": "...",
    "old_logprobs": [...],
}
```

## score

训练时重新计算：

$$
\log\pi_\theta(\hat y_t\mid x,\hat y_{<t})
$$

输出形状通常为：

```text
[B, T]
```

其中：

* $B$：batch size；
* $T$：生成 token 序列长度。

最重要的实现点是：

> `score()` 必须计算生成 token 的概率，而不是参考答案 token 的概率。

---

# 六、模块二：Sampler

Sampler 负责完整 rollout。

```python
@torch.no_grad()
def rollout(policy, batch):
    trajectories = []

    for audio, reference in zip(
        batch["audio"],
        batch["reference"],
    ):
        output = policy.generate(
            audio,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
        )

        trajectories.append({
            "audio": audio,
            "reference": reference,
            "response_ids": output.token_ids,
            "response_text": output.text,
            "old_logprobs": output.logprobs,
        })

    return trajectories
```

这一步必须使用 sampling，而不是纯 beam search。

因为 policy gradient 需要：

$$
\hat y\sim \pi_\theta
$$

如果永远使用确定性的 greedy decoding：

```python
token = argmax(probabilities)
```

探索会非常弱，同一条语音几乎永远产生同一个答案。

但 ASR 又不能温度太高，否则输出会严重失真。可以从：

```python
temperature = 0.7
top_p = 0.95
```

开始。

---

# 七、模块三：Reward

最简单的 ASR reward：

$$
R_{\mathrm{WER}}
================

-\operatorname{WER}(\hat y,y^\ast)
$$

但直接使用负 WER 数值范围不稳定。

更方便的是：

$$
R_{\mathrm{ASR}}
================

1-\min\left(
\operatorname{WER}(\hat y,y^\ast),
1
\right)
$$

于是：

* 完全正确：$R=1$；
* WER 为 $0.3$：$R=0.7$；
* WER 大于等于 $1$：$R=0$。

```python
def asr_reward(reference: str, hypothesis: str) -> float:
    error = word_error_rate(reference, hypothesis)
    return 1.0 - min(error, 1.0)
```

中文通常不能直接使用英文按空格分词的 WER。

你需要明确规范：

* 中文使用 CER；
* 英文使用 WER；
* 中英混合使用统一 tokenizer 或 character/word 混合规则；
* 是否忽略大小写；
* 是否删除标点；
* 数字是否规范化；
* 英文缩写如何处理。

否则模型可能学的不是识别能力，而是 reward normalization 的漏洞。

---

# 八、不要只用 WER reward

只优化 WER 可能产生一些退化行为。

例如参考：

```text
请打开空调
```

模型输出：

```text
请打开空调空调空调
```

它虽然有 insertion error，但某些不完善的 reward 可能仍给出较高分。

建议最终 reward 是多项组合：

$$
R
=

\lambda_{\mathrm{asr}}R_{\mathrm{asr}}
+
\lambda_{\mathrm{entity}}R_{\mathrm{entity}}
+
\lambda_{\mathrm{format}}R_{\mathrm{format}}
--------------------------------------------

\lambda_{\mathrm{len}}P_{\mathrm{len}}
$$

其中：

* $R_{\mathrm{asr}}$：整体 WER/CER 奖励；
* $R_{\mathrm{entity}}$：实体、热词、数字等关键内容奖励；
* $R_{\mathrm{format}}$：输出格式正确性；
* $P_{\mathrm{len}}$：异常长度惩罚；
* $\lambda$：各项权重。

如果你的目标是 hotword-aware ASR，可以定义：

$$
R_{\mathrm{entity}}
===================

F_1(\mathcal E(\hat y),\mathcal E(y^\ast))
$$

其中：

* $\mathcal E(\cdot)$：从文本中抽取目标实体集合；
* $F_1$：实体级精确率和召回率的调和平均。

这比仅优化整体 WER 更符合你的研究方向。

---

# 九、模块四：Trajectory

一个 rollout 样本至少保存：

```python
@dataclass
class Trajectory:
    audio_features: torch.Tensor
    response_ids: torch.Tensor
    response_mask: torch.Tensor

    old_logprobs: torch.Tensor

    reward: float
    advantage: float

    reference_text: str
    response_text: str
```

其中：

* `response_ids`：模型生成的 transcript token；
* `response_mask`：哪些 token 应进入 RL loss；
* `old_logprobs`：生成时策略给这些 token 的 log probability；
* `reward`：整句 reward；
* `advantage`：减去 baseline 后的相对收益。

这里最容易出现的 bug 是 token 错位。

假设 decoder 输入是：

```text
<BOS> 我 想 去 北京
```

要预测的是：

```text
我 想 去 北京 <EOS>
```

于是：

```python
decoder_input_ids = ids[:, :-1]
target_ids = ids[:, 1:]
```

log probability 必须 gather `target_ids`：

```python
logits = model(
    audio=audio,
    decoder_input_ids=decoder_input_ids,
).logits

log_probs = logits.log_softmax(dim=-1)

token_log_probs = log_probs.gather(
    dim=-1,
    index=target_ids.unsqueeze(-1),
).squeeze(-1)
```

如果这里错一位，程序仍然可以运行，但模型会学习错误 token。

---

# 十、第一版不要写 PPO，先写 REINFORCE

最小 REINFORCE loss：

$$
\mathcal L_{\mathrm{RL}}
========================

*

A
\sum_{t=1}^{T}
\log\pi_\theta(\hat y_t\mid x,\hat y_{<t})
$$

其中：

* $A$：advantage；
* $\hat y$：模型采样出的 transcript；
* $\pi_\theta$：当前策略。

最小代码：

```python
def reinforce_loss(
    token_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """
    token_logprobs: [B, T]
    response_mask:  [B, T]
    advantages:     [B]
    """
    sequence_logprob = (
        token_logprobs * response_mask
    ).sum(dim=-1)

    loss = -(advantages * sequence_logprob).mean()
    return loss
```

这就是第一个真正的 Speech LLM RL trainer。

---

# 十一、为什么需要 baseline

如果直接使用：

$$
A=R
$$

梯度方差会非常大。

例如一个 batch 奖励为：

```text
0.82, 0.79, 0.84, 0.81
```

这些答案其实差不多，但所有样本都会被正向增强。

可以使用 batch baseline：

$$
A_i
===

R_i-\bar R
$$

其中：

$$
\bar R
======

\frac{1}{B}\sum_{i=1}^{B}R_i
$$

代码：

```python
rewards = torch.tensor(
    [t.reward for t in trajectories],
    device=device,
)

advantages = rewards - rewards.mean()
advantages = advantages / (
    rewards.std() + 1e-6
)
```

这样：

* 高于 batch 平均水平的 transcript：概率提高；
* 低于 batch 平均水平的 transcript：概率下降。

---

# 十二、ASR 更适合 group sampling

对于每条语音，不只生成一个答案，而是生成 $G$ 个：

$$
\hat y_{i,1},\hat y_{i,2},\dots,\hat y_{i,G}
$$

对应 rewards：

$$
R_{i,1},R_{i,2},\dots,R_{i,G}
$$

组内 advantage：

$$
A_{i,j}
=======

\frac{
R_{i,j}-\mu_i
}{
\sigma_i+\epsilon
}
$$

其中：

$$
\mu_i
=====

\frac{1}{G}\sum_{j=1}^{G}R_{i,j}
$$

$$
\sigma_i
========

\sqrt{
\frac{1}{G}
\sum_{j=1}^{G}
(R_{i,j}-\mu_i)^2
}
$$

这种设计与 GRPO 的组内相对评价思路一致；GRPO 最初作为 PPO 的变体被提出，以组内样本构造相对优势并减少 value model 依赖。([arXiv][2])

对于 ASR，它有非常自然的解释：

> 对同一段语音生成多个候选，提高其中识别更准确的候选概率。

例如：

```text
reference:
she needs cetirizine hydrochloride

candidate 1:
she needs cetirizine hydrochloride
reward = 1.0

candidate 2:
she needs hydroxychloroquine
reward = 0.5

candidate 3:
she needs cetirizine
reward = 0.75

candidate 4:
she needs medicine
reward = 0.5
```

RL 会相对提高 candidate 1。

---

# 十三、但纯 WER-GRPO 有一个重要问题

假设一条容易语音的四个候选全部正确：

```text
reward = [1, 1, 1, 1]
```

那么：

$$
\sigma=0
$$

标准化 advantage 几乎全是 0。

这意味着：

> 这条语音不会贡献 RL 梯度。

这通常是合理的，因为模型已经会了。

但如果四个候选全部错误且同样差：

```text
reward = [0, 0, 0, 0]
```

同样没有梯度。

这就意味着：

> 纯组内相对奖励无法从“全部失败”的语音中学习。

解决办法包括：

1. 在 group reward 中加入更细粒度的编辑距离；
2. 混合 SFT loss；
3. 引入全局或移动平均 baseline；
4. 增大采样多样性；
5. 使用 curriculum，让题目处于模型可探索区间。

---

# 十四、最推荐的 loss：RL + SFT

对于 ASR，不建议只训练 RL loss。

使用：

$$
\mathcal L
==========

\lambda_{\mathrm{RL}}\mathcal L_{\mathrm{RL}}
+
\lambda_{\mathrm{SFT}}\mathcal L_{\mathrm{SFT}}
+
\beta\mathcal L_{\mathrm{KL}}
$$

其中：

* $\mathcal L_{\mathrm{RL}}$：优化序列级 WER、实体准确率等；
* $\mathcal L_{\mathrm{SFT}}$：保持 token 级正确转录能力；
* $\mathcal L_{\mathrm{KL}}$：防止当前模型偏离初始 ASR 模型；
* $\lambda_{\mathrm{RL}}$、$\lambda_{\mathrm{SFT}}$：损失权重；
* $\beta$：KL 权重。

一个可用的起始配置：

```python
total_loss = (
    1.0 * rl_loss
    + 0.1 * sft_loss
    + 0.01 * kl_loss
)
```

具体权重需要通过实验确定，这里只是初始量级。

SFT loss 是稳定器：

> 即使当前 rollout 全部很差，模型仍然能从真实转录获得明确监督。

---

# 十五、KL 应该怎么计算

固定一个 reference policy：

$$
\pi_{\mathrm{ref}}
$$

它是 RL 开始前的 SFT 模型。

当前策略为：

$$
\pi_\theta
$$

在采样 token 上，可以近似计算：

$$
\operatorname{KL}*t
\approx
\log\pi*\theta(\hat y_t\mid \cdot)
----------------------------------

\log\pi_{\mathrm{ref}}(\hat y_t\mid \cdot)
$$

代码：

```python
with torch.no_grad():
    ref_logprobs = reference_policy.score(
        audio,
        response_ids,
    )

kl = (
    current_logprobs - ref_logprobs
) * response_mask

kl_loss = kl.sum() / response_mask.sum()
```

严格来说，这是采样估计，不是对整个词表精确求 KL，但实现简单。

---

# 十六、什么时候升级到 PPO

REINFORCE 跑通以后，再加入 old policy ratio：

$$
\rho_t(\theta)
==============

\frac{
\pi_\theta(\hat y_t\mid x,\hat y_{<t})
}{
\pi_{\mathrm{old}}(\hat y_t\mid x,\hat y_{<t})
}
$$

在 log space 中：

$$
\rho_t
======

\exp\left(
\log\pi_\theta
--------------

\log\pi_{\mathrm{old}}
\right)
$$

PPO clipped loss：

$$
\mathcal L_{\mathrm{PPO}}
=========================

*

\mathbb E_t
\left[
\min
\left(
\rho_tA_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t
\right)
\right]
$$

PPO 的核心目的，是允许对 rollout 数据进行若干 minibatch 更新，同时限制策略变化过大。原始 PPO 论文将其描述为交替采样数据与优化 surrogate objective，并通过新的目标函数支持多轮 minibatch 更新。([arXiv][3])

代码：

```python
ratio = torch.exp(
    current_logprobs - old_logprobs
)

unclipped = ratio * advantages[:, None]

clipped = torch.clamp(
    ratio,
    1.0 - clip_eps,
    1.0 + clip_eps,
) * advantages[:, None]

policy_loss = -torch.minimum(
    unclipped,
    clipped,
)

policy_loss = (
    policy_loss * response_mask
).sum() / response_mask.sum()
```

---

# 十七、你的第一个完整训练循环

```python
def train(
    policy,
    reference_policy,
    dataloader,
    optimizer,
):
    for batch in dataloader:

        # --------------------------------
        # 1. Rollout
        # --------------------------------
        with torch.no_grad():
            trajectories = rollout_group(
                policy=policy,
                batch=batch,
                num_samples=4,
            )

        # --------------------------------
        # 2. Reward
        # --------------------------------
        for traj in trajectories:
            traj.reward = asr_reward(
                reference=traj.reference_text,
                hypothesis=traj.response_text,
            )

        # --------------------------------
        # 3. Advantage
        # --------------------------------
        compute_group_advantages(
            trajectories,
        )

        # --------------------------------
        # 4. Collate trajectories
        # --------------------------------
        rl_batch = collate_trajectories(
            trajectories,
        )

        # --------------------------------
        # 5. Current policy log probabilities
        # --------------------------------
        current_logprobs = policy.score(
            audio=rl_batch.audio,
            response_ids=rl_batch.response_ids,
        )

        # --------------------------------
        # 6. Reference log probabilities
        # --------------------------------
        with torch.no_grad():
            ref_logprobs = reference_policy.score(
                audio=rl_batch.audio,
                response_ids=rl_batch.response_ids,
            )

        # --------------------------------
        # 7. PPO loss
        # --------------------------------
        rl_loss = ppo_loss(
            current_logprobs=current_logprobs,
            old_logprobs=rl_batch.old_logprobs,
            advantages=rl_batch.advantages,
            response_mask=rl_batch.response_mask,
        )

        # --------------------------------
        # 8. KL penalty
        # --------------------------------
        kl_loss = sampled_kl_loss(
            current_logprobs=current_logprobs,
            ref_logprobs=ref_logprobs,
            response_mask=rl_batch.response_mask,
        )

        # --------------------------------
        # 9. Teacher-forced SFT
        # --------------------------------
        sft_loss = policy.sft_loss(
            audio=batch["audio"],
            labels=batch["labels"],
        )

        # --------------------------------
        # 10. Optimization
        # --------------------------------
        loss = (
            rl_loss
            + 0.1 * sft_loss
            + 0.01 * kl_loss
        )

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            max_norm=1.0,
        )

        optimizer.step()
```

这个循环已经是一个真正的、单机同步 Speech LLM RL 框架。

---

# 十八、第一阶段应该监控哪些指标

至少记录：

```text
train/reward_mean
train/reward_std
train/wer
train/entity_f1

train/rl_loss
train/sft_loss
train/kl
train/clip_fraction

train/response_length
train/grad_norm
train/entropy
```

尤其关注四个诊断量。

## 1. Reward 上升但 WER 不下降

可能原因：

* reward 实现有漏洞；
* normalization 不一致；
* 模型在 reward hacking；
* 训练集 reward 与验证集指标不同。

## 2. KL 快速上升

表示模型偏离 reference 太快。

可能需要：

* 降低 learning rate；
* 增大 KL 系数；
* 减少 PPO epochs；
* 减小 clip range。

## 3. Entropy 快速降为零

模型生成趋于确定，探索消失。

## 4. Response length 异常变化

例如从正常 20 tokens 变成 3 tokens，通常表示模型学会通过截短逃避错误。

---

# 十九、数据流一定要分成两条

ASR RL 中应保留两条数据路径。

## 路径 A：SFT 路径

```text
audio
reference transcript
↓
teacher forcing
↓
cross-entropy
```

## 路径 B：RL 路径

```text
audio
↓
模型自由生成 transcript
↓
WER / entity reward
↓
policy gradient
```

两条路径共用同一个模型，但不能混淆。

尤其不要拿 `reference transcript` 计算 RL token logprob；RL loss 必须作用于模型自己生成的 transcript。

---

# 二十、我对你的具体建议

结合你现在做的语音、热词检索和 contextual ASR，第一版不要以“整体 WER 最小化”为唯一目标。

更有研究价值的是：

$$
R
=

(1-\operatorname{WER})
+
\lambda_1 F_1^{\mathrm{hotword}}
+
\lambda_2 R^{\mathrm{semantic}}
-------------------------------

\lambda_3 P^{\mathrm{hallucination}}
$$

重点研究：

> sequence-level RL 是否能让 Speech LLM 更好地利用检索到的 hotword，同时不增加普通词替换和 hallucination？

实验可以比较：

1. 纯 SFT；
2. SFT + WER reward；
3. SFT + hotword reward；
4. SFT + WER + hotword reward；
5. 不同错误类型奖励：

   * insertion；
   * deletion；
   * substitution；
   * entity substitution。

这比单纯“复现一个 Speech PPO 框架”更容易形成论文问题。

最终把问题压缩为一句话：

$$
\boxed{
\text{Speech RL 框架}
===================

\text{自由生成转录}
+
\text{序列级打分}
+
\text{重新计算生成 token 概率}
+
\text{按 advantage 更新模型}
}
$$

第一版只需要单 GPU、同步 rollout、REINFORCE、WER reward 和 SFT 辅助损失。PPO、GRPO、Ray、SGLang、Megatron 都是后续优化，不是起点。

[1]: https://huggingface.co/docs/transformers/model_doc/speech-encoder-decoder "https://huggingface.co/docs/transformers/model_doc/speech-encoder-decoder"
[2]: https://arxiv.org/abs/2402.03300 "https://arxiv.org/abs/2402.03300"
[3]: https://arxiv.org/abs/1707.06347 "https://arxiv.org/abs/1707.06347"
