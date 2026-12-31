"""Policy：Speech LLM 策略模型，封装 generate / score / sft_loss 三个接口。

- generate_group：对一条语音采样 G 个候选转录（rollout 用，no_grad）；
- score：对模型自己生成的 response 重算逐 token logprob（RL loss 用，带梯度）；
- sft_loss：teacher forcing 的交叉熵（SFT 辅助路径）。

注意 TODO.md 第五节：generate() 和 score() 是两件事；
score() 必须计算生成 token 的概率，而不是参考答案 token 的概率。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

from qwen_asr.inference.qwen3_asr import Qwen3ASRModel  # noqa: F401  注册 Auto 类
from transformers import AutoModel, AutoProcessor

from speech_rl import npu_compat as device_utils
from speech_rl.trajectory import RlBatch

IM_END_ID = 151645      # <|im_end|>，response 的 eos
PAD_ID = 151643         # <|endoftext|>


@dataclass
class Sample:
    prompt_ids: List[int]
    response_ids: List[int]
    raw_text: str
    input_features: torch.Tensor   # [n_mels, T]
    feature_mask: torch.Tensor     # [T]


class SpeechPolicy:
    def __init__(
        self,
        model_path: str,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        freeze_audio_encoder: bool = True,
    ):
        self.device = device or device_utils.get_device()
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path, dtype=dtype).to(self.device)
        if freeze_audio_encoder:
            n_frozen = 0
            for name, p in self.model.named_parameters():
                if "audio_tower" in name:
                    p.requires_grad_(False)
                    n_frozen += p.numel()
            print(f"[policy] freeze audio_tower: {n_frozen / 1e6:.1f}M params")
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[policy] trainable params: {n_train / 1e6:.1f}M")

    # ------------------------------------------------------------------
    # prompt 构造
    # ------------------------------------------------------------------
    def build_prompt(self, context: str = "") -> str:
        messages = [
            {"role": "system", "content": context or ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

    # ------------------------------------------------------------------
    # rollout：采样 G 个候选
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_group(
        self,
        audio: np.ndarray,
        context: str = "",
        group_size: int = 4,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
    ) -> List[Sample]:
        self.model.eval()
        prompt = self.build_prompt(context)
        inputs = self.processor(
            text=[prompt] * group_size,
            audio=[audio] * group_size,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(self.device).to(self.dtype)
        prompt_len = inputs["input_ids"].shape[1]

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )

        samples = []
        for i in range(group_size):
            seq = out.sequences[i, prompt_len:].tolist()
            # 保留到第一个 <|im_end|>（含），其后的都是 padding
            if IM_END_ID in seq:
                seq = seq[: seq.index(IM_END_ID) + 1]
            raw = self.processor.tokenizer.decode(seq, skip_special_tokens=True)
            samples.append(
                Sample(
                    prompt_ids=inputs["input_ids"][i].tolist(),
                    response_ids=seq,
                    raw_text=raw,
                    input_features=inputs["input_features"][i].float().cpu(),
                    feature_mask=inputs["feature_attention_mask"][i].cpu(),
                )
            )
        return samples

    # ------------------------------------------------------------------
    # score：重算生成 token 的 logprob（带梯度，供 RL loss 使用）
    # ------------------------------------------------------------------
    def score(
        self, batch: RlBatch, return_entropy: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """返回 tok_lp [N, L_max]：tok_lp[i, p] = log pi(token_{p+1} | 前缀)。

        对齐约定见 trajectory.py docstring。masked 位置的值为 0（被 response_mask 乘掉）。
        """
        self.model.train()
        input_ids = batch.input_ids.to(self.device)
        out = self.model.thinker(
            input_ids=input_ids,
            input_features=batch.input_features.to(self.device).to(self.dtype),
            feature_attention_mask=batch.feature_mask.to(self.device),
            attention_mask=batch.attention_mask.to(self.device),
        )
        logits = out.logits.float()
        logps = logits[:, :-1].log_softmax(dim=-1)
        targets = input_ids[:, 1:]
        tok_lp = logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        tok_lp = torch.cat(
            [tok_lp, torch.zeros_like(tok_lp[:, :1])], dim=1
        )  # [N, L_max]，最后一列无定义补 0

        entropy = None
        if return_entropy:
            ent = -(logps.exp() * logps).sum(dim=-1)
            entropy = torch.cat([ent, torch.zeros_like(ent[:, :1])], dim=1)
        return tok_lp, entropy

    # ------------------------------------------------------------------
    # SFT 辅助路径：teacher forcing
    # ------------------------------------------------------------------
    def sft_loss(
        self,
        audios: List[np.ndarray],
        references: List[str],
        languages: Optional[List[Optional[str]]] = None,
        context: str = "",
    ) -> torch.Tensor:
        """对 reference 做 teacher forcing 的 CE loss（带梯度）。

        目标文本格式与模型输出格式一致：
            "language {lang}<asr_text>{ref}<|im_end|>"（lang 未知时只有 "{ref}<|im_end|>"）
        """
        self.model.train()
        if languages is None:
            languages = [None] * len(audios)
        prompts = [self.build_prompt(context) for _ in audios]
        inputs = self.processor(text=prompts, audio=list(audios), return_tensors="pt", padding=True)
        prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()

        full_ids, labels = [], []
        for i, (ref, lang) in enumerate(zip(references, languages)):
            pl = int(prompt_lens[i])
            p_ids = inputs["input_ids"][i, :pl].tolist()
            target_text = (f"language {lang}<asr_text>" if lang else "") + ref
            t_ids = self.processor.tokenizer(
                target_text, add_special_tokens=False
            )["input_ids"] + [IM_END_ID]
            full_ids.append(p_ids + t_ids)
            labels.append([-100] * pl + t_ids)

        l_max = max(len(s) for s in full_ids)
        batch_ids = torch.full((len(full_ids), l_max), PAD_ID, dtype=torch.long)
        batch_labels = torch.full((len(full_ids), l_max), -100, dtype=torch.long)
        batch_attn = torch.zeros((len(full_ids), l_max), dtype=torch.long)
        for i, (ids, lab) in enumerate(zip(full_ids, labels)):
            batch_ids[i, : len(ids)] = torch.tensor(ids)
            batch_labels[i, : len(lab)] = torch.tensor(lab)
            batch_attn[i, : len(ids)] = 1

        out = self.model.thinker(
            input_ids=batch_ids.to(self.device),
            input_features=inputs["input_features"].to(self.device).to(self.dtype),
            feature_attention_mask=inputs["feature_attention_mask"].to(self.device),
            attention_mask=batch_attn.to(self.device),
            labels=batch_labels.to(self.device),
        )
        return out.loss

    # ------------------------------------------------------------------
    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save(self, path: str) -> None:
        generation_config = self.model.generation_config
        temperature = generation_config.temperature
        generation_config.temperature = None
        try:
            self.model.save_pretrained(path)
        finally:
            generation_config.temperature = temperature
        self.processor.save_pretrained(path)
