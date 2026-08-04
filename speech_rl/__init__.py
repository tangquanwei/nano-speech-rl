"""speech_rl：Speech LLM 最小 RL 框架（见 TODO.md）。"""

from speech_rl import npu_compat

__all__ = [
    "npu_compat",
    "policy",
    "sampler",
    "reward",
    "trajectory",
    "trainer",
    "dataset",
    "train",
]
