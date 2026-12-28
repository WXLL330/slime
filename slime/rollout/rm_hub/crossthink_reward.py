"""Rule-based reward for the CrossThink mini GRPO set.

Use with slime:
--custom-rm-path slime.rollout.rm_hub.crossthink_reward.reward_func

Multiple choice: the last "The answer is (X)" must name the label letter.
Math: the last \\boxed{} must match the label (slime's verl grader).
Truncated responses get 0 so over-long reasoning is never rewarded.
"""

import re

from slime.rollout.rm_hub.math_utils import grade_answer_verl
from slime.utils.types import Sample

MCQ_ANSWER = re.compile(r"[Tt]he answer is \(([A-J])\)")


def score(response: str, label: str, fmt: str, truncated: bool) -> int:
    if truncated:
        return 0
    if fmt == "math":
        return int(grade_answer_verl(response, label))
    letters = MCQ_ANSWER.findall(response)
    return int(bool(letters) and letters[-1] == label)


async def reward_func(args, sample: Sample, **kwargs) -> int:
    return score(sample.response, sample.label, sample.metadata["format"], sample.status == Sample.Status.TRUNCATED)
