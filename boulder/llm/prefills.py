import random

PREFILL_TEXTS: list[str] = [
    "Considering the limited time by the user, I have to give the solution based on the thinking directly now.",
    "Given the time constraints, I should stop reasoning here and provide my answer based on what I have so far.",
    "I've spent enough time thinking; I'll now commit to a final answer using the reasoning above.",
    "Time is limited, so I'll wrap up my reasoning and give the best answer I can from what I've worked out.",
    "I need to stop here and deliver a solution directly, based on the thinking done so far.",
    "The user is waiting, so let me finalize my answer now from the reasoning above rather than continuing.",
]


def sample_prefill(rng: random.Random | None = None) -> str:
    return (rng or random).choice(PREFILL_TEXTS)


def recorded_thinking(thinking: str, exit_phrase: str | None) -> str:
    return thinking if exit_phrase is None else f"{thinking}\n{exit_phrase}"
