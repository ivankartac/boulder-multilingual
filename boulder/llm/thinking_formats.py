from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class ThinkingFormat:
    family: str
    bos: str = ""
    # Per-role turn markers (ChatML by default)
    system_open: str = "<|im_start|>system\n"
    system_close: str = "<|im_end|>\n"
    user_open: str = "<|im_start|>user\n"
    user_close: str = "<|im_end|>\n"
    assistant_open: str = "<|im_start|>assistant\n"
    assistant_close: str = "<|im_end|>\n"
    tool_open: str = "<|im_start|>tool\n"
    tool_close: str = "<|im_end|>\n"
    # Optional prefix prepended to the system turn's content (Gemma uses
    # this to inject `<|think|>` to enable thinking mode)
    system_content_prefix: str = ""
    # Optional block emitted once, between any system turn and the first user
    # turn (Mistral uses this for `[MODEL_SETTINGS]...[/MODEL_SETTINGS]`)
    first_user_prefix: str = ""
    cot_open: str = "<think>\n"
    cot_close: str = "</think>"
    after_cot_close: str = "\n\n"
    # Render the budget-continuation prompt after the forced close with the
    # reasoning switch off (system_content_prefix / first_user_prefix)
    continuation_without_reasoning_switch: bool = False
    # If True, the entire budget flow runs in raw mode (two-phase generate
    # rather than chat-streaming + raw-mode continuation)
    raw_budget_mode: bool = False

    def without_reasoning_switch(self) -> "ThinkingFormat":
        return replace(self, system_content_prefix="", first_user_prefix="")

    def render(self, messages: list[dict]) -> str:
        parts: list[str] = [self.bos]
        seen_user = False
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content") or ""
            if role == "system":
                if self.system_content_prefix not in content:
                    content = self.system_content_prefix + content
                parts.append(f"{self.system_open}{content}{self.system_close}")
            elif role == "assistant":
                parts.append(f"{self.assistant_open}{content}{self.assistant_close}")
            elif role == "tool":
                parts.append(f"{self.tool_open}{content}{self.tool_close}")
            else:
                if role == "user" and not seen_user:
                    parts.append(self.first_user_prefix)
                    seen_user = True
                parts.append(f"{self.user_open}{content}{self.user_close}")
        return "".join(parts)

    def closed_thought(self, thinking: str, exit_phrase: str | None = None) -> str:
        tail = f"\n{exit_phrase}\n" if exit_phrase is not None else ""
        return f"{self.cot_open}{thinking}{tail}{self.cot_close}{self.after_cot_close}"

    def continuation_prompt(
        self,
        messages: list[dict],
        thinking: str,
        exit_phrase: str | None = None,
        without_reasoning_switch: bool | None = None,
    ) -> str:
        """Raw prompt with the assistant turn pre-filled with `thinking` (+ `exit_phrase`)
        and a forced close tag, so generation continues with the final answer.
        There is deliberately no `assistant_close`."""
        if without_reasoning_switch is None:
            without_reasoning_switch = self.continuation_without_reasoning_switch
        base_fmt = self.without_reasoning_switch() if without_reasoning_switch else self
        return base_fmt.render(messages) + self.assistant_open + self.closed_thought(thinking, exit_phrase)

    def strip_cot_tags(self, text: str) -> str:
        return text.removeprefix(self.cot_open).removesuffix(self.cot_close)

    def split_at_close(self, output: str) -> tuple[str, str] | None:
        if not self.cot_close or self.cot_close not in (output or ""):
            return None
        before, _, answer = output.rpartition(self.cot_close)
        opener = self.cot_open.strip()
        if opener:
            before = before.replace(opener, "")
        return before.strip(), answer

    def generated_reasoning(self, output: str) -> str:
        split = self.split_at_close(output)
        return split[0] if split else ""


# Qwen: ChatML — `<|im_start|>{role}\n...<|im_end|>\n`, `<think>...</think>`
QWEN_FORMAT = ThinkingFormat(family="qwen")


# Gemma 4: `<bos>` + `<|turn>{role}\n...<turn|>\n` (assistant role = `model`),
# with `<|think|>` injected into the system turn to enable thinking, and
# `<|channel>thought\n...<channel|>` wrapping the reasoning
GEMMA_FORMAT = ThinkingFormat(
    family="gemma",
    bos="<bos>",
    system_open="<|turn>system\n", system_close="<turn|>\n",
    user_open="<|turn>user\n", user_close="<turn|>\n",
    assistant_open="<|turn>model\n", assistant_close="<turn|>\n",
    tool_open="<|turn>tool\n", tool_close="<turn|>\n",
    system_content_prefix="<|think|>\n",
    cot_open="<|channel>thought\n",
    cot_close="<channel|>",
    after_cot_close="",
    continuation_without_reasoning_switch=True,
)


# Mistral Medium 3.5: `<s>` + per-role markers, a one-shot `[MODEL_SETTINGS]`
# block before the first user turn, and `[THINK]...[/THINK]` around the reasoning.
MISTRAL_FORMAT = ThinkingFormat(
    family="mistral",
    bos="<s>",
    system_open="[SYSTEM_PROMPT]", system_close="[/SYSTEM_PROMPT]",
    user_open="[INST]", user_close="[/INST]",
    # Mistral has no explicit assistant opener. The assistant turn starts
    # immediately after [/INST] and closes with </s>.
    assistant_open="", assistant_close="</s>",
    tool_open="[TOOL_RESULTS]", tool_close="[/TOOL_RESULTS]",
    first_user_prefix='[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]',
    cot_open="[THINK]",
    cot_close="[/THINK]",
    raw_budget_mode=True,
)


FORMATS: list[ThinkingFormat] = [QWEN_FORMAT, GEMMA_FORMAT, MISTRAL_FORMAT]


def get_format(model_name: str) -> Optional[ThinkingFormat]:
    name = (model_name or "").rsplit("/", 1)[-1].lower()
    for fmt in FORMATS:
        if name.startswith(fmt.family.lower()):
            return fmt
    return None


def require_format(model_name: str, purpose: str) -> ThinkingFormat:
    fmt = get_format(model_name)
    if fmt is None:
        raise ValueError(
            f"No thinking format registered for model {model_name!r}; cannot {purpose}. "
            "Add a ThinkingFormat in boulder/llm/thinking_formats.py."
        )
    return fmt
