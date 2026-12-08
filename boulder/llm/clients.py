import dataclasses
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import ollama
import requests

from .prefills import recorded_thinking, sample_prefill
from .thinking_formats import ThinkingFormat, require_format
from .utils import (
    convert_to_openrouter_format,
    parse_tool_arguments,
    validate_and_sanitize_tool_calls,
)

logger = logging.getLogger(__name__)


def answer_after_forced_close(raw: str, fmt: ThinkingFormat, model: str, token_usage: dict | None, where: str) -> str:
    split = fmt.split_at_close(raw)
    if split is None:
        return raw
    reasoning, answer = split
    if reasoning:
        logger.warning(
            "%s: %s generated its own %s after the forced close (%s completion tokens, "
            "%d chars of reasoning before the tag) -- it re-opened reasoning.",
            where, model, fmt.cot_close, (token_usage or {}).get("completion_tokens"), len(reasoning),
        )
    return answer.lstrip()


def budget_response(budget_hit: bool, content: str, thinking: str, raw_content: str,
                    token_usage: dict, done_reason: str | None) -> dict:
    return {
        "budget_hit": budget_hit,
        "raw_content": raw_content,
        "token_usage": token_usage,
        "done_reason": done_reason,
        "message": {
            "role": "assistant",
            "content": content,
            "thinking": thinking,
            "tool_calls": [],
        }
    }


def reasoning_token_count(token_usage: dict | None) -> int | None:
    return ((token_usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")


@dataclass
class LLMResult:
    content: str | None
    reasoning: str | None
    tool_calls_made: list[dict] = field(default_factory=list)
    budget_hit: bool = False
    token_usage: dict | None = None
    finish_reason: str | None = None
    # Budget-hit samples only: the generated text before stripping anything,
    # so a model that re-opens reasoning after the forced close is visible.
    raw_content: str | None = None


class OllamaClient:
    def __init__(self, host: str = "http://localhost:11434"):
        self.host = host
        self.client = ollama.Client(host=self.host)

    def close(self) -> None:
        self.client._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def list_models(self) -> list[str]:
        return [m.model for m in self.client.list()["models"]]

    def chat(
        self,
        model: str,
        messages: list[dict],
        think: bool = False,
        options: dict | None = None,
        tool_schemas: list[dict] | None = None,
        tool_handler: Callable | None = None,
        max_tool_iterations: int = 10,
        token_budget: int | None = None,
    ) -> LLMResult:
        client = self.client
        messages = list(messages)

        chat_params: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "think": think,
            "options": options,
        }
        if tool_schemas:
            chat_params["tools"] = tool_schemas

        tool_calls_made: list[dict] = []

        sanitized_messages = validate_and_sanitize_tool_calls(chat_params["messages"])
        chat_params_sanitized = chat_params.copy()
        chat_params_sanitized["messages"] = sanitized_messages

        fmt = require_format(model, "apply token budget") if token_budget and think else None
        response = self.send(client, chat_params_sanitized, fmt, token_budget)
        if response is None:
            return LLMResult(content="", reasoning=None, tool_calls_made=tool_calls_made)

        budget_hit_any = self.response_budget_hit(response)

        iteration = 0
        while (
            "tool_calls" in response["message"]
            and response["message"]["tool_calls"]
            and iteration < max_tool_iterations
        ):
            iteration += 1

            for tool_call in response["message"]["tool_calls"]:
                if tool_handler:
                    tool_name, tool_args, tool_id, result = tool_handler(
                        tool_call, messages
                    )
                else:
                    tool_id = tool_call.get("id", str(uuid.uuid4()))
                    tool_name = tool_call["function"]["name"]
                    tool_args = parse_tool_arguments(
                        tool_call["function"]["arguments"]
                    )

                    result = {
                        "error": f"No tool handler provided for tool: {tool_name}"
                    }

                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tool_id,
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": tool_args,
                                },
                            }
                        ],
                    })

                    messages.append({
                        "role": "tool",
                        "id": tool_id,
                        "content": json.dumps(result),
                    })

                tool_calls_made.append({
                    "id": tool_id,
                    "name": tool_name,
                    "arguments": tool_args,
                    "result": result,
                })

            chat_params["messages"] = messages

            sanitized_messages = validate_and_sanitize_tool_calls(
                chat_params["messages"]
            )
            chat_params_sanitized = chat_params.copy()
            chat_params_sanitized["messages"] = sanitized_messages

            response = self.send(client, chat_params_sanitized, fmt, token_budget,
                                  f" during tool iteration {iteration}")
            if response is None:
                return LLMResult(content="", reasoning=None, tool_calls_made=tool_calls_made)

            budget_hit_any = budget_hit_any or self.response_budget_hit(response)

        extra = response if isinstance(response, dict) else {}
        return LLMResult(
            content=response["message"]["content"],
            reasoning=response["message"].get("thinking", None),
            tool_calls_made=tool_calls_made,
            budget_hit=budget_hit_any,
            token_usage=extra.get("token_usage"),
            finish_reason=extra.get("done_reason"),
            raw_content=extra.get("raw_content"),
        )

    def send(self, client: "ollama.Client", chat_params: dict, fmt: ThinkingFormat | None,
              token_budget: int | None, where: str = ""):
        try:
            if fmt is None:
                return client.chat(**chat_params)
            budget_method = self.chat_with_budget_raw if fmt.raw_budget_mode else self.chat_with_budget
            return budget_method(client, chat_params, token_budget, fmt)
        except ollama.ResponseError as e:
            logger.warning(
                "Ollama returned %s for model %s%s: %s. Returning empty LLMResult so the batch continues.",
                e.status_code, chat_params["model"], where, e.error,
            )
            return None

    @staticmethod
    def response_budget_hit(response) -> bool:
        return bool(response.get("budget_hit", False)) if isinstance(response, dict) else False

    def chat_with_budget(
        self,
        client: "ollama.Client",
        chat_params: dict,
        token_budget: int,
        fmt: ThinkingFormat,
    ) -> dict:
        streaming_params = dict(chat_params)
        streaming_params["stream"] = True

        accumulated_thinking = ""
        accumulated_content = ""
        accumulated_tool_calls: list = []
        thinking_token_count = 0
        thinking_finished = False
        budget_triggered = False

        stream = client.chat(**streaming_params)
        try:
            for chunk in stream:
                msg = chunk.get("message", {})
                content_delta = msg.get("content")
                thinking_delta = msg.get("thinking")
                tool_calls = msg.get("tool_calls")

                if content_delta:
                    thinking_finished = True
                    accumulated_content += content_delta
                if thinking_delta:
                    if not thinking_finished:
                        accumulated_thinking += thinking_delta
                        thinking_token_count += 1
                        if thinking_token_count >= token_budget:
                            budget_triggered = True
                            break
                    else:
                        accumulated_thinking += thinking_delta
                if tool_calls:
                    thinking_finished = True
                    accumulated_tool_calls.extend(tool_calls)

                if chunk.get("done"):
                    break
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()

        if not budget_triggered:
            return {
                "budget_hit": False,
                "message": {
                    "role": "assistant",
                    "content": accumulated_content,
                    "thinking": accumulated_thinking or None,
                    "tool_calls": accumulated_tool_calls,
                }
            }

        logger.warning(
            "Token budget (%d) hit during reasoning for %s; prefilling %s and "
            "continuing via raw generate.",
            token_budget, fmt.family, fmt.cot_close,
        )
        prefill_text = sample_prefill()
        prompt = fmt.continuation_prompt(chat_params["messages"], accumulated_thinking, prefill_text)
        gen_resp = client.generate(
            model=chat_params["model"],
            prompt=prompt,
            raw=True,
            options=chat_params.get("options"),
            stream=False,
        )
        raw_content, token_usage, done_reason = self.generate_stats(gen_resp)
        final_content = answer_after_forced_close(
            raw_content, fmt, chat_params["model"], token_usage, "Budget continuation")
        return budget_response(True, final_content, recorded_thinking(accumulated_thinking, prefill_text),
                               raw_content, token_usage, done_reason)

    def chat_with_budget_raw(
        self,
        client: "ollama.Client",
        chat_params: dict,
        token_budget: int,
        fmt: ThinkingFormat,
    ) -> dict:
        """Two-phase raw-mode budget for families where Ollama's chat-time
        reasoning is unreliable (e.g. Mistral, whose template requires an
        explicit [MODEL_SETTINGS] block to enable reasoning).

        Phase 1: render the base prompt ourselves (so the family's reasoning-
            enable block is guaranteed present) and call `generate(raw=True,
            think=False)` with `num_predict=budget` and `stop=[cot_close]`.
            The model opens with `cot_open` on its own. We capture the inner
            reasoning text whether the model closes early (stop) or hits the
            budget (length).
        Phase 2: join base + cot_open + partial_thinking + prefill + cot_close
            and continue via another raw generate, then post-process the same
            way the chat-mode flow does (rpartition on `cot_close` to drop any
            redo-thinking the model emits)."""
        messages = chat_params["messages"]
        options = dict(chat_params.get("options") or {})

        phase1_opts = dict(options)
        phase1_opts["num_predict"] = token_budget
        # Force phase-1 to stop when the model closes thinking on its own
        existing_stop = list(phase1_opts.get("stop") or [])
        if fmt.cot_close not in existing_stop:
            existing_stop.append(fmt.cot_close)
        phase1_opts["stop"] = existing_stop

        r1 = client.generate(
            model=chat_params["model"],
            prompt=fmt.render(messages) + fmt.assistant_open,
            raw=True,
            think=False,
            options=phase1_opts,
            stream=False,
        )
        raw_thinking = r1.get("response") or ""
        done_reason = r1.get("done_reason")

        partial_thinking = fmt.strip_cot_tags(raw_thinking)
        budget_hit = done_reason == "length"

        logger.warning(
            "Phase 1 done for %s (budget=%d, done_reason=%s, budget_hit=%s); %d chars of thinking captured.",
            fmt.family, token_budget, done_reason, budget_hit, len(partial_thinking),
        )

        prefill_text = sample_prefill() if budget_hit else None
        closed_prompt = fmt.continuation_prompt(
            messages, partial_thinking, prefill_text,
            without_reasoning_switch=budget_hit and fmt.continuation_without_reasoning_switch)
        phase2_opts = dict(options)
        r2 = client.generate(
            model=chat_params["model"],
            prompt=closed_prompt,
            raw=True,
            think=False,
            options=phase2_opts,
            stream=False,
        )
        raw_content, token_usage, done_reason = self.generate_stats(r2)
        final_content = answer_after_forced_close(
            raw_content, fmt, chat_params["model"], token_usage, "Budget continuation (raw mode)")
        return budget_response(budget_hit, final_content, recorded_thinking(partial_thinking, prefill_text),
                               raw_content, token_usage, done_reason)

    @staticmethod
    def generate_stats(resp) -> tuple[str, dict, str | None]:
        return (resp.get("response") or "",
                {"prompt_tokens": resp.get("prompt_eval_count"), "completion_tokens": resp.get("eval_count")},
                resp.get("done_reason"))


class OpenRouterClient:
    API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if self.api_key is None:
            raise ValueError(
                "OpenRouter API key is not set. "
                "Set OPENROUTER_API_KEY environment variable."
            )

    def chat(
        self,
        model: str,
        messages: list[dict],
        think: bool = False,
        options: dict | None = None,
        tool_schemas: list[dict] | None = None,
        tool_handler: Callable | None = None,
        max_tool_iterations: int = 10,
        provider: dict | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResult:
        messages = list(messages)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }

        if provider is not None:
            payload["provider"] = provider
        elif "deepseek" in model.lower():
            payload["provider"] = {
                "order": ["atlas-cloud/fp8"],
                "allow_fallbacks": False,
            }

        if options:
            payload.update(self.sampling_params(options))
            if "num_predict" in options or "max_tokens" in options:
                payload["max_tokens"] = self.max_tokens(options)
            if "response_format" in options:
                payload["response_format"] = options["response_format"]

        if think:
            payload["reasoning"] = {"enabled": True}
            if reasoning_effort is not None:
                payload["reasoning"]["effort"] = reasoning_effort
        else:
            payload["reasoning"] = {"enabled": False, "effort": "none"}

        logger.debug("OpenRouter payload: %s", payload)

        if tool_schemas:
            payload["tools"] = tool_schemas

        tool_calls_made: list[dict] = []

        response_json = self.make_api_call(payload)
        token_usage = self.add_token_usage(None, response_json)

        if response_json is None:
            return LLMResult(content="", reasoning=None)

        if "choices" not in response_json or not response_json["choices"]:
            self.log_error(response_json)
            return LLMResult(content=None, reasoning=None)

        message = response_json["choices"][0]["message"]

        # Handle tool calls if present
        iteration = 0
        while (
            "tool_calls" in message
            and message["tool_calls"]
            and iteration < max_tool_iterations
        ):
            iteration += 1

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": message.get("content"),
                "tool_calls": message["tool_calls"],
            }
            # Pass reasoning back unmodified so it carries across tool calls
            # (required by e.g. Gemini and Anthropic with thinking enabled).
            if message.get("reasoning_details"):
                assistant_message["reasoning_details"] = message["reasoning_details"]
            messages.append(assistant_message)

            for tool_call in message["tool_calls"]:
                tool_id = tool_call.get("id", str(uuid.uuid4()))
                tool_name = tool_call["function"]["name"]
                tool_args = tool_call["function"]["arguments"]

                if isinstance(tool_args, str):
                    try:
                        tool_args = json.loads(tool_args)
                    except json.JSONDecodeError:
                        pass

                if tool_handler:
                    temp_messages: list[dict] = []
                    tool_name, tool_args, tool_id, result = tool_handler(
                        tool_call, temp_messages
                    )

                    for msg in temp_messages:
                        if msg["role"] == "tool":
                            if "id" in msg and "tool_call_id" not in msg:
                                msg["tool_call_id"] = msg.pop("id")
                            messages.append(msg)
                else:
                    result = {
                        "error": f"No tool handler provided for tool: {tool_name}"
                    }
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_id,
                        "content": json.dumps(result),
                    })

                tool_calls_made.append({
                    "id": tool_id,
                    "name": tool_name,
                    "arguments": tool_args,
                    "result": result,
                })

            payload["messages"] = messages

            response_json = self.make_api_call(payload)
            token_usage = self.add_token_usage(token_usage, response_json)

            if response_json is None:
                return LLMResult(
                    content="", reasoning=None, tool_calls_made=tool_calls_made
                )

            if "choices" not in response_json or not response_json["choices"]:
                self.log_error(response_json, during_tool_iteration=True)
                return LLMResult(
                    content=None, reasoning=None, tool_calls_made=tool_calls_made
                )

            message = response_json["choices"][0]["message"]

        return LLMResult(
            content=message["content"],
            reasoning=message.get("reasoning", None),
            tool_calls_made=tool_calls_made,
            token_usage=token_usage,
            finish_reason=response_json["choices"][0].get("finish_reason"),
        )

    @staticmethod
    def sampling_params(options: dict | None) -> dict:
        opts = options or {}
        out = {}
        if "temperature" in opts:
            out["temperature"] = opts["temperature"]
        for key in ("top_p", "top_k", "presence_penalty", "frequency_penalty"):
            if opts.get(key) is not None:
                out[key] = opts[key]
        return out

    @staticmethod
    def max_tokens(options: dict | None) -> int:
        opts = options or {}
        return opts.get("max_tokens", opts.get("num_predict", 8192))

    @staticmethod
    def add_token_usage(total: dict | None, response_json: dict | None) -> dict | None:
        usage = (response_json or {}).get("usage")
        if not usage:
            return total
        total = dict(total or {})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            total[key] = total.get(key, 0) + (usage.get(key) or 0)
        reasoning = reasoning_token_count(usage)
        if reasoning is not None:
            total["reasoning_tokens"] = total.get("reasoning_tokens", 0) + reasoning
        if usage.get("cost") is not None:
            total["cost"] = total.get("cost", 0.0) + usage["cost"]
        return total

    MAX_RETRIES = 12
    RETRY_STATUS = {429, 502, 503, 504}

    def make_api_call(self, payload: dict) -> dict | None:
        payload["messages"] = convert_to_openrouter_format(payload["messages"])
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                return self.post(payload)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError) as e:
                err = e
            except requests.exceptions.HTTPError as e:
                if e.response is None or e.response.status_code not in self.RETRY_STATUS:
                    raise
                err = e
            if attempt == self.MAX_RETRIES:
                raise err
            wait = min(10 * 2 ** attempt, 120)
            logger.warning("OpenRouter call failed (%s); retry %d/%d in %ds.",
                           err, attempt + 1, self.MAX_RETRIES, wait)
            time.sleep(wait)

    def post(self, payload: dict) -> dict | None:
        try:
            response = requests.post(
                url=self.API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=600,
            )
            response_json = response.json()
            logger.debug("OpenRouter response: %s", response_json)
            response.raise_for_status()
            return response_json

        except requests.exceptions.RequestException as e:
            logger.error("Error calling OpenRouter API: %s", e)
            if hasattr(e, "response") and e.response is not None:
                logger.error("Response: %s", e.response.text)
                if e.response.status_code == 500:
                    logger.warning(
                        "Internal server error from OpenRouter - returning empty response"
                    )
                    return None
            raise

    @staticmethod
    def log_error(
        response_json: dict, *, during_tool_iteration: bool = False
    ) -> None:
        error_msg = response_json.get("error", {})
        if isinstance(error_msg, dict):
            error_text = error_msg.get("message", str(response_json))
        else:
            error_text = str(error_msg) if error_msg else str(response_json)
        suffix = " during tool iteration" if during_tool_iteration else ""
        logger.error(
            "OpenRouter API returned no choices%s. Error: %s", suffix, error_text
        )
