import json
import logging
import re
import threading
import time
from pathlib import Path

import httpx
import ollama
import requests

logger = logging.getLogger(__name__)
from jinja2 import Environment, FileSystemLoader

TEMPLATE_DIR = Path(__file__).resolve().parent / "prompt_templates"
ENV = Environment(loader=FileSystemLoader(TEMPLATE_DIR))

PROMPT_AMOUNT = ENV.get_template("parser/parse_amount.jinja")
PROMPT_DISTANCE = ENV.get_template("parser/parse_distance.jinja")
PROMPT_RESTAURANT_NAMES = ENV.get_template("parser/parse_restaurant_names.jinja")
PROMPT_ORDER = ENV.get_template("parser/parse_order.jinja")
PROMPT_FREQUENCY = ENV.get_template("parser/parse_frequency.jinja")
PROMPT_DIRECTIONS = ENV.get_template("parser/parse_directions.jinja")
PROMPT_TIME = ENV.get_template("parser/parse_time.jinja")

AMOUNT_SUBJECTS = {
    "train_ticket_price": "train ticket prices",
    "accommodation_price": "accommodation prices",
}
DEFAULT_AMOUNT_SUBJECT = "train ticket prices"


class ParserCallError(Exception):
    pass

class ResponseParser:
    def __init__(
        self,
        model: str,
        host: str,
        timeout: int = 120,
        retries: int = 3,
        retry_delay: int = 1,
        retry_temperature: float = 1.0,
        think: bool = False,
        api: str = "ollama",
        provider: list[str] | None = None,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        self.api = api
        self.provider = provider
        self.reasoning_effort = reasoning_effort
        self.strict = False
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        self._usage_lock = threading.Lock()
        if api == "openrouter":
            from boulder.llm.clients import OpenRouterClient
            self.or_client = OpenRouterClient()
            self.client = None
        else:
            self.client = ollama.Client(host=host, timeout=timeout)
        self.temperature = 0.0
        self.retries = retries
        self.retry_delay = retry_delay
        self.retry_temperature = retry_temperature
        self._think: bool | None = think

    def _chat_openrouter(self, messages: list[dict], temperature: float):
        payload = {"model": self.model, "messages": list(messages), "temperature": temperature,
                   "response_format": {"type": "json_object"},
                   "reasoning": ({"enabled": True, "effort": self.reasoning_effort} if self.reasoning_effort
                                 else {"enabled": False}),
                   "max_tokens": 4096 if self.reasoning_effort else 1024}
        if self.provider:
            payload["provider"] = {"order": list(self.provider), "only": list(self.provider),
                                   "allow_fallbacks": False}
        r = self.or_client.make_api_call(payload)
        u = (r or {}).get("usage") or {}
        with self._usage_lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += u.get("prompt_tokens") or 0
            self.usage["completion_tokens"] += u.get("completion_tokens") or 0
            self.usage["cost"] += u.get("cost") or 0.0
        if not r or not r.get("choices"):
            raise ParserCallError(f"OpenRouter parser call returned no choices: {str(r)[:300]}")
        return {"message": {"content": r["choices"][0]["message"].get("content") or ""}}

    def _chat(self, messages: list[dict], temperature: float):
        if self.api == "openrouter":
            return self._chat_openrouter(messages, temperature)
        kwargs = dict(
            model=self.model,
            messages=messages,
            format="json",
            options={"temperature": temperature},
        )
        if self._think is not None:
            kwargs["think"] = self._think
        try:
            return self.client.chat(**kwargs)
        except ollama.ResponseError as e:
            if self._think is not None and "think" in str(e).lower():
                logger.warning(
                    "Parser model %s does not support the 'think' flag; "
                    "disabling it for subsequent calls.", self.model
                )
                self._think = None
                kwargs.pop("think", None)
                return self.client.chat(**kwargs)
            raise

    def _parse_with_llm(
        self,
        prompt: str,
        json_field: str = None,
    ):
        messages = [{"role": "user", "content": prompt}]
        temperature = self.temperature
        retries_left = self.retries

        call_failures = 0
        while retries_left > 0:
            try:
                response = self._chat(messages, temperature)
            except (ParserCallError, requests.exceptions.RequestException) as e:
                call_failures += 1
                if call_failures > 8:
                    raise ParserCallError(f"parser call failed {call_failures} times: {e}") from e
                wait = min(10 * 2 ** (call_failures - 1), 120)
                logger.warning("Parser call failed (%s); retry %d/8 in %ds", str(e)[:200], call_failures, wait)
                time.sleep(wait)
                continue
            except httpx.ReadTimeout:
                logger.warning("Timeout reading response from model %s", self.model)
                time.sleep(self.retry_delay)
                logger.info("Retrying... (%d retries left)", retries_left)
                retries_left -= 1
                continue

            content = response["message"]["content"]
            logger.warning("Raw parser output: %s", content)
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            try:
                try:
                    result = json.loads(content)
                except json.JSONDecodeError:
                    # Models that write a sentence before the JSON (e.g. Claude): use the last {...} object
                    objs = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", content, re.S)
                    if not objs:
                        raise
                    result = json.loads(objs[-1])
                if json_field:
                    if self.strict and (not isinstance(result, dict) or json_field not in result):
                        raise json.JSONDecodeError(f"no field {json_field!r}", content, 0)
                    result = result.get(json_field) if isinstance(result, dict) else None
                return result

            except json.JSONDecodeError as e:
                logger.warning("Error parsing answer: %s", content)
                logger.warning("Error: %s", e)
                time.sleep(self.retry_delay)
                logger.info("Retrying... (%d retries left)", retries_left)
                retries_left -= 1
                temperature = self.retry_temperature

        if self.strict:
            raise ParserCallError(f"no parseable JSON from {self.model} after {self.retries} attempts")
        return None

    def parse_answer(self, answer: str, answer_type: str, context=None, task_name: str | None = None):
        if not answer:
            return None
        if answer_type == "amount":
            return self.parse_amount(answer, task_name=task_name)
        elif answer_type == "restaurants":
            return self.parse_restaurant_names(answer, context)
        elif answer_type == "distance":
            return self.parse_distance(answer)
        elif answer_type == "directions":
            return self.parse_directions(answer, context)
        elif answer_type == "order":
            return self.parse_order(answer, context)
        elif answer_type == "frequency":
            return self.parse_frequency(answer)
        elif answer_type == "times":
            return self.parse_time(answer)
        else:
            raise ValueError(f"Invalid answer type: {answer_type}")

    def parse_amount(self, answer: str, task_name: str | None = None) -> float:
        subject = AMOUNT_SUBJECTS.get(task_name, DEFAULT_AMOUNT_SUBJECT)
        prompt = PROMPT_AMOUNT.render(answer=answer, subject=subject)
        return self._parse_with_llm(prompt, json_field="total_price")

    def parse_restaurant_names(self, answer: str, context: list[str]) -> list[str]:
        prompt = PROMPT_RESTAURANT_NAMES.render(
            restaurant_names=", ".join(context),
            answer=answer,
        )
        return self._parse_with_llm(prompt, json_field="restaurant_names")

    def parse_distance(self, answer: str) -> float:
        prompt = PROMPT_DISTANCE.render(answer=answer)
        return self._parse_with_llm(prompt, json_field="distance")

    def parse_directions(self, answer: str, context: dict) -> str:
        asked_direction = context["asked_direction"]
        prompt = PROMPT_DIRECTIONS.render(
            attraction_name=context["attraction_name"].title(),
            asked_direction=asked_direction,
            restaurant_name=context["restaurant_name"].title(),
            answer=answer,
        )
        return self._parse_with_llm(prompt, json_field=f"is_{asked_direction}")

    def parse_order(self, answer: str, context: list[str]) -> list[str]:
        prompt = PROMPT_ORDER.render(
            attraction_names=", ".join(context),
            answer=answer,
        )
        result = self._parse_with_llm(prompt)
        if isinstance(result, dict):
            return result.get("order")
        if isinstance(result, list) and result and isinstance(result[0], dict):
            return result[0].get("order")
        return result

    def parse_frequency(self, answer: str) -> float:
        prompt = PROMPT_FREQUENCY.render(answer=answer)
        return self._parse_with_llm(prompt, json_field="average_interval_minutes")

    def parse_time(self, answer: str) -> str:
        prompt = PROMPT_TIME.render(answer=answer)
        return self._parse_with_llm(prompt, json_field="latest_departure_time")
