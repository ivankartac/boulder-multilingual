import argparse
import dataclasses
import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

from jinja2 import Environment, FileSystemLoader, Template

from boulder.domains.db import AttractionDB, HotelDB, RestaurantDB, TrainDB
from boulder.instructions import DEFAULT_LANGUAGE, LANGUAGES, Instruction, sample_instructions
from boulder.response_parser import ResponseParser
from boulder.domains.tools import (
    BaseTool,
    SearchAttractionsTool,
    SearchHotelsTool,
    SearchRestaurantsTool,
    SearchTrainsTool,
    RestaurantReservationTool,
    BookHotelTool,
    BuyTrainTicketsTool,
)

VALID_SETUPS = [
    "baseline",
    "dialogue",
    "dialogue-concise",
    "dialogue-format",
    "baseline-multi-turn",
    "baseline-with-role",
    "baseline-format",
    "dialogue-single-turn",
    "dialogue-reasoning",
    "dialogue-no-tools",
    "dialogue-reduced-domains",
]

ALL_DOMAINS = ["restaurants", "hotels", "attractions", "trains"]

# When --early-stopping is set, stop sweeping to higher token budgets for a task
# once the fraction of outputs that hit the budget drops below this.
EARLY_STOPPING_THRESHOLD = 0.01

DEFAULTS = {
    "models": [],
    "dataset": [],
    "setup_ids": ["baseline", "baseline-format", "dialogue", "dialogue-format"],
    "domains": None,
    "output_dir": None,
    "parser_model": "qwen3.5:35b-a3b-q8_0",
    "api": "ollama",
    "host": "http://localhost:11434",
    "think": False,
    "num_ctx": 16384,
    "num_predict": 8192,
    "temperature": 0.0,
    "seed": 42,
    "token_budget": [],
    "early_stopping": False,
    "skip_parse": False,
    "resume": False,
    "n_samples": 1,
    "n_examples": None,
    "top_k": None,
    "top_p": None,
    "presence_penalty": None,
    "frequency_penalty": None,
    "provider": None,  # OpenRouter only
    "reasoning_effort": None,
    "workers": 1,
}

VALID_ANSWER_TYPES = ["amount", "restaurants", "distance", "order", "directions", "frequency", "times"]

PROMPT_TEMPLATE_DIR = Path(__file__).resolve().parent / "prompt_templates"
PROMPT_ENV = Environment(loader=FileSystemLoader(PROMPT_TEMPLATE_DIR))

# Maps setup id -> (jinja template path relative to prompt_templates/<language>/ or None, is_dialogue)
SETUP_TEMPLATE_PATH_MAPPING = {
    "baseline": (None, False),
    "baseline-with-role": (None, False),
    "baseline-format": (None, False),
    "dialogue": ("dialogue_baseline.jinja", True),
    "dialogue-reduced-domains": ("ablations/dialogue_reduced_domains.jinja", True),
    "dialogue-concise": ("ablations/dialogue_concise.jinja", True),
    "dialogue-format": ("dialogue_format.jinja", True),
    "dialogue-reasoning": ("ablations/dialogue_reasoning.jinja", True),
    "dialogue-no-tools": ("ablations/dialogue_no_tools.jinja", True),
    "dialogue-single-turn": ("ablations/dialogue_single_turn.jinja", True),
    "baseline-multi-turn": (None, False),
}


BASELINE_FORMAT_SUFFIX_TEMPLATE = "baseline_format_suffix.jinja"


def resolve_dialogue_template(template_file: str, language: str) -> Template:
    """Return <language>/<template_file> if it exists, else the English one (en/<template_file>)."""
    if (PROMPT_TEMPLATE_DIR / language / template_file).exists():
        return PROMPT_ENV.get_template(f"{language}/{template_file}")
    return PROMPT_ENV.get_template(f"{DEFAULT_LANGUAGE}/{template_file}")


WEEKDAYS_LOCALIZED = {
    "cs": {
        "Monday": "pondělí", "Tuesday": "úterý", "Wednesday": "středa",
        "Thursday": "čtvrtek", "Friday": "pátek", "Saturday": "sobota",
        "Sunday": "neděle",
    },
    "es": {
        "Monday": "lunes", "Tuesday": "martes", "Wednesday": "miércoles",
        "Thursday": "jueves", "Friday": "viernes", "Saturday": "sábado",
        "Sunday": "domingo",
    },
    "zh": {
        "Monday": "星期一", "Tuesday": "星期二", "Wednesday": "星期三",
        "Thursday": "星期四", "Friday": "星期五", "Saturday": "星期六",
        "Sunday": "星期日",
    },
}

UNITS_INFO_LOCALIZED = {
    "en": {
        "spatial": "\n\nSpatial coordinates are given in meters from the origin, a (0, 0) point in the southwest corner of the map.",
        "sunset": " Sunset time is {sunset_time}.",
    },
    "cs": {
        "spatial": "\n\nProstorové souřadnice jsou uvedeny v metrech od počátku, bodu (0, 0) v jihozápadním rohu mapy.",
        "sunset": " Čas západu slunce je {sunset_time}.",
    },
    "es": {
        "spatial": "\n\nLas coordenadas espaciales se dan en metros desde el origen, un punto (0, 0) en la esquina suroeste del mapa.",
        "sunset": " La hora de la puesta de sol es {sunset_time}.",
    },
    "zh": {
        "spatial": "\n\n空间坐标以米为单位，从原点（地图西南角的 (0, 0) 点）开始计算。",
        "sunset": "日落时间是{sunset_time}。",
    },
}


def localize_weekday(weekday_en: str, language: str) -> str:
    return WEEKDAYS_LOCALIZED.get(language, {}).get(weekday_en, weekday_en)


def load_config(argv: list[str] | None = None) -> argparse.Namespace:
    """Load config from YAML file with CLI overrides.

    Usage:
        python run_inference.py config.yaml [--temperature 0.1 ...]
        python run_inference.py --models qwen3 --dataset data.json ...
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", help="YAML config file")
    parser.add_argument("--models", type=str, nargs="+")
    parser.add_argument("--dataset", type=str, nargs="+")
    parser.add_argument("--setup-ids", type=str, nargs="+")
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--parser-model", type=str)
    parser.add_argument("--api", type=str, choices=["ollama", "openrouter"])
    parser.add_argument("--host", type=str)
    parser.add_argument("--think", action="store_true", default=None)
    parser.add_argument("--num-ctx", type=int)
    parser.add_argument("--num-predict", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-parse", action="store_true", default=None,
                        help="Skip the answer-parsing step (run inference only).")
    parser.add_argument("--resume", action="store_true", default=None,
                        help="Reuse existing outputs in --output-dir instead of overwriting them: "
                             "generate only the (setup, example, sample) combinations that are "
                             "missing, and skip re-parsing answers that were already parsed.")
    parser.add_argument("--n-samples", type=int,
                        help="Number of samples to draw per example when temperature > 0. Default 1.")
    parser.add_argument("--n-examples", type=int,
                        help="Use only the first N examples from each dataset. Default: all.")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--frequency-penalty", type=float)
    parser.add_argument("--token-budget", type=int, nargs="+",
                        help="If thinking exceeds this many tokens, abort and prefill a closing </think> to force an answer "
                             "(Ollama only). 0 disables thinking. "
                             "Accepts multiple values per model (e.g. --token-budget 64 128 256 512).")
    parser.add_argument("--provider", type=str, nargs="+",
                        help="[OpenRouter] provider endpoints in the given order, with no fallbacks (e.g. deepinfra/fp8).")
    parser.add_argument("--reasoning-effort", type=str,
                        help="[OpenRouter] reasoning effort, e.g. low/medium/high, or an int. "
                             "Ignored for samples with a token budget.")
    parser.add_argument("--workers", type=int, help="parallel requests per output file (default = 1)")
    parser.add_argument("--early-stopping", action="store_true", default=None,
                        help="When sweeping token budgets (ascending), stop running higher budgets "
                             "for a task once the fraction of outputs that hit the budget falls below "
                             f"{EARLY_STOPPING_THRESHOLD:.0%}.".replace("%", "%%"))
    args = parser.parse_args(argv)

    config = dict(DEFAULTS)

    if args.config:
        with open(args.config) as f:
            yaml_config = yaml.safe_load(f) or {}
        # Normalize keys: YAML uses underscores, keep consistent
        for key, value in yaml_config.items():
            key = key.replace("-", "_")
            config[key] = value

    for key, value in vars(args).items():
        if key == "config":
            continue
        if value is not None:
            config[key] = value

    if not config["models"]:
        parser.error("models must be specified (in config file or via --models)")
    if not config["dataset"]:
        parser.error("dataset must be specified (in config file or via --dataset)")
    if not config["output_dir"]:
        parser.error("output_dir must be specified (in config file or via --output-dir)")
    for s in config["setup_ids"]:
        if s not in VALID_SETUPS:
            parser.error(f"invalid setup id: {s}")

    # Validate domains: must be a list of domain lists, one per dataset, or None
    domains = config.get("domains")
    if domains is not None:
        if not isinstance(domains, list) or not domains:
            parser.error("domains must be a list of domain lists (one per dataset)")
        # Normalize: if first element is a string, treat as single domain list for all datasets
        if isinstance(domains[0], str):
            domains = [domains]
            config["domains"] = domains
        n_datasets = len(config["dataset"])
        if len(domains) != n_datasets:
            parser.error(
                f"domains has {len(domains)} entries but dataset has {n_datasets}; "
                f"provide one domain list per dataset"
            )
        for i, domain_list in enumerate(domains):
            for d in domain_list:
                if d not in ALL_DOMAINS:
                    parser.error(f"invalid domain '{d}' in domains[{i}]; valid: {ALL_DOMAINS}")

    tb = config.get("token_budget")
    if tb is None:
        config["token_budget"] = []
    elif isinstance(tb, int):
        config["token_budget"] = [tb]
    elif isinstance(tb, list):
        config["token_budget"] = [int(v) for v in tb]
    else:
        parser.error(f"token_budget must be an int or list of ints, got {type(tb).__name__}")

    if config["token_budget"] and config["api"] != "ollama":
        parser.error("token_budget is only supported with api: ollama (OpenRouter models use reasoning_effort)")

    if config.get("provider") or config.get("reasoning_effort") is not None:
        if config["api"] != "openrouter":
            parser.error("provider / reasoning_effort are only supported with api: openrouter")
    if isinstance(config.get("provider"), str):
        config["provider"] = [config["provider"]]
    effort = config.get("reasoning_effort")
    if isinstance(effort, str) and effort.isdigit():
        config["reasoning_effort"] = int(effort)

    config["config_file"] = args.config

    return argparse.Namespace(**config)


def get_tools_for_domains(
    domains: list[str],
    attraction_db: AttractionDB,
    hotel_db: HotelDB,
    restaurant_db: RestaurantDB,
    train_db: TrainDB,
) -> list[BaseTool]:
    tools: list[BaseTool] = []
    for domain in domains:
        if domain == "attractions":
            tools.append(SearchAttractionsTool(attraction_db))
        elif domain == "hotels":
            tools.extend([SearchHotelsTool(hotel_db), BookHotelTool(hotel_db)])
        elif domain == "restaurants":
            tools.extend([SearchRestaurantsTool(restaurant_db), RestaurantReservationTool(restaurant_db)])
        elif domain == "trains":
            tools.extend([SearchTrainsTool(train_db), BuyTrainTicketsTool(train_db)])
    return tools


def get_tools_for_prompt(
    setup_id: str,
    attraction_db: AttractionDB,
    hotel_db: HotelDB,
    restaurant_db: RestaurantDB,
    train_db: TrainDB,
    domains: list[str] | None = None,
) -> list[BaseTool]:
    if setup_id in ("baseline", "baseline-with-role", "baseline-format", "baseline-multi-turn",
                    "dialogue-no-tools", "dialogue-single-turn"):
        return []
    if setup_id == "dialogue-reduced-domains":
        if not domains:
            raise ValueError("dialogue-reduced-domains requires a domains list")
        return get_tools_for_domains(domains, attraction_db, hotel_db, restaurant_db, train_db)
    return get_tools_for_domains(ALL_DOMAINS, attraction_db, hotel_db, restaurant_db, train_db)


def build_chat_messages(
    example: dict,
    setup_id: str,
    template_file: str | None,
    answer_type: str,
    domains: list[str] | None = None,
    language: str = DEFAULT_LANGUAGE,
    task_name: str | None = None,
) -> tuple[str, list[dict], bool, list[Instruction] | None]:
    """(prompt, chat messages, is_dialogue, sampled instructions): the instructions are None
    unless the setup samples formatting instructions (dialogue-format, baseline-format)."""
    instructions: list[Instruction] | None = None
    baseline_prompt = example.get("prompt_baseline")
    history = example.get("messages_dialogue", [])
    parameters = example.get("parameters", {})

    current_date = parameters.get("current_date", datetime.datetime.now().strftime('%Y-%m-%d'))
    current_weekday = datetime.date.fromisoformat(current_date).strftime('%A')
    current_time = parameters.get("current_time", datetime.datetime.now().strftime('%H:%M'))

    dialogue_template = (
        resolve_dialogue_template(template_file, language) if template_file else None
    )

    if dialogue_template is not None:
        units_strings = UNITS_INFO_LOCALIZED.get(language, UNITS_INFO_LOCALIZED["en"])
        if answer_type in ["distance", "order", "directions"]:
            units_info = units_strings["spatial"]
        elif answer_type == "times":
            units_info = units_strings["sunset"].format(sunset_time=parameters["sunset_time"])
        else:
            units_info = ""

        template_params = {
            "weekday": localize_weekday(current_weekday, language),
            "date": current_date,
            "time": current_time,
            "user_name": None,
            "units_info": units_info,
            "domains": domains or ALL_DOMAINS,
        }

        if setup_id in ("dialogue-no-tools", "dialogue-single-turn"):
            template_params["restaurant_data"] = parameters.get("restaurant_data", "")
            template_params["hotel_data"] = parameters.get("hotel_data", "")
            template_params["train_data"] = parameters.get("train_data", "")
            template_params["attraction_data"] = parameters.get("attraction_data", "")

        if setup_id == "dialogue-format":
            instructions = sample_instructions(task=task_name, language=language)
            template_params["format_instructions"] = instructions

        dialogue_prompt = dialogue_template.render(**template_params)
    else:
        dialogue_prompt = None

    if setup_id == "baseline-multi-turn":
        if not baseline_prompt:
            raise ValueError("Expected a 'prompt_baseline' field for baseline-multi-turn")
        return baseline_prompt, [{"role": "system", "content": baseline_prompt}] + history, True, instructions
    elif dialogue_template is not None:
        return dialogue_prompt, [{"role": "system", "content": dialogue_prompt}] + history, True, instructions
    else:
        if not baseline_prompt:
            raise ValueError(f"Expected a 'prompt_baseline' field for setup '{setup_id}'")
        if setup_id == "baseline-format":
            instructions = sample_instructions(task=task_name, language=language)
            suffix = resolve_dialogue_template(BASELINE_FORMAT_SUFFIX_TEMPLATE, language).render(
                format_instructions=instructions,
            )
            baseline_prompt = baseline_prompt.rstrip("\n") + suffix
        return baseline_prompt, [{"role": "user", "content": baseline_prompt}], False, instructions


def extract_targets(example: dict, answer_type: str) -> tuple[Any, Any]:
    if answer_type not in VALID_ANSWER_TYPES:
        raise ValueError(f"Unknown answer_type: {answer_type}")
    targets = example["target"]
    parameters = example["parameters"]
    parser_enum = None
    if answer_type == "directions":
        parser_enum = {
            "asked_direction": parameters["asked_direction"],
            "restaurant_name": parameters["selected_restaurant"]["name"],
            "attraction_name": parameters["selected_attraction"]["name"],
        }
    elif answer_type == "restaurants":
        parser_enum = [r["name"].lower() for r in parameters["all_restaurants"]]
    return targets, parser_enum


@dataclasses.dataclass
class ResumeState:
    completed: set[tuple[Any, ...]] = dataclasses.field(default_factory=set)
    budget_hits: int = 0
    budget_total: int = 0
    n_records: int = 0
    n_dropped: int = 0

    def is_done(
        self,
        model: str,
        token_budget: int | None,
        setup_id: str,
        example_id: Any,
        sample_index: int,
    ) -> bool:
        return (
            model, token_budget, setup_id, example_id, sample_index
        ) in self.completed


def write_jsonl_atomic(path: str, records: list[dict]) -> None:
    """Rewrite `path` via a temp file + rename, so a mid-write interruption
    cannot truncate an output file that already has completed generations."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_resume_state(output_path: str) -> ResumeState:
    """Index an existing output file so already-generated work can be skipped."""
    state = ResumeState()
    if not os.path.exists(output_path):
        return state

    records: list[dict] = []
    with open(output_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                state.n_dropped += 1

    for record in records:
        state.completed.add((
            record["model"],
            record["token_budget"],
            record["setup_id"],
            record["id"],
            record["sample_index"],
        ))
        state.budget_total += 1
        state.budget_hits += int(bool(record["budget_hit"]))

    state.n_records = len(records)

    if state.n_dropped:
        logger.warning(
            "Dropped %d unparseable line(s) from %s (likely a corrupted write "
            "from an interrupted job); rewriting with the %d valid record(s).",
            state.n_dropped, output_path, state.n_records,
        )
        write_jsonl_atomic(output_path, records)

    return state


def parse_results(
    output_path: str,
    answer_type: str,
    parser: ResponseParser,
    resume: bool = False,
) -> None:
    results = []
    with open(output_path, "r") as f:
        for line in f:
            results.append(json.loads(line))

    for result in results:
        # On resume, a record that already has `parsed_answer` was parsed by
        # an earlier run
        if resume and "parsed_answer" in result:
            continue
        if answer_type == "order":
            parser_enum = result["target"]
        elif answer_type in ["restaurants", "directions"]:
            parser_enum = result["parser_enum"]
        else:
            parser_enum = None
        if result["response"] and len(result["response"]) > 1000:
            response = "..." + result["response"][-1000:]
        else:
            response = result["response"]
        parsed_answer = parser.parse_answer(
            response, answer_type=answer_type, context=parser_enum, task_name=result.get("task_name")
        )
        result["parsed_answer"] = parsed_answer
        logger.debug("Parsed: %s", parsed_answer)

    write_jsonl_atomic(output_path, results)


def get_prompt_templates(setup_ids: list[str]) -> list[tuple[str, str | None, bool]]:
    """Return (setup_id, base template filename or None, is_dialogue) per setup."""
    result = []
    for name in setup_ids:
        template_file, is_dialogue = SETUP_TEMPLATE_PATH_MAPPING[name]
        result.append((name, template_file, is_dialogue))
    return result


def load_datasets(dataset_paths: list[str]) -> list[dict]:
    datasets = []
    for dataset_path in dataset_paths:
        with open(dataset_path, "r") as f:
            content = json.load(f)

        if not (isinstance(content, dict) and "examples" in content and "metadata" in content):
            raise ValueError(f"Dataset {dataset_path} must have 'examples' and 'metadata' keys")

        metadata = content["metadata"]
        task_name = metadata.get("task_name") or os.path.splitext(os.path.basename(dataset_path))[0]
        answer_type = metadata.get("answer_type")
        if not answer_type:
            raise ValueError(f"Dataset {dataset_path} missing 'answer_type' in metadata")
        if answer_type not in VALID_ANSWER_TYPES:
            raise ValueError(f"Invalid answer_type '{answer_type}' in dataset {dataset_path}")

        language = metadata.get("language")
        if language not in LANGUAGES:
            raise ValueError(
                f"Dataset {dataset_path} needs 'language' in metadata, one of {list(LANGUAGES)} (got {language!r})")

        datasets.append({
            "path": dataset_path,
            "examples": content["examples"],
            "metadata": metadata,
            "task_name": task_name,
            "answer_type": answer_type,
            "language": language,
        })
    return datasets


class ColorPrinter:
    COLORS = {
        "SYSTEM": '\033[38;5;208m',
        "TOOL": '\033[38;5;208m',
        "USER": '\033[34m',
        "ASSISTANT": '\033[35m',
    }
    BOLD = '\033[1m'
    RESET = '\033[0m'

    def _print(self, text: str, role: str) -> None:
        print(f"{self.COLORS[role]}{self.BOLD}{role}: {text}{self.RESET}")

    def print_user(self, text: str) -> None:
        self._print(text, "USER")

    def print_assistant(self, text: str) -> None:
        self._print(text, "ASSISTANT")

    def print_system(self, text: str) -> None:
        self._print(text, "SYSTEM")

    def print_tool(self, text: str) -> None:
        self._print(text, "TOOL")

    def print_messages(self, prompt: str, messages: list[dict], is_dialogue: bool) -> None:
        """Print prompt and message history."""
        self.print_system(prompt)
        if is_dialogue:
            for message in messages:
                role = message["role"]
                if role == "system":
                    continue
                elif role == "user":
                    self.print_user(message["content"])
                elif role == "assistant":
                    if "tool_calls" in message:
                        for tc in message["tool_calls"]:
                            self.print_assistant(
                                f"{tc['id']}: Calling \"{tc['function']['name']}\" "
                                f"with args {tc['function']['arguments']}"
                            )
                    else:
                        self.print_assistant(message["content"])
                elif role == "tool":
                    self.print_tool(message["content"])
