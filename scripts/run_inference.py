import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from dotenv import load_dotenv
from boulder.inference import (
    EARLY_STOPPING_THRESHOLD,
    ColorPrinter,
    ResumeState,
    build_chat_messages,
    extract_targets,
    get_prompt_templates,
    get_tools_for_prompt,
    load_config,
    load_datasets,
    load_resume_state,
    parse_results,
)
from boulder.llm import OllamaClient, OpenRouterClient, create_tool_handler
from boulder.domains.db import AttractionDB, HotelDB, RestaurantDB, TrainDB
from boulder.response_parser import ResponseParser


load_dotenv()


if __name__ == "__main__":
    args = load_config()

    # Save resolved config for reproducibility
    os.makedirs(args.output_dir, exist_ok=True)
    config_snapshot = {k: v for k, v in vars(args).items() if k != "config_file"}
    config_name = "config.yaml"
    if args.resume and os.path.exists(os.path.join(args.output_dir, config_name)):
        config_name = f"config-resume-{time.strftime('%Y%m%d-%H%M%S')}.yaml"
    with open(os.path.join(args.output_dir, config_name), "w") as f:
        yaml.dump(config_snapshot, f, default_flow_style=False, sort_keys=False)

    if args.api == "openrouter":
        llm_client = OpenRouterClient()
    else:
        llm_client = OllamaClient(host=args.host)
        available_models = llm_client.list_models()
        for model in args.models:
            if model not in available_models:
                raise ValueError(f"Model {model} not found in Ollama models")

    options = {
        "num_ctx": args.num_ctx,
        "temperature": args.temperature,
        "num_predict": args.num_predict,
    }
    for opt in ("top_k", "top_p", "presence_penalty", "frequency_penalty"):
        val = getattr(args, opt, None)
        if val is not None:
            options[opt] = val

    base_db_path = Path(__file__).resolve().parent.parent / "data" / "db"
    attraction_db = AttractionDB.from_json(f"{base_db_path}/attraction_db.json")
    hotel_db = HotelDB.from_json(f"{base_db_path}/hotel_db.json")
    restaurant_db = RestaurantDB.from_json(f"{base_db_path}/restaurant_db.json")
    train_db = TrainDB.from_json(f"{base_db_path}/train_db.json")

    datasets = load_datasets(args.dataset)
    selected_setups = get_prompt_templates(args.setup_ids)

    # Process each dataset
    for dataset_idx, dataset in enumerate(datasets):
        data = dataset["examples"]
        if args.n_examples is not None:
            data = data[:args.n_examples]
        answer_type = dataset["answer_type"]
        task_name = dataset["task_name"]
        dataset_path = dataset["path"]
        language = dataset["language"]
        dataset_domains = args.domains[dataset_idx] if args.domains else None

        if "frequency" in task_name:
            train_db = TrainDB.from_json(f"{base_db_path}/train_db-extended.json")

        print(f"\n{'='*100}")
        print(f"Processing dataset: {task_name} (answer_type: {answer_type})")
        print(f"{'='*100}\n")

        for model in args.models:
            model_name = model.split("/")[-1] if "/" in model else model

            budgets = sorted(args.token_budget) if args.token_budget else [None]
            budget_output_paths: list[tuple[int | None, str]] = []

            for token_budget in budgets:
                suffix = f"-tb{token_budget}" if token_budget is not None else ""
                if args.reasoning_effort is not None:
                    suffix += f"-re{args.reasoning_effort}"
                output_path = os.path.join(
                    args.output_dir, f"{task_name}-{model_name}{suffix}.jsonl"
                )
                budget_output_paths.append((token_budget, output_path))

                if args.resume:
                    resume_state = load_resume_state(output_path)
                    if resume_state.n_records:
                        print(
                            f"Resuming {output_path}: {resume_state.n_records} existing "
                            f"record(s) will be kept and skipped."
                        )
                else:
                    resume_state = ResumeState()
                    with open(output_path, "w") as f:
                        pass

                print(f"Writing results to: {output_path} (token_budget={token_budget})")

                budget_hits = resume_state.budget_hits
                budget_total = resume_state.budget_total

                for setup_id, template_file, is_dialogue in selected_setups:

                    random.seed(args.seed)

                    tools = get_tools_for_prompt(
                        setup_id, attraction_db, hotel_db, restaurant_db, train_db,
                        domains=dataset_domains,
                    )
                    tools_dict = {tool.name: tool for tool in tools}
                    tool_schemas = [tool.get_tool_schema() for tool in tools]
                    tool_handler = create_tool_handler(tools_dict)

                    jobs = []
                    for example in data:
                        prompt, chat_messages, is_dialogue, instructions = build_chat_messages(
                            example, setup_id, template_file, answer_type,
                            domains=dataset_domains, language=language,
                            task_name=task_name,
                        )

                        n_samples = args.n_samples if args.temperature > 0 else 1
                        pending_samples = [
                            i for i in range(n_samples)
                            if not resume_state.is_done(
                                model, token_budget, setup_id, example["id"], i
                            )
                        ]
                        if not pending_samples:
                            continue

                        think = args.think and token_budget != 0
                        tb_for_chat = None if token_budget == 0 else token_budget
                        chat_kwargs = dict(
                            model=model,
                            messages=chat_messages,
                            think=think,
                            options=options,
                        )
                        if args.api == "ollama":
                            chat_kwargs["token_budget"] = tb_for_chat
                        else:
                            if args.provider:
                                chat_kwargs["provider"] = {
                                    "order": args.provider, "only": args.provider,
                                    "allow_fallbacks": False,
                                }
                            if args.reasoning_effort is not None:
                                chat_kwargs["reasoning_effort"] = args.reasoning_effort
                        if setup_id not in ["baseline", "baseline-with-role", "baseline-format"]:
                            chat_kwargs.update(tool_schemas=tool_schemas, tool_handler=tool_handler)

                        targets, parser_enum = extract_targets(example, answer_type)
                        for sample_idx in pending_samples:
                            jobs.append((example, sample_idx, n_samples, prompt, chat_messages,
                                         is_dialogue, instructions, chat_kwargs, targets, parser_enum))

                    write_lock = threading.Lock()

                    def run_job(job):
                        (example, sample_idx, n_samples, prompt, chat_messages,
                         is_dialogue, instructions, chat_kwargs, targets, parser_enum) = job
                        result = llm_client.chat(**dict(chat_kwargs, messages=list(chat_messages)))
                        record = {
                            "id": example["id"],
                            "sample_index": sample_idx,
                            "setup_id": setup_id,
                            "model": model,
                            "task_name": task_name,
                            "answer_type": answer_type,
                            "token_budget": token_budget,
                            "budget_hit": result.budget_hit,
                            "reasoning_effort": args.reasoning_effort,
                            "messages": chat_messages,
                            # The formatting instructions in the prompt (dialogue-format / baseline-format only)
                            **({"instructions": [i._asdict() for i in instructions]}
                               if instructions is not None else {}),
                            "cot": result.reasoning,
                            "response": result.content,
                            "target": targets,
                            "tool_calls": result.tool_calls_made,
                            "parser_enum": parser_enum,
                        }
                        if result.raw_content is not None:
                            record["token_usage"] = result.token_usage
                            record["finish_reason"] = result.finish_reason
                            record["raw_response"] = result.raw_content
                        elif result.token_usage is not None:
                            record["token_usage"] = result.token_usage
                            record["finish_reason"] = result.finish_reason
                        with write_lock:
                            if args.workers <= 1:
                                printer = ColorPrinter()
                                printer.print_messages(prompt, chat_messages, is_dialogue)
                                if n_samples > 1:
                                    print(f"[sample {sample_idx + 1}/{n_samples}]")
                                if result.reasoning:
                                    printer.print_assistant(result.reasoning + "\n")
                                printer.print_assistant(result.content)
                                print("-" * 100)
                            else:
                                print(f"  id={example['id']} s{sample_idx} tb={token_budget} "
                                      f"budget_hit={result.budget_hit} "
                                      f"response={(result.content or '')[:60]!r}", flush=True)
                            with open(output_path, "a") as f:
                                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        return result.budget_hit

                    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                        for hit in pool.map(run_job, jobs):
                            budget_total += 1
                            budget_hits += int(hit)

                print(f"All responses written to {output_path}")

                if (
                    args.early_stopping
                    and token_budget not in (None, 0)
                    and budget_total
                ):
                    hit_frac = budget_hits / budget_total
                    print(
                        f"Budget {token_budget}: {budget_hits}/{budget_total} "
                        f"({hit_frac:.1%}) of outputs hit the budget."
                    )
                    if hit_frac < EARLY_STOPPING_THRESHOLD:
                        print(
                            f"Early stopping at token_budget={token_budget}: hit "
                            f"fraction {hit_frac:.1%} < {EARLY_STOPPING_THRESHOLD:.0%}; "
                            f"skipping higher budgets for {task_name}/{model_name}."
                        )
                        break

            if args.skip_parse:
                print("Skipping parsing step (--skip-parse).")
                continue

            print("Parsing answers...")
            resp_parser = ResponseParser(model=args.parser_model, host=args.host)
            for token_budget, output_path in budget_output_paths:
                parse_results(output_path, answer_type, resp_parser, resume=args.resume)
                print(f"All results with parsed answers written to {output_path}")
