"""Assistant-only supervised LoRA fine-tuning for Qwen."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from json import JSONDecodeError
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any, TypedDict

from .rag import build_base_messages, build_rag_messages
from .splits import DEFAULT_SEED, TRAIN_SIZE, normalize_title, read_json, write_json

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


@dataclass
class LoRATrainConfig:
    """Defaults for the WikiOmnia BF16 experiment."""

    model_name: str = DEFAULT_MODEL
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    )
    max_seq_length: int = 384
    num_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_train_samples: int = TRAIN_SIZE
    logging_steps: int = 25
    save_steps: int = 250
    seed: int = DEFAULT_SEED
    bf16: bool = True
    gradient_checkpointing: bool = True
    raft_ratio: float = 0.0
    raft_num_distractors: int = 1
    raft_max_summary_chars: int = 500
    filter_generation_error: bool = False
    group_by_length: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.raft_ratio <= 1.0:
            raise ValueError("raft_ratio must be between 0.0 and 1.0")
        if type(self.raft_num_distractors) is not int or self.raft_num_distractors < 0:
            raise ValueError("raft_num_distractors must be a non-negative integer")
        if type(self.raft_max_summary_chars) is not int or self.raft_max_summary_chars < 1:
            raise ValueError("raft_max_summary_chars must be a positive integer")


class SFTItem(TypedDict):
    messages: list[dict[str, str]]
    answer: str
    is_raft: bool


def prepare_sft_messages(
    rows: Sequence[Mapping[str, str]], config: LoRATrainConfig
) -> tuple[list[SFTItem], int]:
    """Prepare closed-book and RAFT prompts using only retained training rows."""
    filtered_noise_count = 0
    if config.filter_generation_error:
        retained = [
            row for row in rows
            if all("generation_error" not in row[field].casefold() for field in ("question", "answer"))
        ]
        filtered_noise_count = len(rows) - len(retained)
        rows = retained

    documents_by_title: dict[str, list[dict[str, str]]] = {}
    if config.raft_ratio:
        unique_docs = dict.fromkeys(
            (normalize_title(row["title"]), row["title"], row["summary"]) for row in rows
        )
        for norm_title, title, summary in unique_docs:
            documents_by_title.setdefault(norm_title, []).append({"title": title, "summary": summary})
    title_indices = {title: index for index, title in enumerate(documents_by_title)}
    document_groups = list(documents_by_title.values())
    rng = Random(config.seed)
    items: list[SFTItem] = []
    for row in rows:
        is_raft = rng.random() < config.raft_ratio
        if is_raft:
            gold_index = title_indices[normalize_title(row["title"])]
            other_titles = range(len(document_groups) - 1)
            count = min(config.raft_num_distractors, len(other_titles))
            contexts = [{"title": row["title"], "summary": row["summary"]}]
            for index in rng.sample(other_titles, count):
                # Skip the gold title's group without copying the pool for every row.
                contexts.append(rng.choice(document_groups[index + (index >= gold_index)]))
            rng.shuffle(contexts)
            messages = build_rag_messages(row["question"], contexts, config.raft_max_summary_chars)
        else:
            messages = build_base_messages(row["question"])
        items.append({"messages": messages, "answer": row["answer"], "is_raft": is_raft})
    return items, filtered_noise_count


def build_sft_example_tokens(
    tokenizer: Any, question: str | Sequence[dict[str, str]], answer: str, max_seq_length: int
) -> dict[str, list[int]]:
    """Render the chat and supervise only the assistant answer and its EOS."""
    if max_seq_length < 2:
        raise ValueError("max_seq_length must allow a prompt token and an assistant token")
    answer = answer.strip()
    messages = build_base_messages(question) if isinstance(question, str) else question
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    chat = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=False,
    )
    if not chat.startswith(prompt + answer):
        raise ValueError("Chat template must render the answer directly after the generation prompt")
    encoded = tokenizer(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    answer_start = len(prompt)
    answer_end = answer_start + len(answer)
    labels = [
        token_id
        if start >= answer_start and (start < answer_end or token_id == tokenizer.eos_token_id)
        else -100
        for token_id, (start, _) in zip(ids, encoded["offset_mapping"], strict=True)
    ]
    first_target = next((index for index, label in enumerate(labels) if label != -100), len(ids))
    end = min(len(ids), first_target + max_seq_length - 1)
    start = max(0, end - max_seq_length)
    if first_target == len(ids) or first_target == start:
        raise ValueError("Example must contain a supervised assistant token after the prompt")
    ids = ids[start:end]
    target_labels = labels[start:end]
    eos = tokenizer.eos_token_id
    if eos is not None and eos in labels[end:]:
        ids[-1] = target_labels[-1] = eos
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": target_labels}


def _loss_entry(log: Mapping[str, Any], step: int, epoch: float | None) -> dict[str, Any]:
    return {
        "step": step,
        "epoch": epoch,
        "loss": log["loss"],
        "lr": log.get("learning_rate"),
    }


def _training_callback(backup_hook: Callable[[Path], None] | None) -> Any:
    from transformers import TrainerCallback

    class TrainingLogCallback(TrainerCallback):
        def __init__(self):
            self.loss_history: list[dict[str, Any]] = []

        def on_train_begin(self, args, state, control, **kwargs):
            self.loss_history = [
                _loss_entry(log, log["step"], log.get("epoch"))
                for log in state.log_history
                if "loss" in log
            ]

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                self.loss_history.append(_loss_entry(logs, state.global_step, state.epoch))

        def on_save(self, args, state, control, **kwargs):
            if backup_hook and state.is_world_process_zero:
                backup_hook(Path(args.output_dir) / f"checkpoint-{state.global_step}")

    return TrainingLogCallback()


def _load_training_model(config: LoRATrainConfig) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name, torch_dtype=torch.bfloat16 if config.bf16 else torch.float32
    )
    if config.gradient_checkpointing:
        model.config.use_cache = False
    adapter_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
    )
    return get_peft_model(model, adapter_config), tokenizer


def _create_trainer(config, output, model, tokenizer, dataset, callback):
    from inspect import signature

    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    params = signature(TrainingArguments.__init__).parameters
    warmup_name = "warmup_ratio" if "warmup_ratio" in params else "warmup_steps"
    sampling_args = {}
    if "train_sampling_strategy" in params:
        sampling_args["train_sampling_strategy"] = "group_by_length" if config.group_by_length else "random"
    elif "group_by_length" in params:
        sampling_args["group_by_length"] = config.group_by_length
    arguments = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        logging_first_step=True,
        save_steps=config.save_steps,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=config.seed,
        report_to="none",
        **{warmup_name: config.warmup_ratio},
        **sampling_args,
    )
    return Trainer(
        model=model,
        args=arguments,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
        callbacks=[callback],
    )


def _latest_checkpoint(output: Path) -> str | None:
    checkpoints = []
    for path in output.glob("checkpoint-*"):
        step = path.name.removeprefix("checkpoint-")
        if step.isdecimal() and path.is_dir():
            checkpoints.append((int(step), path))
    for step, path in sorted(checkpoints, reverse=True):
        try:
            state = read_json(path / "trainer_state.json")
        except JSONDecodeError:
            continue
        if state.get("global_step") == step:
            return str(path)
    return None


def train_lora(
    sft_train_rows: Sequence[Mapping[str, str]],
    output_dir: str | Path,
    config: LoRATrainConfig | None = None,
    backup_hook: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Fine-tune or resume a LoRA adapter and record training measurements."""
    import torch
    from transformers import set_seed

    config = config or LoRATrainConfig()
    items, filtered_noise_count = prepare_sft_messages(
        sft_train_rows[: config.max_train_samples], config
    )
    if not items:
        raise ValueError("LoRA training requires at least one sample")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)
    model, tokenizer = _load_training_model(config)
    dataset = [
        build_sft_example_tokens(
            tokenizer, item["messages"], item["answer"], config.max_seq_length
        )
        for item in items
    ]
    raft_examples = sum(item["is_raft"] for item in items)
    trainable_params, total_params = model.get_nb_trainable_parameters()
    callback = _training_callback(backup_hook)
    trainer = _create_trainer(config, output, model, tokenizer, dataset, callback)
    device = trainer.args.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    result = trainer.train(resume_from_checkpoint=_latest_checkpoint(output))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    stats = {
        "config": asdict(config),
        "train_wall_time_sec": elapsed,
        "train_samples": len(dataset),
        "filtered_noise_rows": filtered_noise_count,
        "raft_examples": raft_examples,
        "closed_book_examples": len(dataset) - raft_examples,
        "samples_per_sec": result.metrics["train_samples_per_second"],
        "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": 100 * trainable_params / total_params,
        "loss_history": callback.loss_history,
    }
    if trainer.is_world_process_zero():
        adapter_dir = output / "lora_adapter"
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(adapter_dir)
        write_json(output / "training_log.json", stats)
    return stats
