"""QLoRA on review-table cells with transformers and peft. Torch loads only when a fit starts."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from rosai.cells import completion, messages

# A few very dense windows never fit. More than this share means the settings are wrong.
_MAX_DROPPED_SHARE = 0.02
_IGNORED = -100
_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class CellTrainingError(Exception):
    """The cells cannot be trained on as configured."""


@dataclass(frozen=True)
class FitSettings:
    model_id: str
    revision: str | None
    max_seq_length: int
    seed: int
    epochs: float
    batch_size: int
    accumulate: int
    learning_rate: float
    lora_r: int
    lora_alpha: int
    checkpoint_every: int
    stop_after_seconds: float


@dataclass(frozen=True)
class FitResult:
    steps: int
    planned_steps: int
    finished: bool
    seconds: float
    best_dev_loss: float | None


def prompt_ids(tokenizer, cell) -> list[int]:
    """The prompt through the model's own chat template, as a server would build it."""
    text = tokenizer.apply_chat_template(
        messages(cell), tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode(tokenizer, cells, max_seq_length: int) -> tuple[list[dict], int]:
    """Token ids with the loss on the reply only. Too-long cells are dropped, not cut."""
    rows, dropped = [], 0
    for cell in cells:
        prompt = prompt_ids(tokenizer, cell)
        reply = tokenizer(
            completion(cell) + tokenizer.eos_token, add_special_tokens=False
        )["input_ids"]
        if len(prompt) + len(reply) > max_seq_length:
            dropped += 1
            continue
        rows.append(
            {
                "input_ids": prompt + reply,
                "attention_mask": [1] * (len(prompt) + len(reply)),
                "labels": [_IGNORED] * len(prompt) + reply,
            }
        )
    if dropped > len(cells) * _MAX_DROPPED_SHARE:
        raise CellTrainingError(
            f"{dropped} of {len(cells)} cells are over {max_seq_length} tokens; "
            "use a smaller window_chars or a larger max_seq_length"
        )
    if not rows:
        raise CellTrainingError("no training cells")
    return rows, dropped


def newest_checkpoint(directory: str | Path) -> str | None:
    """The latest complete checkpoint. trainer_state.json is the last file written."""
    found = [
        (int(path.name.split("-", 1)[1]), str(path))
        for path in Path(directory).glob("checkpoint-*")
        if path.name.split("-", 1)[1].isdigit() and (path / "trainer_state.json").is_file()
    ]
    return max(found)[1] if found else None


def fit(settings: FitSettings, train_cells, dev_cells, checkpoints, dest) -> dict:
    """Train, keep the checkpoint with the lowest dev loss, and save the adapter."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    started = time.monotonic()
    set_seed(settings.seed)
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id, revision=settings.revision)
    train_rows, train_dropped = encode(tokenizer, train_cells, settings.max_seq_length)
    dev_rows, dev_dropped = encode(tokenizer, dev_cells, settings.max_seq_length)
    print(
        f"train {len(train_rows)} cells ({train_dropped} too long), "
        f"dev {len(dev_rows)} ({dev_dropped} too long)",
        flush=True,
    )

    gpu = torch.cuda.is_available()
    bf16 = gpu and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16 if gpu else torch.float32
    loading = {"dtype": dtype, "revision": settings.revision}
    if gpu:
        loading["device_map"] = {"": 0}
        loading["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(settings.model_id, **loading)
    model.config.use_cache = False
    if gpu:
        model = prepare_model_for_kbit_training(
            model, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model = get_peft_model(
        model,
        LoraConfig(
            r=settings.lora_r,
            lora_alpha=settings.lora_alpha,
            lora_dropout=0.0,
            target_modules=_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )

    class StopInTime(TrainerCallback):
        """Leave time to save: a job killed at its limit keeps only its last checkpoint."""

        def on_step_end(self, args, state, control, **kwargs):
            if time.monotonic() - started > settings.stop_after_seconds:
                control.should_evaluate = True
                control.should_save = True
                control.should_training_stop = True
            return control

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(checkpoints),
            num_train_epochs=settings.epochs,
            per_device_train_batch_size=settings.batch_size,
            per_device_eval_batch_size=settings.batch_size,
            gradient_accumulation_steps=settings.accumulate,
            learning_rate=settings.learning_rate,
            lr_scheduler_type="linear",
            warmup_steps=20,
            weight_decay=0.01,
            optim="adamw_torch",
            bf16=bf16,
            fp16=gpu and not bf16,
            use_cpu=not gpu,
            gradient_checkpointing=gpu,
            gradient_checkpointing_kwargs={"use_reentrant": False} if gpu else None,
            group_by_length=True,
            logging_steps=5,
            eval_strategy="steps",
            eval_steps=settings.checkpoint_every,
            save_strategy="steps",
            save_steps=settings.checkpoint_every,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            prediction_loss_only=True,
            report_to="none",
            seed=settings.seed,
        ),
        train_dataset=train_rows,
        eval_dataset=dev_rows,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=_IGNORED
        ),
        callbacks=[StopInTime()],
    )
    trainer.train(resume_from_checkpoint=newest_checkpoint(checkpoints))
    adapter = Path(dest) / "adapter"
    trainer.model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    state = trainer.state
    result = FitResult(
        steps=state.global_step,
        planned_steps=state.max_steps,
        finished=state.global_step >= state.max_steps,
        seconds=round(time.monotonic() - started, 1),
        best_dev_loss=state.best_metric,
    )
    record = {
        **asdict(settings),
        **asdict(result),
        "train_cells": len(train_rows),
        "train_dropped": train_dropped,
        "dev_cells": len(dev_rows),
        "dev_dropped": dev_dropped,
        "log": state.log_history,
    }
    (Path(dest) / "fit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
