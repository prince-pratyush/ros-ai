"""What runs inside the SageMaker container: one fit, or one scoring pass."""

import json
import os
import tarfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import yaml

from rosai.cell_score import interval, merge, summarise
from rosai.cells import SCHEMA, balance, build_cells, settings_from
from rosai.cuad import load_categories
from rosai.pack import load_pack
from rosai.prepare import split_rows

# Kept back from the time limit for the last evaluation, the save and the upload.
_SAVE_SECONDS = 900


class JobError(Exception):
    """The job cannot run with the files it was given."""


def spaced(rows, count: int | None):
    """Rows of `count` contracts, evenly spread over the sorted names, or all of them."""
    names = sorted({row[0] for row in rows})
    if count is None or count >= len(names):
        return tuple(rows)
    keep = {names[index * len(names) // count] for index in range(count)}
    return tuple(row for row in rows if row[0] in keep)


def _already_used() -> float:
    """Seconds since the container started: installing libraries is on the clock too."""
    return max(0.0, time.time() - float(os.environ.get("ROSAI_JOB_STARTED", time.time())))


def run_train(config: str | Path, pack: str | Path, checkpoints, dest, *, archive=None) -> dict:
    from rosai.cell_train import FitSettings, fit

    raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    settings = settings_from(raw)
    splits = split_rows(load_pack(pack), categories=load_categories(config), archive=archive)
    train_cells = balance(build_cells(splits["train"], settings), settings)
    dev_cells = balance(build_cells(splits["dev"], settings), settings)
    if raw.get("limit") is not None:
        train_cells = train_cells[: int(raw["limit"])]
    dev_cells = dev_cells[: int(raw.get("dev_limit", 400))]
    model = raw["model"]
    limit_seconds = int(raw["max_runtime_seconds"])
    if limit_seconds <= 2 * _SAVE_SECONDS:
        raise JobError(f"max_runtime_seconds must be over {2 * _SAVE_SECONDS}")
    record = fit(
        FitSettings(
            model_id=str(model["id"]),
            revision=model.get("revision"),
            max_seq_length=int(model["max_seq_length"]),
            seed=int(raw["seed"]),
            epochs=float(raw["epochs"]),
            batch_size=int(raw["batch_size"]),
            accumulate=int(raw["accumulate"]),
            learning_rate=float(raw["learning_rate"]),
            lora_r=int(raw["lora_r"]),
            lora_alpha=int(raw["lora_alpha"]),
            checkpoint_every=int(raw["checkpoint_every"]),
            stop_after_seconds=limit_seconds - _SAVE_SECONDS - _already_used(),
        ),
        train_cells,
        dev_cells,
        checkpoints,
        dest,
    )
    print(
        f"steps {record['steps']}/{record['planned_steps']} in {record['seconds']}s, "
        f"best dev loss {record['best_dev_loss']}",
        flush=True,
    )
    return record


def run_eval(config, pack, dest, *, adapter=None, archive=None, engine=None) -> dict:
    """Score the untouched model, or the adapter, on whole contracts."""
    raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    split = str(raw["split"])
    splits = split_rows(load_pack(pack), categories=load_categories(config), archive=archive)
    if split not in ("dev", "held_out"):
        raise JobError(f"split {split!r} is not dev or held_out")
    rows = spaced(splits[split], raw.get("contracts"))
    cells = build_cells(rows, settings_from(raw))
    # Cells of one window side by side, so the server reads that window once.
    cells = sorted(cells, key=lambda cell: (cell.document_id, cell.window, cell.category))
    engine = engine or VllmCells(raw["model"], adapter)
    started = time.monotonic()
    answers = engine.generate(cells)
    seconds = round(time.monotonic() - started, 1)
    replies: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cell, reply in zip(cells, answers, strict=True):
        replies[(cell.document_id, cell.category)].append(reply)
    scored, broken = merge(rows, replies)
    summary = {
        "model": raw["model"],
        "tuned": adapter is not None,
        "split": split,
        "contracts": len({row[0] for row in rows}),
        "prompts": len(cells),
        "generate_seconds": seconds,
        "cells": asdict(settings_from(raw)),
        "scores": summarise(scored, broken, len(cells)),
        "interval_95": {
            metric: interval(scored, metric) for metric in ("detection_f1", "coverage_f1")
        },
    }
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "answers.jsonl").open("w", encoding="utf-8") as handle:
        for item in scored:
            row = {
                "document_id": item.document_id,
                "category": item.category,
                "gold": item.gold,
                "predicted": item.predicted,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary["scores"], indent=2), flush=True)
    return summary


class VllmCells:
    """vLLM with replies held to the cell schema."""

    def __init__(self, model: dict, adapter: str | Path | None) -> None:
        self.model = model
        self.adapter = adapter

    def generate(self, cells) -> list[str]:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        from vllm.sampling_params import StructuredOutputsParams

        from rosai.cell_train import prompt_ids

        options = {
            "model": self.model["id"],
            "revision": self.model.get("revision"),
            "tokenizer_revision": self.model.get("revision"),
            "max_model_len": int(self.model["max_seq_length"]),
            "enable_prefix_caching": True,
            "gpu_memory_utilization": 0.9,
        }
        lora = None
        if self.adapter is not None:
            rank = json.loads((Path(self.adapter) / "adapter_config.json").read_text())["r"]
            options |= {"enable_lora": True, "max_lora_rank": int(rank)}
            lora = LoRARequest("rosai", 1, str(self.adapter))
        llm = LLM(**options)
        tokenizer = llm.get_tokenizer()
        sampling = SamplingParams(
            temperature=0,
            max_tokens=int(self.model["max_new_tokens"]),
            structured_outputs=StructuredOutputsParams(json=SCHEMA),
        )
        prompts = [{"prompt_token_ids": prompt_ids(tokenizer, cell)} for cell in cells]
        outputs = llm.generate(prompts, sampling_params=sampling, lora_request=lora)
        return [output.outputs[0].text for output in outputs]


def unpack_adapter(channel: str | Path, dest: str | Path) -> Path:
    """The adapter folder from the model.tar.gz a train job left in S3."""
    archives = sorted(Path(channel).rglob("model.tar.gz"))
    if len(archives) != 1:
        raise JobError(f"expected one model.tar.gz in {channel}, found {len(archives)}")
    with tarfile.open(archives[0]) as bundle:
        bundle.extractall(dest, filter="data")
    adapter = Path(dest) / "adapter"
    if not (adapter / "adapter_model.safetensors").is_file():
        raise JobError(f"{archives[0]} holds no adapter")
    return adapter


def main(root: Path = Path("/opt/ml")) -> None:
    """Entry point in the container. The launcher packs run.yaml and pack.yaml with rosai."""
    here = Path(__file__).resolve().parent.parent
    config, pack, dest = here / "run.yaml", here / "pack.yaml", root / "model"
    os.environ["ROSAI_DOWNLOAD_CUAD"] = "1"
    try:
        if yaml.safe_load(config.read_text(encoding="utf-8"))["job"] == "train":
            run_train(config, pack, root / "checkpoints", dest)
            return
        channel = root / "input" / "data" / "adapter"
        adapter = unpack_adapter(channel, "/tmp/adapter") if channel.is_dir() else None
        run_eval(config, pack, dest, adapter=adapter)
    except Exception as exc:
        # SageMaker shows this file as the job's failure reason.
        failure = root / "output" / "failure"
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(f"{type(exc).__name__}: {exc}"[:1000], encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
