"""Run the frozen visual baseline or one supervised LoRA training step."""
import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

from benchmark_data import BENCHMARK, QUESTIONS, example, load_episodes, read_media

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
SEED = 3091
TASKS = tuple(QUESTIONS)
SIZE = {"single": 896, "pieces": 896, "pair": 560, "replay": 392}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def memory():
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
    }


def model_inputs(processor, frames, task, question, answer=None):
    if task == "replay":
        content = [{"type": "video"}]
        media = {"videos": [[np.asarray(frame) for frame in frames]], "fps": 1 / 0.7}
    else:
        content = [{"type": "image"} for _ in frames]
        media = {"images": frames}
    conversation = [{"role": "user", "content": [*content, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    batch = processor(text=prompt, return_tensors="pt", **media)
    if answer is not None:
        prompt_ids = batch["input_ids"]
        conversation.append({"role": "assistant", "content": answer})
        transcript = processor.apply_chat_template(conversation, tokenize=False)
        batch = processor(text=transcript, return_tensors="pt", **media)
        prompt_len = prompt_ids.shape[1]
        if not torch.equal(prompt_ids, batch["input_ids"][:, :prompt_len]):
            raise RuntimeError("Assistant answer does not begin at the expected token boundary")
        labels = batch["input_ids"].clone()
        labels[:, :prompt_len] = -100
        batch["labels"] = labels
    return batch.to("cuda")


def parse_answer(text, task):
    answer = text.strip().upper().rstrip(".").rstrip()
    patterns = {
        "single": r"YES|NO", "pair": r"UP|DOWN|LEFT|RIGHT|STAY",
        "replay": r"[0-6]", "pieces": r"[1-7](\s+[1-7]){5}",
    }
    if re.fullmatch(patterns[task], answer) is not None:
        return " ".join(answer.split())
    return None


def count_score(rows):
    return {
        "correct": sum(r["correct"] for r in rows), "total": len(rows),
        "invalid": sum(r["prediction"] is None for r in rows),
    }


def evaluate(model, processor, output, episodes):
    predictions = []
    model.eval()
    with (output / "predictions.jsonl").open("w", buffering=1) as log:
        for episode in episodes:
            for task in TASKS:
                paths, question, truth = example(episode, task)
                frames = read_media(paths, task, SIZE[task])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                batch = model_inputs(processor, frames, task, question)
                length = batch["input_ids"].shape[1]
                with torch.inference_mode():
                    result = model.generate(**batch, max_new_tokens=24, do_sample=False)
                torch.cuda.synchronize()
                raw = processor.decode(result[0, length:], skip_special_tokens=True)
                prediction = parse_answer(raw, task)
                row = {
                    "id": episode["id"], "task": task, "expected": truth,
                    "raw": raw, "prediction": prediction, "correct": prediction == truth,
                    "input_tokens": length, "frames": len(frames), "side_pixels": SIZE[task],
                    "seconds": round(time.perf_counter() - start, 3), **memory(),
                }
                predictions.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f'{task} {row["id"]}: {prediction!r} / {truth}, {row["seconds"]} s',
                      flush=True)
                del batch, result
    metrics = {}
    for task in TASKS:
        rows = [r for r in predictions if r["task"] == task]
        metrics[task] = {
            **count_score(rows),
            "majority_count": max(Counter(r["expected"] for r in rows).values()),
            "peak_allocated_mib": max(r["peak_allocated_mib"] for r in rows),
            "peak_reserved_mib": max(r["peak_reserved_mib"] for r in rows),
            "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 3),
        }
    replays = [r for r in predictions if r["task"] == "replay"]
    metrics["replay_dead_exact"] = count_score([r for r in replays if r["expected"] != "0"])
    still_solvable = [r for r in replays if r["expected"] == "0"]
    metrics["replay_false_alarm"] = {
        "false_alarms": sum(r["prediction"] not in (None, "0") for r in still_solvable),
        "invalid": sum(r["prediction"] is None for r in still_solvable),
        "total": len(still_solvable),
    }
    pieces = {r["id"]: r["correct"] for r in predictions if r["task"] == "pieces"}
    metrics["single_given_correct_piece_positions"] = count_score(
        [r for r in predictions if r["task"] == "single" and pieces[r["id"]]]
    )
    return metrics


def train_step(model, processor, output, episode):
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16,
                                           target_modules=["q_proj", "v_proj"]))
    model.train()
    adapters = {name: weight for name, weight in model.named_parameters()
                if weight.requires_grad}
    if not adapters or any("lora_" not in name or "visual." in name for name in adapters):
        raise RuntimeError("Expected only language attention adapters to be trainable")
    optimizer = torch.optim.AdamW(adapters.values(), lr=1e-4)
    paths, question, answer = example(episode, "replay")
    frames = read_media(paths, "replay", SIZE["replay"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    batch = model_inputs(processor, frames, "replay", question, answer)
    labels = batch["labels"][batch["labels"] != -100]
    if not processor.decode(labels, skip_special_tokens=True).strip().startswith(answer):
        raise RuntimeError("Expected the assistant answer to participate in the loss")
    loss = model(**batch, use_cache=False).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    loss.backward()
    adapter_b = next(weight for name, weight in adapters.items() if "lora_B." in name)
    before = adapter_b.detach().clone()
    optimizer.step()
    torch.cuda.synchronize()
    if torch.equal(before, adapter_b):
        raise RuntimeError("Optimizer did not update the selected LoRA weight")
    metrics = {
        "episode_id": episode["id"], "split": "train", "frames": len(frames),
        "side_pixels": SIZE["replay"], "input_tokens": batch["input_ids"].shape[1],
        "supervised_tokens": labels.numel(), "loss": loss.item(),
        "trainable_parameters": sum(w.numel() for w in adapters.values()),
        "rank": 8, "alpha": 16, "learning_rate": 1e-4, "updated": True,
        "seconds": round(time.perf_counter() - start, 3), **memory(),
    }
    model.save_pretrained(output / "adapter")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "smoke", "lora-step"))
    parser.add_argument("--model", default=".model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA GPU")
    set_seed(SEED)
    revision_file = Path(args.model) / "REVISION"
    if revision_file.is_file() and revision_file.read_text().strip() != MODEL_REVISION:
        raise RuntimeError("Unexpected model revision")
    args.output.mkdir(parents=True, exist_ok=False)
    episodes = load_episodes()
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}, local_files_only=True,
    )
    model.generation_config.do_sample = False
    for name in ("temperature", "top_k", "top_p"):
        setattr(model.generation_config, name, None)
    manifest = BENCHMARK / "episodes.json"
    write_json(args.output / "config.json", {
        "mode": args.mode, "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "seed": SEED, "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16", "attention": "sdpa",
        "data_sha256": sha256(manifest),
        "source_sha256": {name: sha256(Path(__file__).with_name(name))
                          for name in ("experiment.py", "benchmark_data.py", "generate.py", "verify.py")},
        "frame_sizes": SIZE, "model_load_seconds": round(time.perf_counter() - start, 3),
    })
    if args.mode == "lora-step":
        episode = next(e for e in episodes if e["split"] == "train" and e["first_dead_step"])
        metrics = train_step(model, processor, args.output, episode)
    else:
        val = [e for e in episodes if e["split"] == "val"]
        metrics = evaluate(model, processor, args.output, val[:1] if args.mode == "smoke" else val)
    metrics["total_seconds"] = round(time.perf_counter() - start, 3)
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
