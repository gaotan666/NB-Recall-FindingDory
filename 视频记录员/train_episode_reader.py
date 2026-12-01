"""Fine-tune the transfer reader on pairs of training-video action views."""

import argparse
import contextlib
import csv
import gzip
import json
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import (AutoConfig, AutoProcessor, BitsAndBytesConfig,
                          Qwen2_5_VLForConditionalGeneration, Qwen3_5ForConditionalGeneration)

from calibrate_visual_metadata import ROLES, TRAIN, TRAIN_MEMORY, asset, categories, normalize
from fit_rgb_labels import anchors

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
BASE = PROJECT / "models/nb_recall_memory_builder_inference_merged"
PROCESSOR = PROJECT / "models/Qwen2.5-VL-3B-Instruct"
TRAIN_DATA = ROOT / "输出/动作阅读训练"
ADAPTER = TRAIN_DATA / "adapter"
FIELDS = ("color", "shape", "material", "print_or_design", "functionality")
PROMPT = """These photos show one robot transfer in FindingDory. Pickup views show the
small object and supporting surface before it is moved. Placement views show the same
object and the final supporting surface. Identify the moved object, the source
furniture and the destination furniture from the images. Choose the precise
common category (such as toy_vehicle rather than toy) when visible. Output
JSON with keys object_category, start_receptacle, goal_receptacle, color,
shape, material, print_or_design and functionality. Use null when unknown."""


def prepare(limit, data_dir=TRAIN_DATA):
    with gzip.open(TRAIN, "rt") as handle:
        episodes = json.load(handle)["episodes"]
    random.Random(2719).shuffle(episodes)
    attributes = {}
    with (PROJECT / "data/objects/object_attribute_annotation.csv").open() as handle:
        for row in csv.DictReader(handle):
            attributes[asset(row["object_name"])] = row
    streams = {"train": [], "heldout_train": []}
    episode_count = 0
    for episode in episodes:
        number = int(episode["episode_id"])
        folder = TRAIN_MEMORY / f"ep_{number}"
        if not (folder / "observations.jsonl").is_file():
            continue
        observed = anchors(folder / "observations.jsonl")
        labels = categories(episode)
        if len(observed) not in {2 * len(labels), 2 * len(labels) + 1}:
            continue
        pairs = zip(observed[::2], observed[1::2])
        for name, values, (pick, place) in zip(episode["targets"], labels, pairs, strict=True):
            paths = [folder / f"clip_{index:02d}.jpg" for index in
                     (max(0, pick-1), pick, place, min(95, place+1))]
            if not all(path.is_file() for path in paths):
                continue
            target = dict(zip(ROLES, values, strict=True))
            annotation = attributes.get(asset(name), {})
            target.update({attr: normalize(annotation.get(attr)) or None for attr in FIELDS})
            group = "heldout_train" if number % 9 == 0 else "train"
            streams[group].append({"episode": number, "paths": list(map(str, paths)), "target": target})
        episode_count += 1
        if episode_count >= limit:
            break
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in streams.items():
        (data_dir / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print(f"{split}: {len(rows)} transfers", flush=True)


def input_prompt(processor, images, output=None):
    content, pictures = [], []
    for index, image in enumerate(images):
        phase = "Pickup" if index < 2 else "Placement"
        content.extend([{"type": "text", "text": f"{phase} view"},
                        {"type": "image"}])
        pictures.append(image)
    content.append({"type": "text", "text": PROMPT})
    messages = [{"role": "user", "content": content}]
    template_options = {"enable_thinking": False} if getattr(processor, "contact_qwen35", False) else {}
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           **template_options)
    text = prefix if output is None else prefix + json.dumps(output, separators=(",", ":")) + "<|im_end|>"
    return text, prefix, pictures


def encode(processor, frames, target, device):
    text, prefix, images = input_prompt(processor, frames, target)
    batch = processor(text=[text], images=images, return_tensors="pt",
                      min_pixels=112**2, max_pixels=336**2).to(device)
    if target is None:
        return batch, None
    prefix_len = processor(text=[prefix], images=images, return_tensors="pt",
                           min_pixels=112**2, max_pixels=336**2)["input_ids"].shape[1]
    labels = batch["input_ids"].clone()
    labels[:, :prefix_len] = -100
    return batch, labels


def encode_training_rows(processor, rows, device, focus_values, mask_unknown_attributes=False):
    prompts = []
    for row in rows:
        with contextlib.ExitStack() as stack:
            photos = [stack.enter_context(Image.open(PROJECT / path)).convert("RGB") for path in row["paths"]]
        prompts.append(input_prompt(processor, photos, row["target"]))
    images = [image for _, _, photos in prompts for image in photos]
    edge = 224 if getattr(processor, "contact_qwen35", False) else 336
    options = dict(images=images, min_pixels=112**2, max_pixels=edge**2, padding=True, return_tensors="pt")
    batch = processor(text=[text for text, _, _ in prompts], **options)
    prefixes = processor(text=[prefix for _, prefix, _ in prompts], **options)["attention_mask"].sum(1)
    labels = batch["input_ids"].clone()
    labels[~batch["attention_mask"].bool()] = -100
    for row_index, ((text, prefix, _), length) in enumerate(zip(prompts, prefixes.tolist(), strict=True)):
        indices = batch["attention_mask"][row_index].nonzero().flatten()
        labels[row_index, indices[:length]] = -100
        if not focus_values:
            continue
        suffix = text[len(prefix):]
        answer = processor.tokenizer(suffix, add_special_tokens=False, return_offsets_mapping=True)
        answer_indices = indices[-len(answer["input_ids"]):]
        if batch["input_ids"][row_index, answer_indices].tolist() != answer["input_ids"]:
            continue
        fields = re.finditer(r'"([^"]+)":("(?:[^"\\]|\\.)+"|null)', suffix)
        spans = [match.span(2) for match in fields if not (
            mask_unknown_attributes and match[1] in FIELDS and match[2] == "null")]
        mask = [not any(start < right and end > left for left, right in spans)
                and suffix[start:end] != "<|im_end|>"
                for start, end in answer["offset_mapping"]]
        labels[row_index, answer_indices[torch.tensor(mask, dtype=torch.bool)]] = -100
    return batch.to(device), labels.to(device)


def reader_resources(base):
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    qwen35 = config.model_type == "qwen3_5"
    model_class = Qwen3_5ForConditionalGeneration if qwen35 else Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(base if qwen35 else PROCESSOR, local_files_only=True)
    processor.contact_qwen35 = qwen35
    target_layers = ["q_proj", "v_proj", "in_proj_qkv", "out_proj"] if qwen35 else [
        "q_proj", "k_proj", "v_proj", "o_proj"]
    return model_class, processor, target_layers


def quantized_weights(device):
    return {
        "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_use_double_quant=True,
                                                   bnb_4bit_compute_dtype=torch.bfloat16),
        "device_map": {"": device},
    }


def train(args):
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local)
    if size > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(20261201 + rank)
    model_class, processor, target_layers = reader_resources(args.base_model)
    model = model_class.from_pretrained(
        args.base_model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa",
        **(quantized_weights(local) if args.quantized else {}))
    model.config.use_cache = False
    if args.quantized:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=.05, target_modules=target_layers,
            bias="none", task_type="CAUSAL_LM"))
    if not args.quantized:
        model = model.cuda(local)
    model = model.train()
    if size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])
    rows = json.loads((args.data_dir / "train.json").read_text())
    random.Random(20261201).shuffle(rows)
    effective_batch = size * 2 * args.batch_size
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.learning_rate, weight_decay=.01, fused=True)
    if rank == 0:
        print(f"Training transfer extraction: {len(rows)} examples, {size} GPU, {args.steps} updates, "
              f"effective batch {effective_batch}, focus_values={args.focus_values}, "
              f"start_update={args.start_update}, example_offset={args.start_update * effective_batch}, "
              f"lr={args.learning_rate:g}", flush=True)
    for step in range(args.start_update, args.start_update + args.steps):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for index in range(2):
            start = ((step*2 + index)*size + rank)*args.batch_size
            examples = [rows[(start+offset) % len(rows)] for offset in range(args.batch_size)]
            if args.batch_size == 1 and not args.focus_values:
                row, = examples
                images = []
                for path in row["paths"]:
                    with Image.open(PROJECT / path) as image:
                        images.append(image.convert("RGB"))
                batch, labels = encode(processor, images, row["target"], local)
            else:
                batch, labels = encode_training_rows(processor, examples, local, args.focus_values,
                                                     args.mask_unknown_attributes)
            sync = model.no_sync() if index == 0 and size > 1 else contextlib.nullcontext()
            with sync:
                loss = model(**batch, labels=labels).loss
                (loss / 2).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        completed = step + 1 - args.start_update
        if rank == 0 and (completed % 10 == 0 or completed == args.steps):
            print(f"step={step+1} loss={sum(losses)/2:.4f}", flush=True)
        if args.save_every and completed % args.save_every == 0 and completed < args.steps:
            if rank == 0:
                core = model.module if size > 1 else model
                checkpoint = args.data_dir / f"checkpoint-{step + 1}"
                core.save_pretrained(checkpoint)
                print(f"Saved checkpoint {checkpoint}", flush=True)
            if size > 1:
                dist.barrier()
    if size > 1:
        dist.barrier()
    if rank == 0:
        core = model.module if size > 1 else model
        destination = args.data_dir / "adapter"
        core.save_pretrained(destination)
        print(f"Saved {destination}", flush=True)
    if size > 1:
        dist.destroy_process_group()


def load_reader(adapter=ADAPTER, base_model=BASE, quantized=False):
    model_class, processor, _ = reader_resources(base_model)
    base = model_class.from_pretrained(
        base_model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa",
        **(quantized_weights(0) if quantized else {"device_map": {"": "cuda:0"}}))
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    return model, processor


def parse_prediction(raw):
    try:
        parsed = json.loads(raw[raw.index("{"):raw.rindex("}")+1])
        if isinstance(parsed, dict):
            return {field: normalize(parsed.get(field)) or None for field in ROLES + FIELDS}
    except (ValueError, TypeError):
        pass
    return {}


def predict_many(model, processor, views):
    prompts = [input_prompt(processor, images) for images in views]
    images = [image for _, _, photos in prompts for image in photos]
    edge = 224 if getattr(processor, "contact_qwen35", False) else 336
    batch = processor(text=[text for text, _, _ in prompts], images=images, padding=True,
                      padding_side="left", return_tensors="pt", min_pixels=112**2,
                      max_pixels=edge**2).to("cuda:0")
    with torch.inference_mode():
        new = model.generate(**batch, do_sample=False, max_new_tokens=128, use_cache=True)
    decoded = processor.batch_decode(new[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [parse_prediction(raw) for raw in decoded]


def predict(model, processor, images):
    return predict_many(model, processor, [images])[0]


def evaluate_train(limit, data_dir=TRAIN_DATA):
    rows = json.loads((data_dir / "heldout_train.json").read_text())[:limit]
    model, processor = load_reader(data_dir / "adapter")
    hits = dict.fromkeys(ROLES, 0)
    complete = 0
    for row in rows:
        with contextlib.ExitStack() as stack:
            images = [stack.enter_context(Image.open(PROJECT / path)).convert("RGB") for path in row["paths"]]
            output = predict(model, processor, images)
        complete += bool(output)
        for role in ROLES:
            hits[role] += output.get(role) == row["target"][role]
    scores = {"heldout_train_transfers": len(rows), "valid": complete, "field_matches": hits}
    (data_dir / "heldout_train_result.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "audit"])
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--data-dir", type=Path, default=TRAIN_DATA)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--base-model", type=Path, default=BASE)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--focus-values", action="store_true")
    parser.add_argument("--mask-unknown-attributes", action="store_true")
    parser.add_argument("--start-update", type=int, default=0,
                        help="Continue the same shuffled sample sequence at this update")
    parser.add_argument("--save-every", type=int, default=0)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.limit, args.data_dir)
    elif args.action == "train":
        if args.start_update < 0 or args.save_every < 0 or args.steps < 1 or args.batch_size < 1:
            parser.error("Expected positive steps and batch size, and nonnegative offsets")
        train(args)
    else:
        evaluate_train(args.limit, args.data_dir)


if __name__ == "__main__":
    main()
