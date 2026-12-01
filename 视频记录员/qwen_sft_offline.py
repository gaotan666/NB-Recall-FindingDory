"""Run the released FindingDory SFT model on video and question text."""

import argparse
import ast
import collections
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/findingdory-subsampled-96"
MODEL = ROOT / "models/FindingDory-Qwen2.5-VL-3B-SFT"


def answer(raw):
    text = raw.split("assistant\n", 1)[-1].strip()
    text = text.removeprefix("```python").removeprefix("```json").removesuffix("```").strip()
    if not text.startswith("["):
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end >= start:
            text = text[start:end + 1]
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list) or not parsed:
        return []
    if all(type(i) is int for i in parsed):
        parsed = [parsed]
    if not all(isinstance(group, list) and all(type(i) is int for i in group) for group in parsed):
        return []
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--direct", action="store_true", help="Use the released evaluator input path.")
    parser.add_argument("--check-count", type=int, default=0, help="Limit questions per episode for debugging.")
    parser.add_argument("--verify-cache", action="store_true", help="Compare first cached answer with direct evaluation.")
    args = parser.parse_args()
    episodes = {f"ep_{i}" for i in args.episodes}
    rows = pq.read_table(DATA / "data/validation-00000-of-00001.parquet",
                         columns=["ep_id", "question", "video"]).to_pylist()
    by_episode = collections.defaultdict(list)
    for row in rows:
        ep = row["ep_id"]
        if ep in episodes:
            by_episode[ep].append(row)
    if by_episode.keys() != episodes:
        raise ValueError("Some requested episodes were not found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = ({row["question_id"] for row in map(json.loads, args.out.open())}
            if args.out.exists() else set())
    processor = AutoProcessor.from_pretrained(ROOT / "models/Qwen2.5-VL-3B-Instruct")
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda:0").eval()
    with args.out.open("a") as handle, torch.inference_mode():
        for ep, items in by_episode.items():
            clip = {"type": "video", "video": str(DATA / items[0]["video"]),
                    "max_pixels": 360 * 420, "fps": 1.0}
            def messages(question):
                return [{"role": "system", "content": [{"type": "text", "text": ""}]},
                        {"role": "user", "content": [clip, {"type": "text", "text": question}]}]
            todo = [(f"{ep}:{i}", row) for i, row in enumerate(items) if f"{ep}:{i}" not in done]
            if args.check_count:
                todo = [(f"{ep}:{i}", row) for i, row in enumerate(items[:args.check_count])
                        if f"{ep}:{i}" not in done]
            if not todo:
                continue
            _, videos = process_vision_info(messages(items[0]["question"]))
            video = videos[0]
            if args.direct:
                for key, item in todo:
                    prompt = processor.apply_chat_template(messages(item["question"]), tokenize=False)
                    inputs = processor(text=prompt, videos=video, return_tensors="pt").to("cuda")
                    tokens = model.generate(**inputs, do_sample=False, max_new_tokens=512, use_cache=True)
                    raw = processor.decode(tokens[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                    handle.write(json.dumps({"question_id": key, "groups": answer(raw), "raw": raw}) + "\n")
                    handle.flush()
                    print(key, flush=True)
                continue
            seed_text = processor.apply_chat_template(messages(items[0]["question"]), tokenize=False)
            seed = processor(text=seed_text, videos=video, return_tensors="pt").to("cuda")
            if not hasattr(model, "visual"):
                raise RuntimeError("Use envs/inference_fast with the released Qwen2.5-VL processor.")
            visual = model.visual.forward
            cached = visual(seed["pixel_values_videos"].type(model.visual.dtype),
                            grid_thw=seed["video_grid_thw"])
            video_tokens = int(cached.shape[0])
            grid = seed["video_grid_thw"]
            timing = seed.get("second_per_grid_ts")

            def generate_batch(batch):
                prompts = [processor.apply_chat_template(messages(row["question"]), tokenize=False)
                           for _, row in batch]
                token = processor.video_token
                text = processor.tokenizer([prompt.replace(token, token * video_tokens) for prompt in prompts],
                                          padding=True, return_tensors="pt").to("cuda")
                ids = text["input_ids"]
                assert torch.all((ids == model.config.video_token_id).sum(dim=1) == video_tokens)
                inputs = dict(text)
                inputs["video_grid_thw"] = grid.repeat(len(batch), 1)
                if timing is not None:
                    inputs["second_per_grid_ts"] = torch.as_tensor(timing, device="cuda").repeat(len(batch))
                inputs["pixel_values_videos"] = seed["pixel_values_videos"][:1]
                def repeat_video(_pixels, grid_thw):
                    assert len(grid_thw) == len(batch)
                    return cached.repeat(len(batch), 1)
                model.visual.forward = repeat_video
                try:
                    tokens = model.generate(**inputs, do_sample=False, max_new_tokens=512, use_cache=True)
                finally:
                    model.visual.forward = visual
                return processor.batch_decode(tokens[:, ids.shape[1]:], skip_special_tokens=True)

            if args.verify_cache:
                prompt = processor.apply_chat_template(messages(todo[0][1]["question"]), tokenize=False)
                direct_inputs = processor(text=prompt, videos=video, return_tensors="pt").to("cuda")
                direct = model.generate(**direct_inputs, do_sample=False, max_new_tokens=512, use_cache=True)
                raw = processor.decode(direct[0, direct_inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                assert answer(raw) == answer(generate_batch(todo[:1])[0]), f"Cached response differs for {ep}"
                print(f"{ep}: cached response verified against released evaluator", flush=True)
            for start in range(0, len(todo), args.batch_size):
                batch = todo[start:start + args.batch_size]
                raw = generate_batch(batch)
                for (key, _), generated in zip(batch, raw, strict=True):
                    handle.write(json.dumps({"question_id": key, "groups": answer(generated),
                                             "raw": generated}, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"{ep}: {min(len(todo), start+len(batch))}/{len(todo)}, {video_tokens} video tokens", flush=True)


if __name__ == "__main__":
    main()
