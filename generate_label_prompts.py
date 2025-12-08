#!/usr/bin/env python3
"""
Generate LLM-authored textual descriptions (gesture/context/fused) for each
object label in the F-PHAB action list and cache CLIP embeddings for training.

The script reads action_object_info.txt, deduplicates object names, prompts the
Gemini API for three descriptions per object, then encodes every text snippet
with the same CLIP model used by the classifier to ensure they can be ingested
as-is by the training pipeline.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import google.generativeai as genai
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTEXT_BACKEND = REPO_ROOT / "context-gesture-backend"
if str(CONTEXT_BACKEND) not in sys.path:
    sys.path.append(str(CONTEXT_BACKEND))

from gesture_context_classifier import ClipInventoryScorer  # noqa: E402

# TODO: Replace placeholder with your Gemini API key if you prefer hardcoding.
DEFAULT_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or "REPLACE_WITH_YOUR_GEMINI_API_KEY" # Type -> export GEMINI_API_KEY="ACTUAL KEY"
DEFAULT_CLIP_MODEL_PATH = CONTEXT_BACKEND / "hf_models" / "clip-vit-base-patch32"

def load_action_objects(path: Path) -> Dict[str, Dict[str, str]]:
    mapping: Dict[str, Dict[str, str]] = {}
    with path.open("r", encoding="utf-8") as f:
        header_skipped = False
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not header_skipped and line.lower().startswith("action_id"):
                header_skipped = True
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            action_id, action_name, object_name, object_pose, scenario = parts[:5]
            mapping[action_name] = {
                "action_id": action_id,
                "object_name": object_name,
                "object_pose": object_pose,
                "scenario": scenario,
            }
    return mapping


def dedupe_objects(action_map: Dict[str, Dict[str, str]]) -> List[str]:
    seen = set()
    objects: List[str] = []
    for data in action_map.values():
        obj = data["object_name"]
        if obj not in seen:
            seen.add(obj)
            objects.append(obj)
    objects.sort()
    return objects


def format_prompt(object_name: str) -> str:
    pretty = object_name.replace("_", " ")
    return (
        "You are an expert embodied-AI copywriter. "
        "Return a JSON object with keys 'gesture_text', 'context_text', and 'fused_text'.\n"
        "- gesture_text: describe the affordance and the hand motion for using the object.\n"
        "- context_text: describe the environment or situation where the object is typically used.\n"
        "- fused_text: combine both the gesture and context into a single short description.\n"
        f"Target object: '{pretty}'. Keep each value under 40 words."
    )


def call_llm(
    model: genai.GenerativeModel,
    prompt: str,
    temperature: float,
    max_output_tokens: int,
    object_name: str,
) -> Dict[str, str]:
    generation_config = genai.types.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
    )
    safety_settings: List[Dict[str, str]] = [
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUAL", "threshold": "BLOCK_NONE"},
    ]
    response = model.generate_content(
        [
            "You are an expert embodied-AI copywriter who must return strictly valid JSON.",
            prompt,
        ],
        generation_config=generation_config,
        safety_settings=safety_settings,
    )
    if not response.candidates:
        raise RuntimeError(f"Gemini returned no candidates for '{object_name}'.")
    candidate = response.candidates[0]
    finish_reason = getattr(candidate, "finish_reason", None)
    allowed_reasons = {"FINISH_REASON_STOP", "STOP", 1, "1", None}
    if finish_reason not in allowed_reasons:
        raise RuntimeError(f"Gemini blocked output for '{object_name}' (finish_reason={finish_reason}).")
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) if content else None
    text_chunks = []
    if parts:
        for part in parts:
            part_text = getattr(part, "text", None)
            if part_text:
                text_chunks.append(part_text)
    text = "\n".join(text_chunks).strip()
    if not text:
        raise RuntimeError(f"Gemini response missing text parts for '{object_name}'.")
    return json.loads(text)


def encode_texts(clip: ClipInventoryScorer, texts: List[str]) -> List[List[float]]:
    embeds = clip.encode_texts(texts)
    return embeds.cpu().tolist()


def load_existing(path: Path) -> Dict[str, Dict[str, object]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {entry["object_name"]: entry for entry in data}


def save_records(path: Path, records: Dict[str, Dict[str, object]]) -> None:
    ordered = [records[obj] for obj in sorted(records.keys())]
    with path.open("w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text prompts + CLIP embeddings per object label.")
    parser.add_argument("--dataset-root", type=str, default="../dataset/F-PHAB")
    parser.add_argument("--output", type=str, default="../dataset/F-PHAB/fphab_label_texts.json")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash", help="Gemini model name (e.g., gemini-1.5-flash).")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-output-tokens", type=int, default=1000)
    parser.add_argument("--clip-model-name", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument(
        "--clip-local-path",
        type=str,
        default=str(DEFAULT_CLIP_MODEL_PATH),
        help="Path to the local CLIP checkpoint (defaults to repo hf_models copy).",
    )
    parser.add_argument("--clip-local-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse existing JSON file entries if present.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    action_info_path = dataset_root / "action_object_info.txt"
    action_map = load_action_objects(action_info_path)
    object_names = dedupe_objects(action_map)

    existing = load_existing(Path(args.output)) if args.resume else {}

    api_key = DEFAULT_GEMINI_API_KEY
    if not api_key:
        raise SystemExit("Set DEFAULT_GEMINI_API_KEY with your Gemini key.")
    if api_key == "REPLACE_WITH_YOUR_GEMINI_API_KEY":
        raise SystemExit("Replace DEFAULT_GEMINI_API_KEY with your actual Gemini key.")
    genai.configure(api_key=api_key)
    gemini_model = genai.GenerativeModel(args.model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = ClipInventoryScorer(
        model_name=args.clip_model_name,
        device=device,
        local_path=args.clip_local_path,
        local_files_only=args.clip_local_only,
    )

    results: Dict[str, Dict[str, object]] = existing.copy()
    for obj in object_names:
        if obj in results:
            continue
        prompt = format_prompt(obj)
        try:
            llm_output = call_llm(
                model=gemini_model,
                prompt=prompt,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
                object_name=obj,
            )
        except RuntimeError as exc:
            print(f"[ERROR] {exc}. Add custom text for '{obj}' to the output JSON and rerun with --resume.")
            raise
        texts = [llm_output["gesture_text"], llm_output["context_text"], llm_output["fused_text"]]
        embeds = encode_texts(clip, texts)
        results[obj] = {
            "object_name": obj,
            "gesture_text": texts[0],
            "context_text": texts[1],
            "fused_text": texts[2],
            "gesture_embedding": embeds[0],
            "context_embedding": embeds[1],
            "fused_embedding": embeds[2],
        }
        print(f"Generated texts for {obj}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_records(output_path, results)
    print(f"Saved {len(results)} entries to {output_path}")


if __name__ == "__main__":
    main()
