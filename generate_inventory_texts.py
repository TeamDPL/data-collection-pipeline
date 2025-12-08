#!/usr/bin/env python3
"""
Generate text descriptions + CLIP embeddings for a custom inventory list.

This mirrors generate_label_prompts.py but reads labels from an arbitrary
inventory_labels.json file instead of the dataset metadata.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import google.generativeai as genai
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTEXT_BACKEND = REPO_ROOT / "context-gesture-backend"
if str(CONTEXT_BACKEND) not in sys.path:
    sys.path.append(str(CONTEXT_BACKEND))

from gesture_context_classifier import ClipInventoryScorer  # noqa: E402

DEFAULT_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or "REPLACE_WITH_YOUR_GEMINI_API_KEY"
DEFAULT_CLIP_MODEL_PATH = CONTEXT_BACKEND / "hf_models" / "clip-vit-base-patch32"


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


def load_inventory_labels(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    labels: List[str] = []

    def add_label(value) -> None:
        if value is None:
            return
        label = str(value).strip()
        if label:
            labels.append(label)

    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, str):
                add_label(entry)
            elif isinstance(entry, dict):
                add_label(entry.get("object_name") or entry.get("name") or entry.get("label"))
    elif isinstance(data, dict):
        possible = data.get("labels") or data.get("objects") or data.get("items")
        if isinstance(possible, list):
            for entry in possible:
                if isinstance(entry, str):
                    add_label(entry)
                elif isinstance(entry, dict):
                    add_label(entry.get("object_name") or entry.get("name") or entry.get("label"))
    else:
        raise RuntimeError(f"Unsupported label file format in {path}.")

    deduped = []
    seen = set()
    for label in labels:
        if label not in seen:
            seen.add(label)
            deduped.append(label)
    return deduped


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text prompts + CLIP embeddings for custom inventory labels.")
    parser.add_argument("--labels", type=str, default="./inventory_labels.json", help="Path to inventory_labels.json.")
    parser.add_argument("--output", type=str, default="../dataset/F-PHAB/fphab_inventory_texts.json")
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

    labels_path = Path(args.labels).resolve()
    labels = load_inventory_labels(labels_path)
    if not labels:
        raise SystemExit(f"No labels found in {labels_path}")

    existing = load_existing(Path(args.output)) if args.resume else {}

    api_key = DEFAULT_GEMINI_API_KEY
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY in the environment.")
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
    for label in labels:
        if label in results:
            continue
        prompt = format_prompt(label)
        try:
            llm_output = call_llm(
                model=gemini_model,
                prompt=prompt,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
                object_name=label,
            )
        except RuntimeError as exc:
            print(f"[ERROR] {exc}. Add custom text for '{label}' to the output JSON and rerun with --resume.")
            raise
        texts = [llm_output["gesture_text"], llm_output["context_text"], llm_output["fused_text"]]
        embeds = encode_texts(clip, texts)
        results[label] = {
            "object_name": label,
            "gesture_text": texts[0],
            "context_text": texts[1],
            "fused_text": texts[2],
            "gesture_embedding": embeds[0],
            "context_embedding": embeds[1],
            "fused_embedding": embeds[2],
            "inventory_embedding": embeds[2],
        }
        print(f"Generated texts for {label}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_records(output_path, results)
    print(f"Saved {len(results)} entries to {output_path}")


if __name__ == "__main__":
    main()
