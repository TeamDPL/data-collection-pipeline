#!/usr/bin/env python3
"""
Convert the raw F-PHAB release into training-ready JSONL files that our
multimodal pipeline can consume directly.

The script walks the dataset split definitions, aligns RGB frames with
skeleton annotations, slices them into fixed-length windows, and serializes the
results into per-split JSONL manifests that include:
  * normalized 22-joint sequences for TD-GCN (left/right)
  * raw 21-joint world coordinates (kept for reproducibility/debugging)
  * RGB frame paths for the corresponding context encoder input
  * textual labels derived from the object metadata

Example usage:
    python collect_opendataset_2sec.py \
        --dataset-root ../dataset/F-PHAB \
        --output-dir ../dataset/fphab_processed \
        --seq-len 10 --hop 5
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ActionInfo:
    action_id: int
    action_name: str
    object_name: str
    object_pose: str
    scenario: str


@dataclass(frozen=True)
class SplitEntry:
    rel_path: Path
    action_id: int
    action_name: str
    subject: str
    trial: str


def parse_action_object_info(path: Path) -> Dict[str, ActionInfo]:
    mapping: Dict[str, ActionInfo] = {}
    with path.open("r", encoding="utf-8") as f:
        header_skipped = False
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not header_skipped:
                header_skipped = True
                if line.lower().startswith("action_id"):
                    continue
            parts = line.split()
            if len(parts) < 5:
                continue
            action_id = int(parts[0])
            action_name = parts[1]
            object_name = parts[2]
            object_pose = parts[3]
            scenario = parts[4]
            mapping[action_name] = ActionInfo(
                action_id=action_id,
                action_name=action_name,
                object_name=object_name,
                object_pose=object_pose,
                scenario=scenario,
            )
    return mapping


def parse_split_file(path: Path) -> Dict[str, List[SplitEntry]]:
    splits: Dict[str, List[SplitEntry]] = {"train": [], "test": []}
    current_key: Optional[str] = None
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            if lower.startswith("training"):
                current_key = "train"
                continue
            if lower.startswith("test"):
                current_key = "test"
                continue
            if current_key is None:
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            rel = Path(parts[0])
            action_id = int(parts[1])
            parts_rel = rel.parts
            if len(parts_rel) < 3:
                continue
            entry = SplitEntry(
                rel_path=rel,
                action_id=action_id,
                action_name=parts_rel[1],
                subject=parts_rel[0],
                trial=parts_rel[2],
            )
            splits[current_key].append(entry)
    return splits


def load_label_embeddings(path: Path) -> Dict[str, Dict[str, List[float]]]:
    if not path.exists():
        raise FileNotFoundError(f"Label prompt file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    mapping: Dict[str, Dict[str, List[float]]] = {}
    for entry in data:
        obj = entry.get("object_name")
        if not obj:
            continue
        mapping[obj] = {
            "fused": entry.get("fused_embedding"),
            "context": entry.get("context_embedding"),
            "gesture": entry.get("gesture_embedding"),
        }
    return mapping


def load_skeleton_sequence(path: Path) -> List[Tuple[int, np.ndarray]]:
    frames: List[Tuple[int, np.ndarray]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            try:
                frame_idx = int(parts[0])
            except ValueError:
                continue
            values = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            if values.size % 3 != 0:
                usable = (values.size // 3) * 3
                values = values[:usable]
            coords = values.reshape(-1, 3)
            frames.append((frame_idx, coords))
    return frames


def pad_to_22(xyz: np.ndarray) -> np.ndarray:
    if xyz.shape[0] >= 22:
        return xyz[:22]
    pad_len = 22 - xyz.shape[0]
    pad = np.repeat(xyz[:1], pad_len, axis=0)
    return np.concatenate([xyz, pad], axis=0)


def normalize_frame(xyz: np.ndarray) -> np.ndarray:
    xyz22 = pad_to_22(xyz)
    origin = xyz22[0]
    centered = xyz22 - origin
    ref = centered[10]
    scale = float(np.linalg.norm(ref))
    if scale < 1e-6:
        scale = 1.0
    return centered / scale


def window_skeleton_frames(
    frames: Sequence[Tuple[int, np.ndarray]], seq_len: int, hop: int
) -> Iterable[Tuple[List[int], np.ndarray]]:
    total = len(frames)
    if total < seq_len:
        return
    idxs = [frame_idx for frame_idx, _ in frames]
    coords = [coords for _, coords in frames]
    for start in range(0, total - seq_len + 1, hop):
        frame_ids = idxs[start : start + seq_len]
        raw_seq = np.stack(coords[start : start + seq_len], axis=0)
        yield frame_ids, raw_seq


def format_frame_paths(
    frame_ids: Sequence[int],
    color_dir: Path,
    dataset_root: Path,
    prefix: Optional[Path],
) -> Optional[List[str]]:
    resolved: List[str] = []
    for frame_idx in frame_ids:
        frame_path = color_dir / f"color_{frame_idx:04d}.jpeg"
        if not frame_path.exists():
            return None
        if prefix is None:
            resolved.append(str(frame_path.resolve()))
        else:
            rel = frame_path.relative_to(dataset_root)
            resolved.append(str(prefix / rel))
    return resolved


def left_placeholder(seq_len: int, joints: int) -> np.ndarray:
    return np.zeros((seq_len, joints, 3), dtype=np.float32)


def make_record(
    split: str,
    entry: SplitEntry,
    info: ActionInfo,
    seq_idx: int,
    frame_ids: Sequence[int],
    frame_paths: Sequence[str],
    raw_seq: np.ndarray,
    label_embeddings: Dict[str, Dict[str, List[float]]],
) -> Dict[str, object]:
    right_seq_22 = np.stack([normalize_frame(frame) for frame in raw_seq], axis=0)
    left_seq = left_placeholder(right_seq_22.shape[0], right_seq_22.shape[1])
    clip_id = f"{entry.rel_path.as_posix().replace('/', '_')}_seq{seq_idx:04d}"
    label_embed = label_embeddings.get(info.object_name)
    if label_embed is None or not all(label_embed.get(k) for k in ("fused", "context", "gesture")):
        raise KeyError(f"No label embeddings for object '{info.object_name}'.")

    record = {
        "clip_id": clip_id,
        "split": split,
        "subject": entry.subject,
        "action_name": entry.action_name,
        "action_id": info.action_id,
        "trial": entry.trial,
        "object_name": info.object_name,
        "scenario": info.scenario,
        "frames": list(frame_paths),
        "frame_indices": list(frame_ids),
        "left_seq_22": left_seq.tolist(),
        "right_seq_22": right_seq_22.tolist(),
        "left_world_seq21": left_placeholder(raw_seq.shape[0], raw_seq.shape[1]).tolist(),
        "right_world_seq21": raw_seq.tolist(),
        "item_embedding": label_embed["fused"],
        "context_embedding": label_embed["context"],
        "gesture_embedding": label_embed["gesture"],
    }
    return record


def process_split(
    split: str,
    entries: Sequence[SplitEntry],
    dataset_root: Path,
    action_info: Dict[str, ActionInfo],
    seq_len: int,
    hop: int,
    prefix: Optional[Path],
    out_path: Path,
    label_embeddings: Dict[str, Dict[str, List[float]]],
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_written = 0
    skeleton_root = dataset_root / "Hand_pose_annotation_v1"
    video_root = dataset_root / "Video_files"

    with out_path.open("w", encoding="utf-8") as writer:
        for entry in entries:
            info = action_info.get(entry.action_name)
            if info is None:
                print(f"[WARN] Unknown action '{entry.action_name}', skipping {entry.rel_path}.")
                continue

            skeleton_path = skeleton_root / entry.rel_path / "skeleton.txt"
            color_dir = video_root / entry.rel_path / "color"
            if not skeleton_path.exists():
                print(f"[WARN] Missing skeleton file: {skeleton_path}")
                continue
            if not color_dir.exists():
                print(f"[WARN] Missing color frames: {color_dir}")
                continue

            frames = load_skeleton_sequence(skeleton_path)
            if len(frames) < seq_len:
                continue

            window_iter = window_skeleton_frames(frames, seq_len, hop)
            for seq_idx, (frame_ids, raw_seq) in enumerate(window_iter):
                frame_paths = format_frame_paths(frame_ids, color_dir, dataset_root, prefix)
                if frame_paths is None:
                    continue
                try:
                    record = make_record(
                        split=split,
                        entry=entry,
                        info=info,
                        seq_idx=seq_idx,
                        frame_ids=frame_ids,
                        frame_paths=frame_paths,
                        raw_seq=raw_seq,
                        label_embeddings=label_embeddings,
                    )
                except KeyError as e:
                    print(f"[WARN] {e}, skipping sample.")
                    continue
                writer.write(json.dumps(record, ensure_ascii=False))
                writer.write("\n")
                total_written += 1

    print(f"[{split}] wrote {total_written} samples -> {out_path}")
    return total_written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build JSONL splits from F-PHAB dataset.")
    parser.add_argument("--dataset-root", type=str, default="../dataset/F-PHAB", help="Path to the F-PHAB root directory.")
    parser.add_argument("--output-dir", type=str, default="../dataset/F-PHAB/fphab_processed", help="Directory where JSONL files will be written.")
    parser.add_argument("--seq-len", type=int, default=10, help="Number of frames per training sequence window.")
    parser.add_argument("--hop", type=int, default=5, help="Stride (frames) between consecutive windows.")
    parser.add_argument("--path-prefix", type=str, default=None, help="Optional prefix prepended to stored frame paths.")
    parser.add_argument(
        "--label-prompts",
        type=str,
        default="../dataset/F-PHAB/fphab_label_texts.json",
        help="Path to JSON output produced by generate_label_prompts.py.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    prefix = Path(args.path_prefix).resolve() if args.path_prefix else None
    label_prompt_path = Path(args.label_prompts).resolve()

    action_info = parse_action_object_info(dataset_root / "action_object_info.txt")
    if not action_info:
        raise SystemExit("Failed to parse action_object_info.txt")

    splits = parse_split_file(dataset_root / "data_split_action_recognition.txt")
    if not splits["train"] and not splits["test"]:
        raise SystemExit("No entries found in data_split_action_recognition.txt")

    output_dir.mkdir(parents=True, exist_ok=True)
    label_embeddings = load_label_embeddings(label_prompt_path)

    total = 0
    for split_name in ("train", "test"):
        entries = splits.get(split_name, [])
        if not entries:
            continue
        out_path = output_dir / f"fphab_{split_name}.jsonl"
        total += process_split(
            split=split_name,
            entries=entries,
            dataset_root=dataset_root,
            action_info=action_info,
            seq_len=args.seq_len,
            hop=args.hop,
            prefix=prefix,
            out_path=out_path,
            label_embeddings=label_embeddings,
        )

    print(f"Total samples written: {total}")


if __name__ == "__main__":
    main()
