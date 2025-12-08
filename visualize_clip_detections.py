import argparse
import glob
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2

from build_dataset import (  # type: ignore
    DetectedObject,
    bbox_iou,
    detect_hands_on_frame,
    min_center_distance,
    mp_hands,
    run_object_detector_on_frame,
    sample_frames_from_clip,
)


IOU_THRESHOLD = 0.02
DIST_THRESHOLD = 0.35


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample 10 frames per clip, run the current detection pipeline, "
            "and save annotated frames plus a JSONL summary so that we can "
            "inspect why clips are rejected during dataset building."
        )
    )
    parser.add_argument(
        "--clips-root",
        default="../dataset/clips",
        help="Root directory that already contains the 2-second clip folders.",
    )
    parser.add_argument(
        "--output-dir",
        default="../dataset/debug_frames",
        help="Directory where annotated frames for each clip will be written.",
    )
    parser.add_argument(
        "--summary-jsonl",
        default=None,
        help=(
            "Optional path for the JSONL summary. "
            "Defaults to <output-dir>/clip_detection_summary.jsonl."
        ),
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=80,
        help="If set, limit the number of clips processed (useful for quick checks).",
    )
    parser.add_argument(
        "--strict-sampling",
        action="store_true",
        help=(
            "If set, require that 10 evenly spaced frames are sampled. "
            "Otherwise, we fall back to reading sequential frames if sampling fails."
        ),
    )
    return parser.parse_args()


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def clip_id_from_path(clip_path: str) -> str:
    parent = os.path.basename(os.path.dirname(clip_path))
    stem = os.path.splitext(os.path.basename(clip_path))[0]
    return f"{parent}_{stem}" if parent else stem


def denormalize_bbox(bbox: Tuple[float, float, float, float], width: int, height: int):
    x1, y1, x2, y2 = bbox
    return (
        int(max(min(x1 * width, width - 1), 0)),
        int(max(min(y1 * height, height - 1), 0)),
        int(max(min(x2 * width, width - 1), 0)),
        int(max(min(y2 * height, height - 1), 0)),
    )


def draw_bbox(
    image,
    bbox: Tuple[float, float, float, float],
    color: Tuple[int, int, int],
    label: Optional[str] = None,
):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = denormalize_bbox(bbox, w, h)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def annotate_frame(
    frame,
    left_boxes: List[Tuple[float, float, float, float]],
    right_boxes: List[Tuple[float, float, float, float]],
    tool_objects: List[DetectedObject],
):
    annotated = frame.copy()
    for idx, box in enumerate(left_boxes):
        draw_bbox(annotated, box, (255, 0, 0), label=f"L{idx}")
    for idx, box in enumerate(right_boxes):
        draw_bbox(annotated, box, (0, 255, 0), label=f"R{idx}")
    for obj in tool_objects:
        draw_bbox(annotated, obj.bbox, (0, 0, 255), label=f"{obj.label}:{obj.score:.2f}")
    return annotated


def detect_contact(
    tool: DetectedObject,
    left_boxes: List[Tuple[float, float, float, float]],
    right_boxes: List[Tuple[float, float, float, float]],
) -> List[str]:
    contact_hands: List[str] = []
    for name, boxes in (("left", left_boxes), ("right", right_boxes)):
        for box in boxes:
            iou = bbox_iou(box, tool.bbox)
            dist = min_center_distance(box, tool.bbox)
            if iou > IOU_THRESHOLD or dist < DIST_THRESHOLD:
                contact_hands.append(name)
                break
    return contact_hands


def read_sequential_frames(clip_path: str, num_frames: int) -> Tuple[List[Any], List[int]]:
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return [], []
    frames = []
    indices: List[int] = []
    idx = 0
    while len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame.copy())
        indices.append(idx)
        idx += 1
    cap.release()
    return frames, indices


def sample_frames_with_optional_fallback(
    clip_path: str, num_frames: int, strict_sampling: bool
) -> Tuple[List[Any], List[int], Optional[str]]:
    frames, frame_indices = sample_frames_from_clip(clip_path, num_frames=num_frames)
    if frames:
        return frames, frame_indices, None

    if strict_sampling:
        return [], [], "Failed to sample 10 evenly spaced frames."

    fallback_frames, fallback_indices = read_sequential_frames(clip_path, num_frames)
    if fallback_frames:
        return (
            fallback_frames,
            fallback_indices,
            "Used sequential fallback sampling because evenly spaced sampling failed.",
        )

    return [], [], "Failed to read frames even with sequential fallback."


def process_clip(clip_path: str, output_root: str, strict_sampling: bool) -> Dict[str, Any]:
    clip_id = clip_id_from_path(clip_path)
    summary: Dict[str, Any] = {
        "clip_id": clip_id,
        "clip_path": clip_path,
    }

    frames, frame_indices, sampling_note = sample_frames_with_optional_fallback(
        clip_path, num_frames=10, strict_sampling=strict_sampling
    )
    summary["frame_indices"] = frame_indices
    if sampling_note:
        summary["sampling_note"] = sampling_note
    if not frames:
        summary["error"] = sampling_note or "Failed to sample frames from clip."
        return summary

    clip_output_dir = os.path.join(output_root, clip_id)
    ensure_dir(clip_output_dir)

    frame_summaries: List[Dict[str, Any]] = []
    contact_counts: Dict[str, int] = {}
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands_detector:
        for local_idx, frame in enumerate(frames):
            frame_summary: Dict[str, Any] = {
                "frame_index": frame_indices[local_idx],
                "annotated_path": None,
            }

            left_boxes, right_boxes, left_skeletons, right_skeletons = detect_hands_on_frame(
                frame, hands_detector
            )
            frame_summary["left_detected"] = len(left_boxes) > 0
            frame_summary["right_detected"] = len(right_boxes) > 0
            frame_summary["num_left_hands"] = len(left_boxes)
            frame_summary["num_right_hands"] = len(right_boxes)
            frame_summary["left_bboxes"] = [list(b) for b in left_boxes]
            frame_summary["right_bboxes"] = [list(b) for b in right_boxes]

            tools = run_object_detector_on_frame(frame)
            frame_summary["tool_detections"] = [
                {"label": obj.label, "score": obj.score, "bbox": list(obj.bbox)} for obj in tools
            ]

            contact_entries = []
            for obj in tools:
                contact_hands = detect_contact(obj, left_boxes, right_boxes)
                if contact_hands:
                    contact_entries.append(
                        {
                            "label": obj.label,
                            "score": obj.score,
                            "bbox": list(obj.bbox),
                            "contact_hands": contact_hands,
                        }
                    )
                    contact_counts[obj.label] = contact_counts.get(obj.label, 0) + 1
            frame_summary["contact_tools"] = contact_entries

            annotated = annotate_frame(frame, left_boxes, right_boxes, tools)
            annotated_path = os.path.join(clip_output_dir, f"frame_{local_idx:02d}.jpg")
            cv2.imwrite(annotated_path, annotated)
            frame_summary["annotated_path"] = annotated_path
            frame_summaries.append(frame_summary)

    summary["frames"] = frame_summaries
    summary["annotated_dir"] = clip_output_dir
    summary["contact_tool_counts"] = contact_counts
    summary["left_detected_all_frames"] = all(f["left_detected"] for f in frame_summaries)
    summary["right_detected_all_frames"] = all(f["right_detected"] for f in frame_summaries)
    summary["frames_missing_left"] = [
        f["frame_index"] for f in frame_summaries if not f["left_detected"]
    ]
    summary["frames_missing_right"] = [
        f["frame_index"] for f in frame_summaries if not f["right_detected"]
    ]
    summary["num_frames"] = len(frame_summaries)
    return summary


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    summary_path = (
        args.summary_jsonl
        if args.summary_jsonl
        else os.path.join(args.output_dir, "clip_detection_summary.jsonl")
    )

    clip_paths = sorted(glob.glob(os.path.join(args.clips_root, "**", "*.mp4"), recursive=True))
    if args.max_clips is not None:
        clip_paths = clip_paths[: args.max_clips]

    summaries: List[Dict[str, Any]] = []
    for idx, clip_path in enumerate(clip_paths, start=1):
        print(f"[{idx}/{len(clip_paths)}] Processing {clip_path}")
        summary = process_clip(clip_path, args.output_dir, strict_sampling=args.strict_sampling)
        summaries.append(summary)
        left_ok = summary.get("left_detected_all_frames")
        right_ok = summary.get("right_detected_all_frames")
        if "error" in summary:
            print(f"  -> Error: {summary['error']}")
        else:
            print(
                f"  -> left_all={left_ok} right_all={right_ok} saved_dir={summary['annotated_dir']}"
            )

    ensure_dir(os.path.dirname(summary_path))
    with open(summary_path, "w", encoding="utf-8") as f:
        for entry in summaries:
            f.write(json.dumps(entry, ensure_ascii=False))
            f.write("\n")

    print(f"Wrote summary for {len(summaries)} clips to {summary_path}")


if __name__ == "__main__":
    main()
