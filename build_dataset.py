import os
import json
import glob
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import mediapipe as mp
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


# ==========================
# 0) 환경 설정
# ==========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Grounding DINO 모델 로드
# 처음 실행 시 자동 다운로드됨
print("Loading Grounding DINO model...")
GDINO_MODEL_NAME = "IDEA-Research/grounding-dino-base"

gdino_processor = AutoProcessor.from_pretrained(GDINO_MODEL_NAME)
gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_MODEL_NAME).to(device)
gdino_model.eval()

# Mediapipe Hands
mp_hands = mp.solutions.hands


# ==========================
# 1) 데이터 구조 정의
# ==========================

@dataclass
class DetectedObject:
    label: str
    score: float
    bbox: Tuple[float, float, float, float]  # normalized xyxy (0~1)


@dataclass
class ClipLabel:
    clip_id: str
    clip_path: str
    tool_label: str                   # 정답 도구 이름 (string)
    frames_used: List[int]            # 10프레임의 frame index (클립 내부)
    left_hand_landmarks: List[List[Tuple[float, float, float]]]   # [10][21][3]
    right_hand_landmarks: List[List[Tuple[float, float, float]]]  # [10][21][3]
    tool_bbox_frames: Dict[int, Tuple[float, float, float, float]]  # frame_idx -> bbox (normalized xyxy)


# ==========================
# 2) 도구(tool) 프롬프트 정의
# ==========================

TOOL_NAMES = [
    "kitchen knife", "knife", "pan", "frying pan", "pot", "bowl", "plate",
    "spatula", "ladle", "tongs", "chopsticks", "fork", "spoon", "cup",
    "whisk", "peeler", "grater", "cutting board",
    "hammer", "screwdriver", "wrench", "drill", "saw", "plier", "file",
    "paint brush", "roller", "glue gun",
    "gun", "rifle", "sword", "shield", "axe", "bow"
]
# Grounding DINO 스타일 프롬프트: "knife . pan . spatula . ..."
TOOL_PROMPT = " . ".join(TOOL_NAMES)


# ==========================
# 3) 유틸 함수들
# ==========================

def bbox_iou(box1, box2) -> float:
    x1, y1, x2, y2 = box1
    x1b, y1b, x2b, y2b = box2

    inter_x1 = max(x1, x1b)
    inter_y1 = max(y1, y1b)
    inter_x2 = min(x2, x2b)
    inter_y2 = min(y2, y2b)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2b - x1b) * (y2b - y1b)

    return inter_area / max(area1 + area2 - inter_area, 1e-6)


def min_center_distance(box1, box2) -> float:
    x1, y1, x2, y2 = box1
    cx1 = (x1 + x2) / 2.0
    cy1 = (y1 + y2) / 2.0

    x1b, y1b, x2b, y2b = box2
    cx2 = (x1b + x2b) / 2.0
    cy2 = (y1b + y2b) / 2.0

    return np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)


# ==========================
# 4) Mediapipe로 손 검출 + skeleton
# ==========================

def detect_hands_on_frame(frame_bgr, hands_detector):
    """
    한 프레임에서:
      - 왼손/오른손 bbox (normalized xyxy)
      - 왼손/오른손 skeleton (21개 x,y,z normalized 좌표)
    를 반환.
    """
    h, w, _ = frame_bgr.shape

    image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = hands_detector.process(image)

    left_boxes = []
    right_boxes = []
    left_skeletons = []
    right_skeletons = []

    if not results.multi_hand_landmarks or not results.multi_handedness:
        return left_boxes, right_boxes, left_skeletons, right_skeletons

    for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                          results.multi_handedness):
        label = handedness.classification[0].label  # "Left" or "Right"

        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]

        x1 = max(min(min(xs), 1.0), 0.0)
        y1 = max(min(min(ys), 1.0), 0.0)
        x2 = max(min(max(xs), 1.0), 0.0)
        y2 = max(min(max(ys), 1.0), 0.0)

        skel = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]

        if label == "Left":
            left_boxes.append((x1, y1, x2, y2))
            left_skeletons.append(skel)
        else:
            right_boxes.append((x1, y1, x2, y2))
            right_skeletons.append(skel)

    return left_boxes, right_boxes, left_skeletons, right_skeletons


# ==========================
# 5) Grounding DINO로 도구 검출
# ==========================

@torch.no_grad()
def run_object_detector_on_frame(frame_bgr) -> List[DetectedObject]:
    """
    Grounding DINO + TOOL_PROMPT를 이용해서
    도구 후보들을 검출하고, DetectedObject 리스트 반환.
    """
    # OpenCV BGR -> PIL RGB
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    inputs = gdino_processor(images=pil_image, text=TOOL_PROMPT, return_tensors="pt").to(device)

    outputs = gdino_model(**inputs)

    # Grounding DINO postprocess
    # box_threshold / text_threshold는 도메인에 맞게 조절 가능
    BOX_THRESHOLD = 0.25
    TEXT_THRESHOLD = 0.25

    results = gdino_processor.post_process_grounded_object_detection(
        outputs,
        inputs,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
    )[0]

    boxes = results["boxes"]     # shape: [N, 4], xyxy (pixel 단위)
    scores = results["scores"]   # [N]
    labels = results["labels"]   # [N] (텍스트 토큰 index)

    w, h = pil_image.size  # (width, height)

    det_objects: List[DetectedObject] = []

    for box, score, label_idx in zip(boxes, scores, labels):
        # label_idx는 TOOL_PROMPT에서 분리된 segments의 index
        idx = int(label_idx.item())
        if idx < 0 or idx >= len(TOOL_NAMES):
            continue
        label_str = TOOL_NAMES[idx]

        x1, y1, x2, y2 = box.tolist()
        # normalized 좌표로 변환
        x1n = max(min(x1 / w, 1.0), 0.0)
        y1n = max(min(y1 / h, 1.0), 0.0)
        x2n = max(min(x2 / w, 1.0), 0.0)
        y2n = max(min(y2 / h, 1.0), 0.0)

        det_objects.append(
            DetectedObject(
                label=label_str,
                score=float(score.item()),
                bbox=(x1n, y1n, x2n, y2n),
            )
        )

    return det_objects


# ==========================
# 6) 10프레임 샘플링
# ==========================

def sample_frames_from_clip(clip_path: str, num_frames: int = 10):
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        print(f"[WARN] Cannot open clip: {clip_path}")
        return [], []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return [], []

    idxs = np.linspace(0, total_frames - 1, num_frames).astype(int)
    frames = []
    frame_map = {i: None for i in idxs}
    current_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx in frame_map:
            frame_map[current_idx] = frame.copy()
        current_idx += 1
        if current_idx > idxs[-1]:
            break

    cap.release()

    for idx in idxs:
        f = frame_map[idx]
        if f is None:
            return [], []
        frames.append(f)

    return frames, idxs.tolist()


# ==========================
# 7) 한 클립 처리: 조건 + 자동 레이블링
# ==========================

def process_clip_for_dataset(clip_path: str) -> Optional[ClipLabel]:
    """
    요구 조건:
    - 10프레임 샘플링
    - 10프레임 모두에서 왼손, 오른손이 존재해야 함
    - 상호작용하는 도구는 딱 1개여야 하고
    - 그 도구는 10프레임 모두에서 존재해야 함
    - 그 도구 이름이 정답 레이블(string)
    """

    frames, frame_indices = sample_frames_from_clip(clip_path, num_frames=10)
    if not frames:
        return None

    all_left_boxes = []
    all_right_boxes = []
    all_left_skel = []
    all_right_skel = []

    # 1) 10프레임 모두에서 양손 skeleton & bbox 추출
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands_detector:

        for f in frames:
            left_boxes, right_boxes, left_skeletons, right_skeletons = detect_hands_on_frame(f, hands_detector)

            # 각 프레임에 Left, Right가 최소 1개씩 있어야 함
            if len(left_boxes) == 0 or len(right_boxes) == 0:
                return None

            # 가장 확실한(첫번째) 손만 사용
            all_left_boxes.append(left_boxes[0])
            all_right_boxes.append(right_boxes[0])
            all_left_skel.append(left_skeletons[0])
            all_right_skel.append(right_skeletons[0])

    # 2) Grounding DINO로 각 프레임의 도구 후보 검출 + 손-도구 contact 측정
    tool_contact_counts: Dict[Tuple[str, int], int] = {}
    tool_boxes_per_frame: Dict[Tuple[str, int], Dict[int, Tuple[float, float, float, float]]] = {}

    IOU_THRESHOLD = 0.05
    DIST_THRESHOLD = 0.2

    for i, frame in enumerate(frames):
        left_box = all_left_boxes[i]
        right_box = all_right_boxes[i]

        objects = run_object_detector_on_frame(frame)
        if not objects:
            continue

        for obj_idx, obj in enumerate(objects):
            tool_key = (obj.label, obj_idx)

            iou_left = bbox_iou(left_box, obj.bbox)
            iou_right = bbox_iou(right_box, obj.bbox)
            dist_left = min_center_distance(left_box, obj.bbox)
            dist_right = min_center_distance(right_box, obj.bbox)

            contact = False
            if iou_left > IOU_THRESHOLD or iou_right > IOU_THRESHOLD:
                contact = True
            elif dist_left < DIST_THRESHOLD or dist_right < DIST_THRESHOLD:
                contact = True

            if contact:
                tool_contact_counts.setdefault(tool_key, 0)
                tool_contact_counts[tool_key] += 1

                if tool_key not in tool_boxes_per_frame:
                    tool_boxes_per_frame[tool_key] = {}
                tool_boxes_per_frame[tool_key][i] = obj.bbox

    if not tool_contact_counts:
        # 어떤 도구도 충분히 상호작용하지 않음
        return None

    # 3) contact frame 수 기준으로 가장 우세한 도구 선택
    sorted_tools = sorted(tool_contact_counts.items(), key=lambda x: x[1], reverse=True)
    best_tool_key, best_count = sorted_tools[0]

    if len(sorted_tools) > 1:
        _, second_count = sorted_tools[1]
        # 한 도구만 우세해야 함 (애매하면 버림)
        if best_count < 2 or best_count < second_count * 1.5:
            return None

    best_label, _ = best_tool_key

    # contact frame 수 최소 조건 (예: 10프레임 중 최소 4프레임 이상)
    if best_count < 4:
        return None

    # "상호작용하는 도구는 반드시 10프레임 모두 같은 도구가 존재해야 함" 조건
    best_tool_boxes = tool_boxes_per_frame[best_tool_key]  # frame_idx -> bbox
    required_frame_indices = set(range(10))
    if set(best_tool_boxes.keys()) != required_frame_indices:
        # 필요하면 완화해서 len(best_tool_boxes) >= 9 같은 식으로도 사용 가능
        return None

    parent_name = os.path.basename(os.path.dirname(clip_path))
    stem = os.path.splitext(os.path.basename(clip_path))[0]
    clip_id = f"{parent_name}_{stem}" if parent_name else stem

    return ClipLabel(
        clip_id=clip_id,
        clip_path=clip_path,
        tool_label=best_label,               # string label
        frames_used=frame_indices,
        left_hand_landmarks=all_left_skel,
        right_hand_landmarks=all_right_skel,
        tool_bbox_frames=best_tool_boxes,
    )


# ==========================
# 8) 전체 clips 폴더를 돌면서 데이터셋 구축
# ==========================

def build_dataset_from_clips(clips_root: str, output_json: str):
    clip_paths = glob.glob(os.path.join(clips_root, "**", "*.mp4"), recursive=True)
    print(f"Found {len(clip_paths)} clips under {clips_root}")

    dataset_entries: List[ClipLabel] = []

    for clip_path in clip_paths:
        label = process_clip_for_dataset(clip_path)
        if label is None:
            continue
        dataset_entries.append(label)
        print(f"[OK] {label.clip_id} -> tool: {label.tool_label}")

    print(f"Valid clips: {len(dataset_entries)}")

    serializable = [asdict(e) for e in dataset_entries]
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    print(f"Saved dataset to {output_json}")


if __name__ == "__main__":
    # 이전에 collect_youtube_2sec.py로 만든 구조를 가정:
    # dataset_youtube_fpv/
    #   clips/
    #     <video_id>/
    #       clip_0000.mp4, clip_0001.mp4, ...
    CLIPS_ROOT = r"G:\내 드라이브\Research\ContextGesture\YoutubeClip\cooking"
    OUTPUT_JSON = r"G:\내 드라이브\Research\ContextGesture\YoutubeClip\cooking\gdino_dataset.json"

    build_dataset_from_clips(CLIPS_ROOT, OUTPUT_JSON)
