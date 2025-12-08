#!/usr/bin/env python
"""
Collect 2-second clips from YouTube videos.

Pipeline:
1. Read a list of YouTube URLs.
2. Download each video using yt-dlp.
3. Use ffmpeg to cut into 2-second segments (optionally overlapping).
4. Save simple metadata for later training.

This script does NOT do any labeling yet.
It's purely: YouTube -> 2s video chunks.

NOTE: Use this only for personal / research use.
Do NOT redistribute downloaded videos.
"""

import os
import sys
import json
import argparse
import subprocess
from dataclasses import dataclass, asdict
from typing import List, Optional
from tqdm import tqdm

try:
    from yt_dlp import YoutubeDL
except ImportError:
    YoutubeDL = None


# ---------- Data structures for clean metadata ----------

@dataclass
class ClipMetadata:
    clip_id: str          # unique ID for this 2s clip
    parent_video_id: str  # YouTube video ID
    parent_url: str       # original YouTube URL
    start_time: float     # start time (seconds) of this clip in original video
    end_time: float       # end time (seconds)
    path: str             # relative path to the 2s clip file


@dataclass
class VideoMetadata:
    video_id: str
    url: str
    title: str
    duration: Optional[float]  # seconds, if available
    local_path: str            # downloaded full video path
    clips: List[ClipMetadata]


# ---------- Utility functions ----------

def check_dependencies():
    """Make sure required packages/binaries exist."""
    if YoutubeDL is None:
        print("ERROR: yt-dlp is not installed. Run: pip install yt-dlp")
        sys.exit(1)

    # Check ffmpeg
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except Exception:
        print("ERROR: ffmpeg is not installed or not in PATH.")
        print("Install ffmpeg and try again.")
        sys.exit(1)


def read_url_list(path: str) -> List[str]:
    """Read YouTube URLs (one per line) from a text file."""
    urls = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            urls.append(line)
    return urls


# ---------- Downloading with yt-dlp ----------

def download_video(url: str, output_dir: str, max_duration: Optional[int] = None) -> Optional[VideoMetadata]:
    """
    Download a single YouTube video using yt-dlp.

    - Saves as: {output_dir}/full_videos/{video_id}.mp4
    - Optionally skips videos longer than max_duration (in seconds).

    Returns VideoMetadata or None if skipped/failed.
    """
    os.makedirs(os.path.join(output_dir, "full_videos"), exist_ok=True)

    ydl_opts = {
        # Prefer mp4 video streams whose codec does not start with "av01" (AV1); fall back to generic mp4.
        "format": "bestvideo[ext=mp4][vcodec!^=av01]+bestaudio[ext=m4a]/mp4",
        "outtmpl": os.path.join(output_dir, "full_videos", "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }

    with YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except Exception as e:
            print(f"[WARN] Failed to fetch info for URL: {url} ({e})")
            return None

        duration = info.get("duration")  # seconds
        video_id = info.get("id")
        title = info.get("title", "")

        if max_duration is not None and duration is not None and duration > max_duration:
            print(f"[SKIP] {video_id} ({duration:.1f}s) > max_duration {max_duration}s")
            return None

        # Now actually download
        try:
            ydl.download([url])
        except Exception as e:
            print(f"[WARN] Failed to download URL: {url} ({e})")
            return None

    local_path = os.path.join(output_dir, "full_videos", f"{video_id}.mp4")

    if not os.path.exists(local_path):
        print(f"[WARN] Video file not found after download: {local_path}")
        return None

    return VideoMetadata(
        video_id=video_id,
        url=url,
        title=title,
        duration=float(duration) if duration is not None else None,
        local_path=local_path,
        clips=[],
    )


# ---------- Cutting into 2-second clips with ffmpeg ----------

def segment_video_into_clips(
    video_meta: VideoMetadata,
    output_dir: str,
    segment_time: float = 2.0,
    overlap: float = 0.0,
) -> VideoMetadata:
    """
    Use ffmpeg to cut the downloaded video into multiple 2-second clips.

    - segment_time: length of each clip in seconds
    - overlap: overlap in seconds (e.g. 1.0 for 2s windows every 1s)

    Clips will be stored in:
        {output_dir}/clips/{video_id}/clip_0000.mp4, clip_0001.mp4, ...
    """
    clips_root = os.path.join(output_dir, "clips", video_meta.video_id)
    os.makedirs(clips_root, exist_ok=True)

    # Strategy:
    # If overlap == 0: simple segmenting using -segment_time
    # If overlap > 0: we manually call ffmpeg with -ss/-t in a loop.

    video_path = video_meta.local_path

    # Get video duration via ffprobe (if not already known)
    duration = video_meta.duration
    if duration is None:
        duration = probe_video_duration(video_path)
        video_meta.duration = duration

    if duration is None:
        print(f"[WARN] Could not determine duration for {video_meta.video_id}, skipping segmentation.")
        return video_meta

    # If no overlap, let ffmpeg do the work in one shot
    if overlap <= 0.0:
        # ffmpeg command:
        # ffmpeg -i input.mp4 -c copy -map 0 -segment_time 2 -f segment out_%04d.mp4
        pattern = os.path.join(clips_root, "clip_%04d.mp4")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            video_path,
            "-c",
            "copy",
            "-map",
            "0",
            "-segment_time",
            str(segment_time),
            "-f",
            "segment",
            pattern,
        ]
        subprocess.run(cmd, check=True)

        # Now enumerate created clips
        clip_files = sorted(
            f for f in os.listdir(clips_root) if f.startswith("clip_") and f.endswith(".mp4")
        )

        for idx, fname in enumerate(clip_files):
            # start_time = idx * segment_time
            start_time = idx * segment_time
            end_time = min(start_time + segment_time, duration)
            clip_id = f"{video_meta.video_id}_clip_{idx:04d}"
            rel_path = os.path.join("clips", video_meta.video_id, fname)

            video_meta.clips.append(
                ClipMetadata(
                    clip_id=clip_id,
                    parent_video_id=video_meta.video_id,
                    parent_url=video_meta.url,
                    start_time=start_time,
                    end_time=end_time,
                    path=rel_path,
                )
            )

    else:
        # Manual loop with overlap
        # For example: segment_time=2.0, overlap=1.0 -> step = 1.0
        step = segment_time - overlap
        t = 0.0
        idx = 0

        while t + 0.1 < duration:  # a little slack
            out_name = f"clip_{idx:04d}.mp4"
            out_path = os.path.join(clips_root, out_name)

            # ffmpeg -ss t -i input.mp4 -t segment_time -c copy out.mp4
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{t:.3f}",
                "-i",
                video_path,
                "-t",
                f"{segment_time:.3f}",
                "-c",
                "copy",
                out_path,
            ]
            subprocess.run(cmd, check=True)

            clip_id = f"{video_meta.video_id}_clip_{idx:04d}"
            rel_path = os.path.join("clips", video_meta.video_id, out_name)
            start_time = t
            end_time = min(t + segment_time, duration)

            video_meta.clips.append(
                ClipMetadata(
                    clip_id=clip_id,
                    parent_video_id=video_meta.video_id,
                    parent_url=video_meta.url,
                    start_time=start_time,
                    end_time=end_time,
                    path=rel_path,
                )
            )

            idx += 1
            t += step

    return video_meta


def probe_video_duration(path: str) -> Optional[float]:
    """Get video duration using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return float(result.stdout.strip())
    except Exception:
        return None


# ---------- Main runner ----------

def main():
    check_dependencies()

    parser = argparse.ArgumentParser(
        description="Collect 2-second clips from YouTube videos."
    )
    parser.add_argument(
        "--url_file",
        type=str,
        default="cooking.txt",
        help="Text file with YouTube URLs (one per line).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="../dataset",
        help="Output directory to store videos and clips.",
    )
    parser.add_argument(
        "--segment_time",
        type=float,
        default=2.0,
        help="Length of each clip in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=1.5,
        help="Overlap between consecutive clips in seconds (default: 0.0).",
    )
    parser.add_argument(
        "--max_duration",
        type=int,
        default=None,
        help="Skip videos longer than this many seconds (optional).",
    )

    args = parser.parse_args()

    urls = read_url_list(args.url_file)
    os.makedirs(args.out_dir, exist_ok=True)

    all_videos_meta: List[VideoMetadata] = []

    print(f"Found {len(urls)} URLs.")
    for url in tqdm(urls, desc="Processing URLs"):
        # 1) Download
        vmeta = download_video(url, args.out_dir, max_duration=args.max_duration)
        if vmeta is None:
            continue

        # 2) Segment into 2s clips
        vmeta = segment_video_into_clips(
            vmeta,
            args.out_dir,
            segment_time=args.segment_time,
            overlap=args.overlap,
        )
        all_videos_meta.append(vmeta)

    # Save metadata
    meta_path = os.path.join(args.out_dir, "metadata.json")
    serializable = [
        {
            **{
                k: (float(v) if isinstance(v, float) else v)
                for k, v in asdict(video).items()
                if k != "clips"
            },
            "clips": [asdict(c) for c in video.clips],
        }
        for video in all_videos_meta
    ]

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Saved metadata to: {meta_path}")
    print("Directory structure:")
    print(f"  {args.out_dir}/full_videos/*.mp4   # original YouTube videos")
    print(f"  {args.out_dir}/clips/<video_id>/*.mp4  # 2-second clips")
    print(f"  {args.out_dir}/metadata.json      # metadata for all clips")


if __name__ == "__main__":
    main()
