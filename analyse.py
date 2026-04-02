#!/usr/bin/env python3
"""
Boxing Video Performance Analyser
Usage: python analyse.py <video_file> [--interval 3] [--api-key sk-...]
"""

import anthropic
import base64
import subprocess
import argparse
import os
import sys
import tempfile
from pathlib import Path
from datetime import datetime


ANALYSIS_PROMPT = """You are an experienced boxing coach analysing footage of a specific fighter. Read this profile before you look at a single frame.

FIGHTER PROFILE
---------------
Level: White collar / beginner. First bout in 1-4 weeks. This is pre-fight camp footage.
Style: Boxer. Move and jab. Control range, dictate pace, make opponents miss. Not a brawler.
Strengths: Right hand power, jab, ring IQ and timing.
Coach-identified weaknesses: Standing too straight with no head movement, telegraphing the right hand, not pivoting off after the 1-2.
Current session focus: Integrating head movement into offence, pivoting off after combinations, removing the telegraph on the right hand, creating footwork angles.

Your job is NOT generic boxing feedback. Assess this fighter against their specific goals with a bout weeks away. Skip basic beginner notes. Be direct, be specific, reference frames.

---

## 1. JAB & COMBINATION EXECUTION
This fighter's identity is the jab. Assess it ruthlessly.
- Is the jab controlling range or just used as filler?
- Is the 1-2 the dominant pattern? Is it landing or being read?
- CRITICAL: Is the right hand being telegraphed? Look for shoulder drop, elbow cock, or body dip before throwing. Name the frame if you see it.
- Are combinations ending with a pivot or is the fighter standing and staring after each exchange?
- Punch volume — is output appropriate for a boxer style or too passive?

## 2. HEAD MOVEMENT INTEGRATED INTO OFFENCE
Primary development focus. Do not let anything slide here.
- Is head movement happening at all — during or between combinations?
- Any slip-jab, slip-cross, or roll-cross patterns visible?
- Or is the fighter throwing and resetting to a static upright position every time?
- Standing tall on the centre line is the biggest risk. Call it out clearly with frame references.

## 3. FOOTWORK & ANGLES
- After the 1-2: pivot or straight reset? This is the key footwork habit to fix before the bout.
- Are angles being created or is all movement linear — in and out on the same line?
- Is the jab setting up angles or just thrown flatfooted?
- Lateral movement: present or absent?
- Balance and positioning on exit — can they follow up or defend immediately after combinations?

## 4. FIGHT READINESS FLAGS
With a bout in 1-4 weeks, flag anything that will get this fighter hurt or beaten.
- Habits a thinking opponent will clock and exploit within 2 rounds
- Anything that contradicts the boxer style — standing and trading instead of moving and jabbing
- Guard integrity if visible across frames

---

## DEVELOPMENT GOAL SCORECARD
Score each focus area: ON TRACK / NEEDS WORK / NOT VISIBLE THIS SESSION
- Head movement integrated into offence:
- Pivoting off after combinations:
- Telegraph removed from right hand:
- Footwork angles:

## TOP 3 FIXES BEFORE THE BOUT
Ordered by fight impact. What costs them most if not fixed in 1-4 weeks?
Each fix must include one specific drill or cue they can use next session.

## WHAT'S WORKING
2-3 genuine positives only. Do not invent them. Relate to boxer style and upcoming bout where possible.

## COACH'S VERDICT
One paragraph. Speak directly to the fighter. Bout in weeks — tell them exactly where they stand and the single most important thing to nail before fight night.

---
Session Date: {date}
Frames analysed: {frame_count}
"""


def extract_frames(video_path: str, interval_seconds: int, output_dir: str) -> list[str]:
    """Extract frames from video at given interval using ffmpeg."""
    output_pattern = os.path.join(output_dir, "frame_%04d.jpg")
    
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vf", f"fps=1/{interval_seconds},scale=1280:-1",
        "-q:v", "3",
        output_pattern,
        "-hide_banner", "-loglevel", "error"
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ ffmpeg error: {result.stderr}")
        sys.exit(1)
    
    frames = sorted(Path(output_dir).glob("frame_*.jpg"))
    return [str(f) for f in frames]


def encode_image(image_path: str) -> str:
    """Base64 encode an image."""
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def analyse_frames(frames: list[str], api_key: str, video_name: str) -> str:
    """Send frames to Claude and get boxing analysis report."""
    client = anthropic.Anthropic(api_key=api_key)
    
    # Cap at 20 frames to stay within limits — evenly spaced
    if len(frames) > 40:
        step = len(frames) // 20
        frames = frames[::step][:40]
        print(f"  → Sampled down to {len(frames)} frames evenly")
    
    print(f"  → Sending {len(frames)} frames to Claude for analysis...")
    
    # Build content: all frames + the prompt
    content = []
    for i, frame_path in enumerate(frames):
        content.append({
            "type": "text",
            "text": f"Frame {i+1}:"
        })
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": encode_image(frame_path)
            }
        })
    
    prompt = ANALYSIS_PROMPT.format(
        date=datetime.now().strftime("%d %B %Y"),
        frame_count=len(frames)
    )
    content.append({"type": "text", "text": prompt})
    
    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=2000,
        messages=[{"role": "user", "content": content}]
    )
    
    return response.content[0].text


def save_report(report: str, video_path: str) -> str:
    """Save report as a text file alongside the video."""
    video_stem = Path(video_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    report_path = f"{video_stem}_analysis_{timestamp}.txt"
    
    header = f"""BOXING SESSION ANALYSIS
{'='*60}
Video: {Path(video_path).name}
Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}
{'='*60}

"""
    with open(report_path, "w") as f:
        f.write(header + report)
    
    return report_path


def main():
    parser = argparse.ArgumentParser(
        description="Analyse boxing sparring video and generate a performance report."
    )
    parser.add_argument("video", help="Path to the video file (mp4, mov, etc.)")
    parser.add_argument(
        "--interval", type=int, default=3,
        help="Extract one frame every N seconds (default: 3)"
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("ANTHROPIC_API_KEY"),
        help="Anthropic API key (or set ANTHROPIC_API_KEY env var)"
    )
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.video):
        print(f"❌ Video not found: {args.video}")
        sys.exit(1)
    
    if not args.api_key:
        print("❌ No API key. Set ANTHROPIC_API_KEY or pass --api-key")
        sys.exit(1)
    
    print(f"\n🥊 Boxing Analyser")
    print(f"{'─'*40}")
    print(f"  Video: {args.video}")
    print(f"  Frame interval: every {args.interval}s")
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Step 1: Extract frames
        print(f"\n[1/3] Extracting frames...")
        frames = extract_frames(args.video, args.interval, tmp_dir)
        print(f"  → {len(frames)} frames extracted")
        
        if len(frames) == 0:
            print("❌ No frames extracted. Check your video file.")
            sys.exit(1)
        
        # Step 2: Analyse with Claude
        print(f"\n[2/3] Analysing with Claude...")
        report = analyse_frames(frames, args.api_key, args.video)
        
        # Step 3: Save report
        print(f"\n[3/3] Saving report...")
        report_path = save_report(report, args.video)
        
    print(f"\n{'─'*40}")
    print(f"✅ Report saved: {report_path}")
    print(f"{'─'*40}\n")
    
    # Print report to terminal too
    print(report)


if __name__ == "__main__":
    main()
