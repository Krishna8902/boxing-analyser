#!/usr/bin/env python3
"""
Boxing Video Performance Analyser v2
Usage: python analyse.py <video_file> [--interval 1] [--mode bag|sparring] [--api-key sk-...]
"""

import anthropic
import base64
import subprocess
import argparse
import os
import sys
import json
import tempfile
import cv2
import numpy as np
import urllib.parse
import webbrowser
from pathlib import Path
from datetime import datetime


# ── PROMPTS ────────────────────────────────────────────────────────────────────

PROFILE = """
FIGHTER PROFILE
---------------
Level: White collar / beginner. First bout in 1-4 weeks.
Style: Boxer. Move and jab. Control range, dictate pace, make opponents miss.
Strengths: Right hand power, jab, ring IQ and timing.
Coach-identified weaknesses: Standing too straight with no head movement, telegraphing the right hand, not pivoting off after the 1-2.
Current session focus: Integrating head movement into offence, pivoting off after combinations, removing the telegraph on the right hand, creating footwork angles.
"""

BAG_PROMPT = """You are an experienced boxing coach analysing heavy bag footage of a specific fighter.
{profile}
This is a BAG WORK session. Focus on technique execution and habit building.
Your job is NOT generic feedback. Assess this fighter against their specific goals. Be direct, reference frames.

---

## 1. JAB & COMBINATION EXECUTION
- Is the jab controlling range or just filler?
- Is the 1-2 the dominant pattern? Clean or telegraphed?
- CRITICAL: Is the right hand being telegraphed? Look for shoulder drop, elbow cock, body dip before throwing. Name the frame.
- Are combinations ending with a pivot or standing and staring?
- Punch volume — appropriate for a boxer style or too passive?

## 2. HEAD MOVEMENT INTEGRATED INTO OFFENCE
Primary development focus. No slack here.
- Any head movement at all during or between combinations?
- Slip-jab, slip-cross, roll-cross patterns visible?
- Or throwing and resetting to static upright every time?
- Standing tall on the centre line — call it out with frame references.

## 3. FOOTWORK & ANGLES
- After the 1-2: pivot or straight reset?
- Angles being created or all movement linear?
- Lateral movement present or absent?
- Balance on exit after combinations?

## 4. TECHNIQUE FLAGS
- Guard integrity — non-punching hand staying up?
- Stance consistency — lunging into shots or rotating from a stable base?
- Any habits being drilled that will transfer badly to sparring?

---

## POSE DATA ANALYSIS
Objective measurements from MediaPipe pose tracking are provided below each frame.
Use this data to confirm or challenge what you see visually. Highlight any frame where
wrist height, shoulder symmetry, or spine angle confirms a technical fault.

## DEVELOPMENT GOAL SCORECARD
Score each: ON TRACK / NEEDS WORK / NOT VISIBLE THIS SESSION
- Head movement integrated into offence:
- Pivoting off after combinations:
- Telegraph removed from right hand:
- Footwork angles:

## TOP 3 FIXES FOR NEXT SESSION
Each must include one specific drill or cue.

## WHAT'S WORKING
2-3 genuine positives only. Do not invent them.

## COACH'S VERDICT
One paragraph. Speak directly to the fighter. Bout in weeks.

---
Session Date: {date}
Session Type: Heavy Bag
Frames analysed: {frame_count}
"""

SPARRING_PROMPT = """You are an experienced boxing coach analysing sparring footage of a specific fighter.
{profile}
This is a SPARRING session. Focus on habits under pressure — what breaks down when someone hits back.
Your job is NOT generic feedback. Assess this fighter against their specific goals. Be direct, reference frames.

---

## 1. JAB & COMBINATION EXECUTION UNDER PRESSURE
- Is the jab being used or abandoned when the opponent pressures?
- Is the 1-2 landing or getting countered?
- CRITICAL: Is the right hand being telegraphed? Under pressure this gets worse — name the frame if you see it.
- Are combinations ending with a pivot or is the fighter getting caught standing still after?
- Is the boxer style holding up or reverting to brawling?

## 2. HEAD MOVEMENT UNDER PRESSURE
Primary development focus. This is where it matters most.
- Is head movement happening when the opponent throws — or does the fighter freeze?
- Any slip-jab, roll-cross, or defensive exits visible?
- Or standing on the centre line absorbing shots?
- How does head movement compare between when they're on offence vs when pressured?

## 3. FOOTWORK & RING GENERALSHIP
- Is the fighter controlling the ring or being controlled?
- After combinations: pivoting to angles or backing straight out?
- Is lateral movement creating problems for the opponent?
- Any instances of being trapped on the ropes or in corners?

## 4. FIGHT READINESS FLAGS
This is sparring — flag anything that will get exploited in a real bout.
- Habits the opponent is already picking up and timing
- Moments where the boxer style completely breaks down
- Guard drops, chin exposure, any pattern of getting caught with the same shot

---

## POSE DATA ANALYSIS
Objective measurements from MediaPipe pose tracking are provided below each frame.
Use this data to confirm or challenge what you see visually. Flag any frame where
wrist height or spine angle confirms a defensive fault.

## DEVELOPMENT GOAL SCORECARD
Score each: ON TRACK / NEEDS WORK / NOT VISIBLE THIS SESSION
- Head movement integrated into offence:
- Pivoting off after combinations:
- Telegraph removed from right hand:
- Footwork angles:

## TOP 3 FIGHT RISKS
What gets this fighter hurt or beaten if not fixed before the bout?
Each must include one specific drill or cue for next session.

## WHAT'S WORKING
2-3 genuine positives only. What's holding up under real pressure?

## COACH'S VERDICT
One paragraph. Speak directly to the fighter. This is sparring — be honest about where they are.

---
Session Date: {date}
Session Type: Sparring
Frames analysed: {frame_count}
"""


# ── MEDIAPIPE POSE ANALYSIS ────────────────────────────────────────────────────

def analyse_pose(image_path: str) -> dict:
    """
    Analyse frame using OpenCV colour and motion detection.
    Detects glove positions, motion blur zones, and posture indicators.
    No external model files required.
    """
    img = cv2.imread(image_path)
    if img is None:
        return {"error": "Could not read image"}

    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ── Glove detection (red/blue boxing gloves) ──────────────────────────────
    def find_gloves(hsv_img, color):
        if color == "red":
            m1 = cv2.inRange(hsv_img, np.array([0,100,80]), np.array([12,255,255]))
            m2 = cv2.inRange(hsv_img, np.array([158,100,80]), np.array([180,255,255]))
            mask = cv2.bitwise_or(m1, m2)
        elif color == "blue":
            mask = cv2.inRange(hsv_img, np.array([100,80,50]), np.array([130,255,255]))
        else:
            mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        gloves = []
        for c in contours:
            area = cv2.contourArea(c)
            if area > 400:
                x, y, cw, ch = cv2.boundingRect(c)
                cx = (x + cw // 2) / w
                cy = (y + ch // 2) / h
                gloves.append({"cx": round(cx, 3), "cy": round(cy, 3),
                               "height_pct": round((1 - cy) * 100, 1), "area": int(area)})
        return sorted(gloves, key=lambda g: g["area"], reverse=True)[:2]

    red_gloves = find_gloves(hsv, "red")
    blue_gloves = find_gloves(hsv, "blue")
    all_gloves = red_gloves + blue_gloves

    # ── Motion blur detection (indicates punch in progress) ───────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = round(cv2.Laplacian(gray, cv2.CV_64F).var(), 1)
    motion_detected = laplacian_var < 120

    # ── Upper body zone analysis ──────────────────────────────────────────────
    # Split frame into zones: upper 33%, middle 33%, lower 33%
    upper_zone = gray[:h//3, :]
    mid_zone = gray[h//3:2*h//3, :]

    upper_brightness = round(float(np.mean(upper_zone)), 1)
    mid_brightness = round(float(np.mean(mid_zone)), 1)

    # ── Guard height assessment ───────────────────────────────────────────────
    guard_assessment = "UNKNOWN"
    glove_heights = [g["height_pct"] for g in all_gloves]

    if glove_heights:
        avg_glove_height = sum(glove_heights) / len(glove_heights)
        if avg_glove_height > 55:
            guard_assessment = "HIGH"
        elif avg_glove_height > 35:
            guard_assessment = "MID"
        else:
            guard_assessment = "LOW"

    # ── Posture: look for skin tone concentration in upper frame ──────────────
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 150, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    upper_skin_pct = round(float(np.sum(skin_mask[:h//3]) / (w * h//3)) * 100, 1)
    posture_upright = upper_skin_pct > 2.0

    return {
        "detected": len(all_gloves) > 0,
        "gloves_found": len(all_gloves),
        "glove_colors": ("red" if red_gloves else "") + ("blue" if blue_gloves else ""),
        "glove_heights": glove_heights,
        "guard_assessment": guard_assessment,
        "motion_blur": motion_detected,
        "sharpness_score": laplacian_var,
        "posture_upright": posture_upright,
    }


def pose_summary(pose_data: dict) -> str:
    """Convert pose data dict to a readable string for Claude."""
    if not pose_data.get("detected"):
        return "[POSE] No gloves detected in frame"

    guard = pose_data.get("guard_assessment", "UNKNOWN")
    heights = pose_data.get("glove_heights", [])
    motion = "PUNCH/MOTION" if pose_data.get("motion_blur") else "STATIC"
    posture = "UPRIGHT" if pose_data.get("posture_upright") else "CROUCHED/LEVEL-CHANGE"
    sharpness = pose_data.get("sharpness_score", 0)
    colors = pose_data.get("glove_colors", "unknown")
    height_str = "/".join([str(h) + "%" for h in heights]) if heights else "N/A"

    return (
        f"[POSE] Guard:{guard} GloveHeights:{height_str} | "
        f"Posture:{posture} | Frame:{motion} | "
        f"Sharpness:{sharpness} GloveColor:{colors}"
    )


# ── SESSION LOG ────────────────────────────────────────────────────────────────

LOG_FILE = "boxing_session_log.json"

def load_log() -> list:
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            return json.load(f)
    return []

def save_log(entries: list):
    with open(LOG_FILE, "w") as f:
        json.dump(entries, f, indent=2)

def extract_scorecard(report_text: str) -> dict:
    """Parse the scorecard section from the report."""
    scorecard = {}
    lines = report_text.split("\n")
    in_scorecard = False
    for line in lines:
        if "DEVELOPMENT GOAL SCORECARD" in line or "GOAL SCORECARD" in line:
            in_scorecard = True
            continue
        if in_scorecard:
            if line.startswith("##"):
                break
            for goal in ["Head movement", "Pivoting", "Telegraph", "Footwork"]:
                if goal.lower() in line.lower():
                    if "ON TRACK" in line.upper():
                        scorecard[goal] = "ON TRACK"
                    elif "NEEDS WORK" in line.upper():
                        scorecard[goal] = "NEEDS WORK"
                    elif "NOT VISIBLE" in line.upper():
                        scorecard[goal] = "NOT VISIBLE"
                    else:
                        scorecard[goal] = line.split(":")[-1].strip()
    return scorecard

def log_session(video_path: str, mode: str, report: str, frame_count: int):
    """Append this session to the running log."""
    entries = load_log()
    scorecard = extract_scorecard(report)
    entry = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "time": datetime.now().strftime("%H:%M"),
        "video": Path(video_path).name,
        "mode": mode,
        "frames": frame_count,
        "scorecard": scorecard,
        "report_snippet": report[:300] + "..." if len(report) > 300 else report
    }
    entries.append(entry)
    save_log(entries)
    return entries

def print_progress_summary(entries: list):
    """Print a trend summary across all sessions."""
    if len(entries) < 2:
        return

    print(f"\n{'─'*40}")
    print(f"  SESSION HISTORY ({len(entries)} sessions)")
    print(f"{'─'*40}")

    goals = ["Head movement", "Pivoting", "Telegraph", "Footwork"]
    for goal in goals:
        trend = []
        for e in entries[-5:]:  # last 5 sessions
            status = e.get("scorecard", {}).get(goal, "?")
            if "ON TRACK" in str(status).upper():
                trend.append("✓")
            elif "NEEDS WORK" in str(status).upper():
                trend.append("✗")
            else:
                trend.append("-")
        print(f"  {goal:<30} {' '.join(trend)}")
    print(f"{'─'*40}")


# ── FRAME EXTRACTION ───────────────────────────────────────────────────────────

def extract_frames(video_path: str, interval_seconds: int, output_dir: str) -> list[str]:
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
        print(f"ffmpeg error: {result.stderr}")
        sys.exit(1)
    frames = sorted(Path(output_dir).glob("frame_*.jpg"))
    return [str(f) for f in frames]


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


# ── CLAUDE ANALYSIS ────────────────────────────────────────────────────────────

def analyse_frames(frames: list[str], api_key: str, mode: str, pose_results: dict) -> str:
    client = anthropic.Anthropic(api_key=api_key)

    if len(frames) > 40:
        step = len(frames) // 40
        frames = frames[::step][:40]
        print(f"  Sampled down to {len(frames)} frames evenly")

    print(f"  Sending {len(frames)} frames to Claude...")

    prompt_template = BAG_PROMPT if mode == "bag" else SPARRING_PROMPT
    prompt = prompt_template.format(
        profile=PROFILE,
        date=datetime.now().strftime("%d %B %Y"),
        frame_count=len(frames)
    )

    content = []
    for i, frame_path in enumerate(frames):
        pose = pose_results.get(frame_path, {})
        pose_str = pose_summary(pose)
        content.append({"type": "text", "text": f"Frame {i+1}: {pose_str}"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": encode_image(frame_path)
            }
        })

    content.append({"type": "text", "text": prompt})

    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=2500,
        messages=[{"role": "user", "content": content}]
    )
    return response.content[0].text


def save_report(report: str, video_path: str, mode: str) -> str:
    video_stem = Path(video_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    report_path = f"{video_stem}_{mode}_{timestamp}.txt"
    header = f"""BOXING SESSION ANALYSIS
{'='*60}
Video:    {Path(video_path).name}
Mode:     {mode.upper()}
Generated:{datetime.now().strftime('%d %B %Y, %H:%M')}
{'='*60}

"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(header + report)
    return report_path


# ── LINKEDIN SHARE ─────────────────────────────────────────────────────────────

def share_on_linkedin(report: str, mode: str):
    """Open a LinkedIn share dialog with a summary of the boxing session report."""
    # Extract coach's verdict or first 300 chars as the share text
    verdict = ""
    lines = report.split("\n")
    in_verdict = False
    for line in lines:
        if "COACH'S VERDICT" in line.upper():
            in_verdict = True
            continue
        if in_verdict:
            if line.startswith("##") or line.startswith("---"):
                break
            if line.strip():
                verdict += line.strip() + " "
        if len(verdict) > 280:
            break

    summary = verdict.strip() or report[:280].strip()
    session_label = "Heavy Bag" if mode == "bag" else "Sparring"
    share_text = (
        f"Boxing training session analysis — {session_label} work.\n\n"
        f"{summary}\n\n"
        f"#Boxing #Training #Performance"
    )

    encoded = urllib.parse.quote(share_text, safe="")
    url = f"https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fgithub.com%2Fkrishna8902%2Fboxing-analyser&summary={encoded}"
    print(f"\n  Opening LinkedIn share...")
    webbrowser.open(url)


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Boxing Video Performance Analyser v2")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--interval", type=int, default=1,
                        help="Extract one frame every N seconds (default: 1)")
    parser.add_argument("--mode", choices=["bag", "sparring"], default="bag",
                        help="Session type: bag or sparring (default: bag)")
    parser.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY"),
                        help="Anthropic API key")
    parser.add_argument("--history", action="store_true",
                        help="Show session history and exit")
    parser.add_argument("--linkedin", action="store_true",
                        help="Share session summary on LinkedIn after analysis")
    args = parser.parse_args()

    # Show history only
    if args.history:
        entries = load_log()
        if not entries:
            print("No sessions logged yet.")
        else:
            print_progress_summary(entries)
        return

    if not os.path.exists(args.video):
        print(f"Video not found: {args.video}")
        sys.exit(1)

    if not args.api_key:
        print("No API key. Set ANTHROPIC_API_KEY or pass --api-key")
        sys.exit(1)

    print(f"\nBoxing Analyser v2")
    print(f"{'─'*40}")
    print(f"  Video:    {args.video}")
    print(f"  Mode:     {args.mode.upper()}")
    print(f"  Interval: every {args.interval}s")

    with tempfile.TemporaryDirectory() as tmp_dir:

        # Step 1: Extract frames
        print(f"\n[1/4] Extracting frames...")
        frames = extract_frames(args.video, args.interval, tmp_dir)
        print(f"  {len(frames)} frames extracted")

        if not frames:
            print("No frames extracted.")
            sys.exit(1)

        # Sample to 40 for pose analysis too
        sampled = frames
        if len(frames) > 40:
            step = len(frames) // 40
            sampled = frames[::step][:40]

        # Step 2: Pose estimation
        print(f"\n[2/4] Running pose estimation on {len(sampled)} frames...")
        pose_results = {}
        detected = 0
        for i, frame_path in enumerate(sampled):
            pose_results[frame_path] = analyse_pose(frame_path)
            if pose_results[frame_path].get("detected"):
                detected += 1
            if (i + 1) % 10 == 0:
                print(f"  Processed {i+1}/{len(sampled)} frames...")
        print(f"  Pose detected in {detected}/{len(sampled)} frames")

        # Step 3: Claude analysis
        print(f"\n[3/4] Analysing with Claude...")
        report = analyse_frames(sampled, args.api_key, args.mode, pose_results)

        # Step 4: Save report + log
        print(f"\n[4/4] Saving report and logging session...")
        report_path = save_report(report, args.video, args.mode)
        entries = log_session(args.video, args.mode, report, len(sampled))

    print(f"\n{'─'*40}")
    print(f"Report saved: {report_path}")
    print(f"Sessions logged: {len(entries)} total")
    print(f"{'─'*40}\n")

    print(report)
    print_progress_summary(entries)

    if args.linkedin:
        share_on_linkedin(report, args.mode)


if __name__ == "__main__":
    main()
