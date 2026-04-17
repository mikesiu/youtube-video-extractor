#!/usr/bin/env python3
"""Standalone Dolphin ASR runner for use as a subprocess.

Runs inside the isolated .venv-dolphin environment which contains
dataoceanai-dolphin and its dependencies (espnet, funasr, etc.).
Outputs JSON to stdout so the parent process can parse it.

Usage:
    .venv-dolphin/bin/python dolphin_runner.py \\
        --audio /path/to/audio.wav \\
        --model_dir /path/to/model/cache \\
        --model_size small \\
        [--lang zh] [--region TW] [--device cpu]

Output (stdout):
    JSON array of segment objects:
    [
        {
            "segment_id": "seg_00000",
            "start": 0.0,
            "end": 4.5,
            "text": "...",
            "language": "zh",
            "region": "TW",
            "source": "dolphin"
        },
        ...
    ]

Errors are written to stderr; stdout contains only valid JSON or nothing.
"""

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import dolphin
from dolphin.transcribe import transcribe, transcribe_long
from dolphin.constants import SPEECH_LENGTH
import pydub

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dolphin ASR runner")
    parser.add_argument("--audio", required=True, help="Path to audio file (WAV, 16kHz mono)")
    parser.add_argument("--model_dir", required=True, help="Directory to cache downloaded model weights")
    parser.add_argument("--model_size", default="small", choices=["base", "small"], help="Model size")
    parser.add_argument("--lang", default=None, help="Language code (e.g. zh, en, ja)")
    parser.add_argument("--region", default=None, help="Region code (e.g. TW, CN, HK)")
    parser.add_argument("--device", default=None, help="Torch device: cpu, cuda, mps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_path = args.audio
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Dolphin model ({args.model_size})...", file=sys.stderr)
    model = dolphin.load_model(args.model_size, str(model_dir), args.device)

    audio_duration = pydub.AudioSegment.from_file(audio_path).duration_seconds
    use_long = audio_duration > SPEECH_LENGTH

    print(f"Transcribing ({audio_duration:.1f}s, {'long' if use_long else 'short'} mode)...", file=sys.stderr)

    if use_long:
        segments = transcribe_long(
            model=model,
            audio=audio_path,
            lang_sym=args.lang,
            region_sym=args.region,
        )
        output = [
            {
                "segment_id": f"seg_{i:05d}",
                "start": seg.start,
                "end": seg.end,
                "text": seg.text_nospecial,
                "language": seg.language,
                "region": seg.region,
                "source": "dolphin",
            }
            for i, seg in enumerate(segments)
            if seg.text_nospecial.strip()
        ]
    else:
        result = transcribe(
            model=model,
            audio=audio_path,
            lang_sym=args.lang,
            region_sym=args.region,
        )
        output = [
            {
                "segment_id": "seg_00000",
                "start": 0.0,
                "end": audio_duration,
                "text": result.text_nospecial,
                "language": result.language,
                "region": result.region,
                "source": "dolphin",
            }
        ] if result.text_nospecial.strip() else []

    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
