"""Quick manual smoke test for the faster-whisper ASR service.

Usage:
    cd backend
    python scripts/smoke_test_asr.py path/to/audio.wav [--model base] [--lang en]

The WAV file should be 16 kHz mono. If you don't have one handy, create a
short test clip with ffmpeg:

    ffmpeg -f lavfi -i "sine=frequency=440:duration=3" -ar 16000 -ac 1 test.wav

That produces silence with a tone — Whisper will return an empty transcript,
which still confirms the model loads and runs without error.

For a real test, point this at any short speech WAV file.
"""

import argparse
import sys
import time
from pathlib import Path

# Allow running from the backend/ directory without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.asr.faster_whisper_service import ASRError, FasterWhisperService


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for FasterWhisperService")
    parser.add_argument("audio", type=Path, help="Path to a WAV file")
    parser.add_argument("--model", default="base", help="Whisper model size (default: base)")
    parser.add_argument("--lang", default=None, help="Language code, or omit for auto-detect")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8", dest="compute_type")
    args = parser.parse_args()

    if not args.audio.exists():
        print(f"ERROR: file not found: {args.audio}", file=sys.stderr)
        sys.exit(1)

    print(f"Audio file : {args.audio}")
    print(f"Model      : {args.model}")
    print(f"Device     : {args.device} ({args.compute_type})")
    print(f"Language   : {args.lang or 'auto-detect'}")
    print(f"Task       : {args.task}")
    print()

    svc = FasterWhisperService(
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
    )

    print("Loading model and transcribing…")
    t0 = time.perf_counter()
    try:
        segments = svc.transcribe(args.audio, language=args.lang, task=args.task)
    except ASRError as exc:
        print(f"ASR ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s — {len(segments)} segment(s)\n")

    if not segments:
        print("(no speech detected)")
    else:
        for seg in segments:
            mins, secs = divmod(seg.start, 60)
            print(f"  [{int(mins):02d}:{secs:05.2f}]  {seg.text}")

    print()
    print(f"Source   : {segments[0].source if segments else 'n/a'}")
    print(f"Language : {segments[0].language if segments else 'n/a'}")


if __name__ == "__main__":
    main()
