#!/usr/bin/env python3
"""
VoxCPM2 Long-form Khmer TTS — story, audiobook, and podcast generator.

By default uses the official openbmb/VoxCPM-Demo Space (no GPU needed locally).
Pass --space to override with your own deployment.

Usage:
    python generate.py narrate book.txt --voice "calm male narrator" -o audiobook.wav
    python generate.py gen examples/sample_podcast.yaml -o podcast.wav
    python generate.py split "some text to preview chunking"
"""
import argparse
import sys

from src.client import OFFICIAL_SPACE
from src.narrator import Narrator
from src.podcast import PodcastGenerator
from src.splitter import split_text


def cmd_generate(args: argparse.Namespace) -> None:
    gen = PodcastGenerator(args.space)
    gen.generate(args.script, args.output)


def cmd_narrate(args: argparse.Namespace) -> None:
    narrator = Narrator(args.space)
    narrator.generate(
        text_path=args.text_file,
        output_path=args.output,
        voice=args.voice,
        cfg_value=args.cfg,
    )


def cmd_split(args: argparse.Namespace) -> None:
    """Preview how a piece of text will be chunked (no API call)."""
    text = sys.stdin.read() if args.text == "-" else args.text
    chunks = split_text(text, max_chars=args.max_chars)
    for i, c in enumerate(chunks, 1):
        print(f"[{i:02d}] {c}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxCPM2 long-form Khmer TTS")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", aliases=["gen"], help="Generate audio from a YAML script")
    p_gen.add_argument("script", help="Path to YAML podcast script")
    p_gen.add_argument("-o", "--output", default="output.wav", help="Output WAV file (default: output.wav)")
    p_gen.add_argument("--space", default=OFFICIAL_SPACE,
                       help=f"HuggingFace Space ID (default: {OFFICIAL_SPACE})")
    p_gen.set_defaults(func=cmd_generate)

    p_nar = sub.add_parser("narrate", aliases=["nar"], help="Narrate a plain text file (story, audiobook)")
    p_nar.add_argument("text_file", help="Path to plain text file (.txt)")
    p_nar.add_argument("-o", "--output", default="output.wav", help="Output WAV file (default: output.wav)")
    p_nar.add_argument("--space", default=OFFICIAL_SPACE,
                       help=f"HuggingFace Space ID (default: {OFFICIAL_SPACE})")
    p_nar.add_argument("--voice", default="", help='Voice description, e.g. "calm male narrator, clear Khmer"')
    p_nar.add_argument("--cfg", type=float, default=2.0, help="Voice adherence (default: 2.0)")
    p_nar.set_defaults(func=cmd_narrate)

    p_split = sub.add_parser("split", help="Preview text chunking without generating audio")
    p_split.add_argument("text", help="Text to split (use '-' to read from stdin)")
    p_split.add_argument("--max-chars", type=int, default=150)
    p_split.set_defaults(func=cmd_split)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
