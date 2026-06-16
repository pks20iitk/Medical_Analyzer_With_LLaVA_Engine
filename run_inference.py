#!/usr/bin/env python3
"""
scripts/run_inference.py
─────────────────────────
Command-line interface for LLaVA inference.

Usage Examples:

  # Basic image analysis
  python scripts/run_inference.py analyze \\
      --image path/to/image.jpg \\
      --prompt "What is in this image?"

  # Medical analysis
  python scripts/run_inference.py medical \\
      --image chest_xray.jpg \\
      --modality chest_xray \\
      --json

  # Batch analysis from CSV
  python scripts/run_inference.py batch \\
      --csv items.csv \\
      --output results.jsonl

  # Video analysis
  python scripts/run_inference.py video \\
      --video clip.mp4 \\
      --prompt "Describe what happens in this video." \\
      --frames 8

  # Streaming output
  python scripts/run_inference.py stream \\
      --image image.jpg \\
      --prompt "Tell me everything about this image."

  # Medical comparison
  python scripts/run_inference.py compare \\
      --before before.jpg \\
      --after after.jpg \\
      --modality chest_xray
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference_engine import EngineConfig, LLaVAEngine, QuantMode
from src.medical_analyzer import ImagingModality, MedicalImageAnalyzer
from src.image_preprocessor import ImagePreprocessor


def build_engine(args) -> LLaVAEngine:
    quant = QuantMode(args.quant)
    config = EngineConfig(
        model_id=args.model,
        quant_mode=quant,
        max_new_tokens=args.max_tokens,
        do_sample=args.sample,
        temperature=args.temperature,
    )
    return LLaVAEngine(config)


# ── Sub-commands ───────────────────────────────────────────────────────────────

def cmd_analyze(args):
    engine = build_engine(args)
    result = engine.infer_image(
        image_path=args.image,
        prompt=args.prompt,
        system_prompt=args.system_prompt,
        json_mode=args.json,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print("\n" + "─" * 60)
        print(f"MODEL : {result.model_id}")
        print(f"TOKENS: {result.prompt_tokens} prompt + {result.completion_tokens} completion")
        print(f"TIME  : {result.latency_ms:.1f} ms")
        print("─" * 60)
        print(result.text)


def cmd_medical(args):
    engine = build_engine(args)
    analyzer = MedicalImageAnalyzer(engine=engine)
    modality = ImagingModality(args.modality)
    result = analyzer.analyze(
        image_path=args.image,
        modality=modality,
        extra_prompt=args.extra_prompt,
        json_mode=args.json,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(MedicalImageAnalyzer.format_report(result))


def cmd_batch(args):
    engine = build_engine(args)
    items = []
    with open(args.csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append({
                "image": row["image"],
                "prompt": row.get("prompt", args.prompt or "What is this image?"),
                "system_prompt": row.get("system_prompt"),
            })

    print(f"Processing {len(items)} items...")
    results = engine.infer_batch(items)

    output_path = Path(args.output)
    with open(output_path, "w") as f:
        for item, result in zip(items, results):
            record = {"input": item["image"], **result.to_dict()}
            f.write(json.dumps(record) + "\n")

    print(f"Results saved to {output_path}")
    errors = sum(1 for r in results if r.error)
    print(f"Success: {len(results) - errors} | Errors: {errors}")


def cmd_video(args):
    from src.inference_engine import ModelFamily
    engine = build_engine(args)
    result = engine.infer_video(
        video_path=args.video,
        prompt=args.prompt,
        num_frames=args.frames,
        system_prompt=args.system_prompt,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"\n[{result.latency_ms:.0f}ms | {result.completion_tokens} tokens]")
        print(result.text)


def cmd_stream(args):
    engine = build_engine(args)
    print("\n" + "─" * 60)
    for chunk in engine.infer_stream(args.image, args.prompt, args.system_prompt):
        print(chunk, end="", flush=True)
    print("\n" + "─" * 60)


def cmd_compare(args):
    engine = build_engine(args)
    analyzer = MedicalImageAnalyzer(engine=engine)
    modality = ImagingModality(args.modality)
    result = analyzer.compare(
        image_before=args.before,
        image_after=args.after,
        modality=modality,
        context=args.context,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(MedicalImageAnalyzer.format_report(result))


def cmd_preprocess(args):
    """Validate and preprocess an image, reporting quality metrics."""
    from src.image_preprocessor import ImagePreprocessor, PreprocessConfig
    proc = ImagePreprocessor(PreprocessConfig())
    result = proc.process(args.image, check_quality=True, resize=True)
    print(f"Source type   : {result.source_type}")
    print(f"Original size : {result.original_size}")
    print(f"Processed size: {result.processed_size}")
    print(f"Quality       : {result.quality.value}")
    if result.quality_notes:
        for note in result.quality_notes:
            print(f"  ⚠️  {note}")
    if result.error:
        print(f"Error: {result.error}")
    else:
        if args.save:
            result.image.save(args.save)
            print(f"Saved to: {args.save}")


# ── Argument Parser ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="llava-cli",
        description="LLaVA Production CLI — multimodal inference from the command line",
    )

    # Global args
    parser.add_argument("--model",       default="llava-hf/llava-v1.6-mistral-7b-hf")
    parser.add_argument("--quant",       default="int4", choices=["none", "int8", "int4"])
    parser.add_argument("--max-tokens",  type=int, default=512, dest="max_tokens")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--sample",      action="store_true", help="Enable sampling")
    parser.add_argument("--system-prompt", default=None, dest="system_prompt")
    parser.add_argument("--json",        action="store_true", help="Output as JSON")

    subs = parser.add_subparsers(dest="command", required=True)

    # analyze
    p = subs.add_parser("analyze", help="Analyze a single image")
    p.add_argument("--image",  required=True)
    p.add_argument("--prompt", required=True)
    p.set_defaults(func=cmd_analyze)

    # medical
    p = subs.add_parser("medical", help="Medical image analysis")
    p.add_argument("--image",        required=True)
    p.add_argument("--modality",     default="general",
                   choices=[m.value for m in ImagingModality])
    p.add_argument("--extra-prompt", default=None, dest="extra_prompt")
    p.set_defaults(func=cmd_medical)

    # batch
    p = subs.add_parser("batch", help="Batch analysis from CSV")
    p.add_argument("--csv",    required=True, help="CSV with columns: image, prompt")
    p.add_argument("--output", default="results.jsonl")
    p.add_argument("--prompt", default=None, help="Default prompt if not in CSV")
    p.set_defaults(func=cmd_batch)

    # video
    p = subs.add_parser("video", help="Analyze a video file")
    p.add_argument("--video",  required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--frames", type=int, default=8)
    p.set_defaults(func=cmd_video)

    # stream
    p = subs.add_parser("stream", help="Streaming token output")
    p.add_argument("--image",  required=True)
    p.add_argument("--prompt", required=True)
    p.set_defaults(func=cmd_stream)

    # compare
    p = subs.add_parser("compare", help="Compare two medical images")
    p.add_argument("--before",   required=True)
    p.add_argument("--after",    required=True)
    p.add_argument("--modality", default="general",
                   choices=[m.value for m in ImagingModality])
    p.add_argument("--context",  default="pre-treatment vs post-treatment")
    p.set_defaults(func=cmd_compare)

    # preprocess
    p = subs.add_parser("preprocess", help="Check image quality and preprocess")
    p.add_argument("--image", required=True)
    p.add_argument("--save",  default=None, help="Save processed image to path")
    p.set_defaults(func=cmd_preprocess)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
