from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def run(fire: int, evidence: str, density: str, model: str) -> Path:
    folder = (ROOT / "fire_seed_outputs" / f"F{fire}" /
              f"F{fire}_{evidence}_{density}" / "A2_prompt_and_evidence")
    prompt_path = folder / "A2_prompt.txt"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prepared prompt not found: {prompt_path}")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Set it in the terminal before running.")

    output_path = folder / "A2_response.json"
    if output_path.exists():
        raise FileExistsError(f"A2 response already exists: {output_path}")

    prompt = prompt_path.read_text(encoding="utf-8-sig")
    content = [{"type": "input_text", "text": prompt}]
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"No image attachments found in {folder}")
    for path in images:
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "auto"})

    print(f"Sending one A2 request: F{fire} / {evidence} / {density}")
    print(f"Model: {model}; images: {len(images)}")
    response = OpenAI().responses.create(
        model=model,
        input=[{"role": "user", "content": content}],
    )
    if response.status != "completed":
        raise RuntimeError(f"API response status: {response.status}; no response saved")
    raw = response.output_text.strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model response was not valid JSON. Raw text:\n{raw}") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("roads"), list):
        raise ValueError(f"Response lacks a 'roads' list. Response:\n{raw}")

    # save model estimates as returned
    output_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    print(f"Saved {len(parsed['roads'])} road observations: {output_path}")
    if response.usage:
        print(f"Tokens used: {response.usage.total_tokens}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fire", type=int)
    parser.add_argument("evidence", choices=["fresh", "stale", "conflicting"])
    parser.add_argument("density", choices=["sparse", "medium", "dense"])
    parser.add_argument("--model", default="gpt-6.1-sol")
    args = parser.parse_args()
    run(args.fire, args.evidence, args.density, args.model)
