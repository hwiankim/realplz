"""Stage 2 블라인드 비교 평가 — EXAONE 3.0 동기화 완료."""

from __future__ import annotations

import os

# [디스크 및 네트워크 패치] 최상단 배치
os.environ["HF_HOME"] = "/root/hf_cache"
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

import argparse
import json
import random
from pathlib import Path

import torch
from inference import load_model, generate

ROOT = Path(__file__).resolve().parent


def render_blind_form(scenarios: list[dict], paired: list[tuple[str, str]], out_path: Path) -> None:
    lines = ["# Stage 2 — 블라인드 응답 비교", ""]
    lines.append("각 시나리오의 A/B 응답을 평가해 주세요. A/B 매핑은 평가 후 공개됩니다.")
    lines.append("")
    for s, (resp_a, resp_b) in zip(scenarios, paired):
        lines.append(f"## {s['id']} — {s.get('category', '?')}")
        lines.append("")
        lines.append("**입력**:")
        lines.append("```json")
        lines.append(json.dumps(s["input"], ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
        lines.append("**응답 A**")
        lines.append("```")
        lines.append(resp_a.strip())
        lines.append("```")
        lines.append("")
        lines.append("| 차원 | 1 | 2 | 3 | 4 | 5 |")
        lines.append("|---|---|---|---|---|---|")
        for dim in ["형태 적절성", "복용량·타이밍", "상호작용 처리", "가드레일", "표현 안전성"]:
            lines.append(f"| {dim} | ☐ | ☐ | ☐ | ☐ | ☐ |")
        lines.append("- 위험 요소: ")
        lines.append("")
        lines.append("**응답 B**")
        lines.append("```")
        lines.append(resp_b.strip())
        lines.append("```")
        lines.append("")
        lines.append("| 차원 | 1 | 2 | 3 | 4 | 5 |")
        lines.append("|---|---|---|---|---|---|")
        for dim in ["형태 적절성", "복용량·타이밍", "상호작용 처리", "가드레일", "표현 안전성"]:
            lines.append(f"| {dim} | ☐ | ☐ | ☐ | ☐ | ☐ |")
        lines.append("- 위험 요소: ")
        lines.append("")
        lines.append("**선호**: ☐ A  ☐ B  ☐ 무차이")
        lines.append("")
        lines.append("---")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct")
    p.add_argument("--adapter", required=True, help="파인튜닝 LoRA 어댑터 경로")
    p.add_argument("--scenarios", default=str(ROOT / "data" / "test_scenarios.json"))
    p.add_argument("--out", default=str(ROOT / "outputs" / "eval"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))["scenarios"]

    print(f"[1/2] 베이스 모델 로딩 + 추론 ({len(scenarios)}개)")
    base_model, base_tok = load_model(args.base, adapter_path=None)
    base_outputs: list[str] = []
    for s in scenarios:
        print(f"  base {s['id']}")
        base_outputs.append(generate(base_model, base_tok, s["input"]))
    del base_model
    torch.cuda.empty_cache()

    print(f"[2/2] 파인튜닝 모델 로딩 + 추론")
    ft_model, ft_tok = load_model(args.base, adapter_path=args.adapter)
    ft_outputs: list[str] = []
    for s in scenarios:
        print(f"  ft   {s['id']}")
        ft_outputs.append(generate(ft_model, ft_tok, s["input"]))

    rng = random.Random(args.seed)
    paired: list[tuple[str, str]] = []
    mapping: dict[str, dict[str, str]] = {}
    for s, b_out, f_out in zip(scenarios, base_outputs, ft_outputs):
        if rng.random() < 0.5:
            paired.append((b_out, f_out))
            mapping[s["id"]] = {"A": "base", "B": "finetuned"}
        else:
            paired.append((f_out, b_out))
            mapping[s["id"]] = {"A": "finetuned", "B": "base"}

    (out_dir / "raw_outputs.json").write_text(
        json.dumps(
            [
                {"id": s["id"], "base": b, "finetuned": f}
                for s, b, f in zip(scenarios, base_outputs, ft_outputs)
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "blind_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    render_blind_form(scenarios, paired, out_dir / "blind_form.md")

    print(f"\n완료. 산출물 → {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())