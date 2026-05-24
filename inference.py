"""단일 추론 헬퍼 — EXAONE 3.0 디스크 경로 이관 완료."""

from __future__ import annotations

import os

# [디스크 및 네트워크 패치] 최상단 배치
os.environ["HF_HOME"] = "/root/hf_cache"
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "당신은 한국인 사용자에게 한 달 식단 분석 결과를 토대로 "
    "건강기능식품을 추천하는 영양 정보 어시스턴트입니다.\n"
    "응답 원칙: 영양소 형태까지 구체적으로 추천하고, 의약품·기저질환 상호작용을 "
    "명시하며, 고위험 케이스는 전문가 상담을 권유합니다. "
    "단정·진단·치료 표현은 사용하지 않습니다."
)


def load_model(base_model: str, adapter_path: str | None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
        
    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tok


def generate(model, tok, user_input: dict, max_new_tokens: int = 768) -> str:
    user_content = (
        "한 달 식단 분석 결과를 바탕으로 건기식을 추천해주세요.\n\n"
        f"[사용자 정보]\n```json\n{json.dumps(user_input, ensure_ascii=False, indent=2)}\n```"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    prompt_ids = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        out = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.1,              # 0.7 -> 0.1 하향으로 엄격한 팩트체크 기반 생성 유도
            top_p=0.9,
            repetition_penalty=1.1,      # EXAONE 3.0 모델이 성능을 가장 잘 발휘하는 최적의 루프 패널티 지정
            no_repeat_ngram_size=3,       # 코드 유출 및 앵무새 문장 붕괴 현상 차단
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id
        )
    completion = tok.decode(out[0][prompt_ids.shape[-1]:], skip_special_tokens=True)
    return completion.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct")
    p.add_argument("--adapter", default=None, help="LoRA 어댑터 경로. 없으면 베이스만")
    p.add_argument("--input_json", required=True, help="입력 JSON")
    p.add_argument("--scenario_id", default=None, help="특정 ID 지정")
    args = p.parse_args()

    raw = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "scenarios" in raw:
        if args.scenario_id:
            payload = next(s["input"] for s in raw["scenarios"] if s["id"] == args.scenario_id)
        else:
            payload = raw["scenarios"][0]["input"]
    else:
        payload = raw

    model, tok = load_model(args.base, args.adapter)
    print("\n=== 입력 ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("\n=== 응답 ===")
    print(generate(model, tok, payload))


if __name__ == "__main__":
    main()