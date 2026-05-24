import os

# =====================================================================
# [필수] 허깅페이스에서 복사한 Classic Read 토큰 문자열을 넣어주세요.
# =====================================================================
HF_TOKEN = ""
# =====================================================================

# 35GB의 여유가 있는 루트 파티션 영역으로 경로 고정 및 유령 변수 차단
os.environ["HF_ENDPOINT"] = "https://huggingface.co"
os.environ["HF_HOME"] = "/root/hf_cache"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["WANDB_DISABLED"] = "true"

if HF_TOKEN and "실제_hf" not in HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    print(f"· 토큰 환경 변수 등록 완료 (앞글자: {HF_TOKEN[:8]}...)")
    print(f"· 접속 엔드포인트 강제 초기화: {os.environ['HF_ENDPOINT']}")

import argparse
from pathlib import Path
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--train", default=str(ROOT / "data" / "train.jsonl"))
    p.add_argument("--val", default=str(ROOT / "data" / "val.jsonl"))
    p.add_argument("--out", default=str(ROOT / "outputs" / "exaone3-hff"))
    p.add_argument("--epochs", type=float, default=5.0)
    
    # L40S 48GB VRAM 하드웨어 최적화 가속 세팅
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max_seq_len", type=int, default=2048)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--no_wandb", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[1/4] 토크나이저·모델 로딩: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, 
        trust_remote_code=True,
        token=os.environ.get("HF_TOKEN")
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("· 공식 서버로부터 안전 디스크 영역으로 가중치 다운로드 시작...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        token=os.environ.get("HF_TOKEN")
    )
    
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    print(f"[2/4] 데이터 로딩: {args.train}, {args.val}")
    ds = load_dataset("json", data_files={"train": args.train, "validation": args.val})
    print(f"  train: {len(ds['train'])}개 / val: {len(ds['validation'])}개")

    def formatting_func(example):
        return tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )

    print("[3/4] 학습 시작")
    sft_config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=5,
        eval_strategy="epoch",
        # -------------------------------------------------------------
        # [디스크 폭발 방지 핵심 패치] 에폭별 중간 체크포인트 저장을 전면 중단합니다.
        # -------------------------------------------------------------
        save_strategy="no",
        load_best_model_at_end=False,
        # -------------------------------------------------------------
        gradient_checkpointing=True,
        max_seq_length=args.max_seq_len,
        packing=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tokenizer,
        peft_config=lora,
        formatting_func=formatting_func,
    )

    trainer.train()

    print("[4/5] 최종 모델 저장")
    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"학습 완료 → {final_dir}")

    del trainer, model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[5/5] 자동 평가 실행")
    import subprocess
    import sys as _sys
    eval_path = ROOT / "eval.py"
    if not eval_path.exists():
        print(f"  eval.py 없음 ({eval_path}) — 수동 실행 필요")
        return
    try:
        subprocess.run(
            [_sys.executable, str(eval_path),
             "--adapter", str(final_dir),
             "--base", args.model],
            check=True,
        )
        print("\n전체 완료. outputs/eval/ 폴더에서 결과 확인.")
    except subprocess.CalledProcessError as e:
        print(f"  평가 실행 실패 (exit code {e.returncode}). 수동 실행:")
        print(f"  python eval.py --adapter {final_dir} --base {args.model}")


if __name__ == "__main__":
    main()