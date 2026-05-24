#!/usr/bin/env bash
# 한 번에 실행: 의존성 설치 → 학습 → 평가
# 사용: bash run.sh
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================"
echo " HFF sLLM (Qwen3-8B QLoRA) — RunPod 자동 실행"
echo "============================================"

# 1. 의존성
if [ ! -f ".setup_done" ]; then
  echo ""
  echo "[Step 1/3] 의존성 설치"
  bash setup.sh
  touch .setup_done
else
  echo ""
  echo "[Step 1/3] 의존성 이미 설치됨 (skip). 재설치하려면: rm .setup_done"
fi

# 2. 학습
echo ""
echo "[Step 2/3] QLoRA 학습 (130개 데이터, epoch 2)"
python train.py 2>&1 | tee outputs/train.log

# 3. 평가
ADAPTER="outputs/qwen3-8b-hff/final"
if [ -d "$ADAPTER" ]; then
  echo ""
  echo "[Step 3/3] 베이스 vs 파인튜닝 블라인드 평가"
  python eval.py --adapter "$ADAPTER" 2>&1 | tee outputs/eval.log
  echo ""
  echo "============================================"
  echo " 완료! 다음 산출물을 다운로드하세요:"
  echo "   outputs/qwen3-8b-hff/final/     (LoRA 어댑터)"
  echo "   outputs/eval/blind_form.md      (약사 평가용)"
  echo "   outputs/eval/blind_mapping.json (평가 후 공개)"
  echo "   outputs/eval/raw_outputs.json   (원본 응답)"
  echo "============================================"
else
  echo "학습 실패 — $ADAPTER 가 없습니다. outputs/train.log 확인."
  exit 1
fi
