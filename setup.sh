#!/usr/bin/env bash
# RunPod 컨테이너에서 한 번 실행 (의존성 설치만)
# CUDA 12.4 + Python 3.11 환경 가정 (runpod/pytorch:2.4.0-py3.11-cuda12.4.1 이미지)
set -euo pipefail

echo "[1/3] 시스템 패키지"
apt-get update -y >/dev/null 2>&1 || true
apt-get install -y git-lfs >/dev/null 2>&1 || true
git lfs install >/dev/null 2>&1 || true

echo "[2/3] PyTorch (CUDA 12.4) — 컨테이너 기본 torch와 강제 일치"
pip install --upgrade pip >/dev/null
pip install --force-reinstall \
  torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu124

echo "[3/3] 나머지 Python 의존성"
pip install -r requirements.txt

echo "준비 완료. 다음으로 'bash run.sh' 또는 'python train.py' 실행."
