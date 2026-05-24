# 로컬 실행 가이드 — HFF sLLM (EXAONE 3.0 7.8B + LoRA)

## 디렉터리 구조

```
Health Supplement Recommendations/
├── backend/
│   ├── main.py              # FastAPI 서버 (port 8000)
│   ├── requirements.txt
│   └── model/               # ← 여기에 학습된 LoRA 어댑터 + 토크나이저 (final 폴더 내용)
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── tokenizer.json
│       └── ...
├── src/                     # React frontend (Vite)
├── package.json
└── vite.config.ts
```

## Step 1 — 모델 파일 복사 (한 번만)

`final/` 폴더 내용을 `backend/model/`로 복사:

```bash
mkdir -p backend/model
cp /Users/gimhwian/Downloads/final/* backend/model/
ls backend/model/   # 확인: adapter_config.json, adapter_model.safetensors 등
```

## Step 2 — Backend 실행 (FastAPI)

### 2-1. Python 가상환경 생성·의존성 설치 (한 번만)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2-2. 서버 시작

```bash
uvicorn main:app --reload --port 8000
```

초기 로딩:
- 첫 실행 시 EXAONE 3.0 7.8B 다운로드 ~15GB (HuggingFace 캐시: `~/.cache/huggingface/`)
- 모델 로드 시간: Apple Silicon 1-3분 / CPU 5-10분

성공하면 다음 로그:
```
▶ 디바이스: mps (또는 cpu / cuda)
▶ 베이스 모델: LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct
▶ 모델 로드 중...
✅ 모델 준비 완료 (mps)
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### 2-3. 헬스 체크

```bash
curl http://localhost:8000/health
```

응답:
```json
{"status": "ok", "base_model": "LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct", "device": "mps", ...}
```

## Step 3 — Frontend 실행 (Vite)

새 터미널에서:

```bash
cd "Health Supplement Recommendations"
npm install      # 또는 pnpm install
npm run dev
```

브라우저: http://localhost:5173 (또는 vite 출력 포트)

## 추론 속도 예상 (디바이스별)

| 디바이스 | 속도 | 응답 시간 (400 토큰) |
|---|---|---|
| NVIDIA GPU (CUDA) | 30-60 tok/s | 7-15초 |
| Apple Silicon M2/M3 (MPS) | 8-15 tok/s | 30-60초 |
| Apple Silicon M1 (MPS) | 5-10 tok/s | 1-2분 |
| Intel Mac (CPU) | 2-4 tok/s | 2-5분 |

⚠️ **Apple Silicon Mac이 아니면 추론이 매우 느립니다.** 대안:
- Mac에 외부 NVIDIA eGPU
- RunPod에 backend 띄우고 frontend만 로컬
- llama.cpp / mlx-lm으로 변환 (양자화)

## 추론 파라미터 (의학 task 최적화)

`backend/main.py`에 기본값 박혀있음. frontend에서 override 가능:

| 파라미터 | 기본값 | 역할 |
|---|---|---|
| `temperature` | 0.15 | 의학 답변의 일관성·정밀도 (낮을수록 결정적) |
| `top_p` | 0.85 | 상위 확률 토큰만 고려 |
| `repetition_penalty` | 1.2 | 반복 강하게 억제 |
| `no_repeat_ngram_size` | 4 | 4-gram 이상 반복 차단 |
| `max_new_tokens` | 400 | 응답 길이 제한 |

## 후처리

응답 끝의 잡 텍스트 자동 제거:
- `[|user|]`, `[|system|]` 등 EXAONE 토큰
- 키릴 문자 (`Архів`)
- 코드 블록 (` ```json`, ` ```bash`)
- 영어 잡어 (`prescribed`, `concludes`)

## 트러블슈팅

### "ImportError: cannot import name 'RopeParameters'"
EXAONE 3.5는 transformers 4.50+ 필요. 우리는 3.0 사용해 회피.
만약 발생: `pip install --upgrade transformers==4.49.0`

### Mac에서 메모리 부족 (OOM)
```python
# main.py에서 dtype을 더 작게:
DTYPE = torch.float16  # → torch.bfloat16 시도
# 또는 4bit 양자화 (Mac 호환 라이브러리 추가 필요)
```

### Frontend가 backend에 연결 못 함
- CORS 확인 (`allow_origins=["*"]` 이미 설정됨)
- backend가 정말 8000에서 listening 중인지: `lsof -i :8000`
- frontend의 fetch URL이 `http://localhost:8000/chat`인지 확인

### 첫 응답이 너무 오래 걸림
- 첫 추론은 모델 워밍업 (~30초 추가)
- 두 번째부터 정상 속도

## 정상 작동 확인 — curl 테스트

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "한 달 식단 분석 결과 마그네슘이 권장량 대비 55% 부족합니다. 25세 여성, 직장인, 스트레스 높음. 추천해 주세요."}
    ]
  }'
```

응답 예시:
```json
{
  "response": "한 달 식단을 보니 마그네슘이 권장량 대비 55% 수준으로 부족한 상태입니다.\n\n마그네슘은 신경·근육 기능과 스트레스 완화에 관여합니다.\n\n추천 형태는 글리시네이트입니다..."
}
```

## 다음 단계 (선택)

- **Apple Silicon 최적화**: MLX-LM으로 모델 변환 → 2-3배 빠름
- **양자화**: GGUF 변환 + llama.cpp → CPU에서도 실시간
- **배포**: Vercel (frontend) + RunPod·Modal (backend) 분리
