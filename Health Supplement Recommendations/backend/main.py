"""건강기능식품 추천 LLM API — EXAONE 3.0 7.8B + LoRA 어댑터.

로컬 실행 (Mac/Linux):
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
"""

import json
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# ── 모델 경로 (어댑터 파일들이 있는 폴더) ──
MODEL_DIR = Path("./model")

app = FastAPI(title="건강기능식품 추천 LLM API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 디바이스 결정 (CUDA > Apple MPS > CPU) ──
if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
    DEVICE_MAP: str | None = "auto"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float16
    DEVICE_MAP = None
else:
    DEVICE = "cpu"
    DTYPE = torch.float32
    DEVICE_MAP = None

print(f"▶ 디바이스: {DEVICE} (dtype={DTYPE})")

# ── 시작 시 모델 로드 ──
print("▶ adapter_config.json에서 베이스 모델 확인 중...")
with open(MODEL_DIR / "adapter_config.json", encoding="utf-8") as f:
    adapter_cfg = json.load(f)

base_model_id: str = adapter_cfg["base_model_name_or_path"]
print(f"▶ 베이스 모델: {base_model_id}")

print("▶ 토크나이저 로드 중...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)

print("▶ 베이스 모델 로드 중... (첫 실행 시 다운로드 ~15GB 소요)")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=DTYPE,
    device_map=DEVICE_MAP,
    trust_remote_code=True,
)

print("▶ LoRA 어댑터 적용 중...")
model = PeftModel.from_pretrained(base_model, str(MODEL_DIR))
model.eval()

if DEVICE_MAP is None:
    model = model.to(DEVICE)

print(f"✅ 모델 준비 완료 ({DEVICE})")


# ── 요청/응답 스키마 ──
class ChatMessage(BaseModel):
    role: str   # "user" | "assistant" | "system"
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_new_tokens: int = 400          # 의학 task — 길이 제한 (반복 억제)
    temperature: float = 0.15          # 의학 task — 낮춤 (창의성 X, 일관성)
    top_p: float = 0.85
    repetition_penalty: float = 1.2    # 반복 강하게 억제
    no_repeat_ngram_size: int = 4      # 4-gram 이상 반복 차단
    stream: bool = False


# ── EXAONE 채팅 프롬프트 포맷 ──
SYSTEM_PROMPT = (
    "당신은 건강기능식품 전문 AI 어시스턴트입니다. "
    "사용자의 나이, 성별, 기저질환, 복용 중인 약, 영양 상태를 파악하여 "
    "식약처 인증 건강기능식품을 안전하고 정확하게 추천합니다. "
    "약물 상호작용이 우려되는 경우 반드시 경고를 표시하세요. "
    "응답은 반드시 한국어로 작성하며, 단정·진단·치료 표현은 사용하지 않습니다."
)


def build_prompt(messages: list[ChatMessage]) -> str:
    prompt = f"[|system|]{SYSTEM_PROMPT}[|endofturn|]\n"
    for msg in messages:
        if msg.role == "user":
            prompt += f"[|user|]{msg.content}[|endofturn|]\n"
        elif msg.role == "assistant":
            prompt += f"[|assistant|]{msg.content}[|endofturn|]\n"
    prompt += "[|assistant|]"
    return prompt


def clean_response(text: str) -> str:
    """응답 후처리: 잡 텍스트·반복·키릴 문자 잘라내기."""
    # 1. 두 번째 "한 달 식단" 또는 "[|user|]"·"[|system|]" 등장 시 그 앞까지만
    cutoff_markers = [
        "\n\n한 달 식단", "[|user|]", "[|system|]", "[|assistant|]",
        "Архів", "```json", "```bash", "prescribed", "concludes",
        "pornôs", "(@건강정보 어시스턴트)", "[RX]",
    ]
    for marker in cutoff_markers:
        idx = text.find(marker)
        if idx > 100:  # 응답 시작 부분은 살리고, 후반 잡소리만 제거
            text = text[:idx]
            break
    return text.strip()


# ── 스트리밍 응답 ──
def generate_stream(prompt: str, req: ChatRequest):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        do_sample=req.temperature > 0,
        repetition_penalty=req.repetition_penalty,
        no_repeat_ngram_size=req.no_repeat_ngram_size,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    for token in streamer:
        yield f"data: {json.dumps({'token': token})}\n\n"
    yield "data: [DONE]\n\n"


# ── 엔드포인트 ──
@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        prompt = build_prompt(req.messages)

        if req.stream:
            return StreamingResponse(
                generate_stream(prompt, req),
                media_type="text/event-stream",
            )

        # 일반 응답
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                do_sample=req.temperature > 0,
                repetition_penalty=req.repetition_penalty,
                no_repeat_ngram_size=req.no_repeat_ngram_size,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_ids, skip_special_tokens=True)
        return {"response": clean_response(response)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "base_model": base_model_id,
        "device": DEVICE,
        "dtype": str(DTYPE),
    }
