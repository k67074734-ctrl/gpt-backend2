from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI
import os
import asyncio

app = FastAPI()

# =========================
# CORS CONFIG
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# OPENROUTER CLIENT
# =========================
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# =========================
# REQUEST MODEL
# =========================
class ChatRequest(BaseModel):
    message: str

# =========================
# STREAMING GENERATOR
# =========================
async def stream_response(request: ChatRequest):
    try:
        stream = client.chat.completions.create(
            model="arcee-ai/trinity-large-preview:free",
            messages=[
                {
                    "role": "user",
                    "content": request.message
                }
            ],
            stream=True,
            temperature=0.6,
            max_tokens=2048,
            top_p=0.9,
            extra_headers={
                "HTTP-Referer": "https://modhex-gpt.netlify.app/",  # required by OpenRouter
                "X-Title": "KrushnGPT",
            },
        )

        for chunk in stream:
            if (
                chunk.choices
                and chunk.choices[0].delta
                and chunk.choices[0].delta.content
            ):
                token = chunk.choices[0].delta.content
                yield f"data: {token}\n\n"

            await asyncio.sleep(0)

        yield "data: [DONE]\n\n"

    except Exception as e:
        yield f"data: Error: {str(e)}\n\n"
        yield "data: [DONE]\n\n"

# =========================
# CHAT ENDPOINT
# =========================
@app.post("/chat")
async def chat(request: ChatRequest):
    if not request.message or not request.message.strip():
        return StreamingResponse(
            iter(["data: Error: Message cannot be empty\n\n", "data: [DONE]\n\n"]),
            media_type="text/event-stream",
        )

    return StreamingResponse(
        stream_response(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

# =========================
# HEALTH CHECKS
# =========================
@app.get("/")
def root():
    return {"status": "ok", "message": "KrushnGPT Backend (OpenRouter) is running"}

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "KrushnGPT Backend",
        "model": "nvidia/nemotron-nano-12b-v2-vl:free",
        "provider": "OpenRouter",
    }

