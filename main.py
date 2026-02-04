from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI
import os
import asyncio
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
from datetime import datetime
from typing import Optional, List

app = FastAPI()

# =========================
# DATABASE CONFIG (MongoDB)
# =========================
# You must set this in Render Environment Variables
MONGO_URL = os.getenv("MONGO_URL") 
client_db = AsyncIOMotorClient(MONGO_URL)
db = client_db["modhex_gpt_db"]
chats_collection = db["chats"]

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
# REQUEST MODELS
# =========================
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None # If None, creates a new chat

# =========================
# HELPERS
# =========================
def serialize_chat(chat):
    """Helper to convert MongoDB ObjectIds to strings"""
    return {
        "id": str(chat["_id"]),
        "title": chat.get("title", "New Chat"),
        "created_at": chat.get("created_at")
    }

# =========================
# COLD START FIX (PING)
# =========================
@app.get("/ping")
def ping():
    return {"status": "awake", "message": "I am up and running!"}

# =========================
# SIDEBAR: GET ALL SESSIONS
# =========================
@app.get("/sessions")
async def get_sessions():
    cursor = chats_collection.find({}).sort("created_at", -1).limit(20)
    sessions = await cursor.to_list(length=20)
    return [serialize_chat(s) for s in sessions]

# =========================
# LOAD SPECIFIC CHAT HISTORY
# =========================
@app.get("/sessions/{session_id}")
async def get_session_history(session_id: str):
    try:
        chat = await chats_collection.find_one({"_id": ObjectId(session_id)})
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        # Return the list of messages
        return {"messages": chat.get("messages", [])}
    except:
        raise HTTPException(status_code=400, detail="Invalid Session ID")

# =========================
# STREAMING & SAVING LOGIC
# =========================
async def stream_response_and_save(message: str, history: List[dict], session_id: str):
    full_response = ""
    
    # 1. Prepare messages for AI (History + New Message)
    ai_messages = history + [{"role": "user", "content": message}]

    try:
        stream = client.chat.completions.create(
            model="arcee-ai/trinity-large-preview:free",
            messages=ai_messages,
            stream=True,
            temperature=0.6,
            max_tokens=2048,
            top_p=0.9,
            extra_headers={
                "HTTP-Referer": "https://modhexgpt.netlify.app/",
                "X-Title": "ModhexGPT",
            },
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response += token
                yield f"data: {token}\n\n"
            await asyncio.sleep(0)

        yield "data: [DONE]\n\n"

        # 2. SAVE TO DATABASE after stream finishes
        # We append the User's question AND the AI's full answer
        await chats_collection.update_one(
            {"_id": ObjectId(session_id)},
            {
                "$push": {
                    "messages": {
                        "$each": [
                            {"role": "user", "content": message},
                            {"role": "assistant", "content": full_response}
                        ]
                    }
                }
            }
        )

    except Exception as e:
        yield f"data: Error: {str(e)}\n\n"
        yield "data: [DONE]\n\n"

# =========================
# MAIN CHAT ENDPOINT
# =========================
@app.post("/chat")
async def chat(request: ChatRequest):
    if not request.message.strip():
        return StreamingResponse(iter(["data: Error: Empty message\n\n"]), media_type="text/event-stream")

    session_id = request.session_id
    history = []

    # 1. Create New Session if ID is missing
    if not session_id:
        new_chat = {
            "title": request.message[:30] + "...", # Use first 30 chars as title
            "created_at": datetime.utcnow(),
            "messages": [] 
        }
        result = await chats_collection.insert_one(new_chat)
        session_id = str(result.inserted_id)
    else:
        # 2. Retrieve History if session exists
        chat_data = await chats_collection.find_one({"_id": ObjectId(session_id)})
        if chat_data:
            history = chat_data.get("messages", [])
            # Limit history to last 10 messages to save tokens/money
            history = history[-10:] 

    # 3. Stream Response (and send session_id in headers so frontend knows it)
    response = StreamingResponse(
        stream_response_and_save(request.message, history, session_id),
        media_type="text/event-stream"
    )
    
    # Send the Session ID back to frontend so it can save it
    response.headers["X-Session-ID"] = session_id
    return response

# =========================
# HEALTH CHECKS
# =========================
@app.get("/")
def root():
    return {"status": "ok", "message": "ModhexGPT Backend Running"}

@app.get("/health")
def health():
    return {"status": "healthy"}
