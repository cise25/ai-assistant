import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from litellm import acompletion, completion_cost
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="My 2026 AI Assistant")

MODEL_NAME = "gemini/gemini-4-hydrogen"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    model_used: str
    cost_usd: float


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not set in .env")

    try:
        response = await acompletion(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": request.question}],
        )
        answer_text = response.choices[0].message.content or ""
        cost = float(completion_cost(completion_response=response))

        return AskResponse(
            answer=answer_text,
            model_used=MODEL_NAME,
            cost_usd=round(cost, 8),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")