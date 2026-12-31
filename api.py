
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llm import ask_question

app = FastAPI(
    title="Paystack AI Customer Support API",
    description="A RAG-powered assistant for answering questions using Paystack documentation.",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str


@app.get("/")
def home():
    return {
        "message": "Paystack AI Assistant API is running!"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):

    try:
        answer = ask_question(request.question)

        return {
            "question": request.question,
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
