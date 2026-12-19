from pydantic import BaseModel


class ChatRequesr(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str