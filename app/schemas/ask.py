from pydantic import BaseModel


class ChatRequesr(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str
    thread_id: int


class ChatResponse(BaseModel):
    answer: str