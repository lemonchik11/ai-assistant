from pydantic import BaseModel, Field


class ChatRequesr(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str
    thread_id: int


class ChatResponse(BaseModel):
    answer: str
    source_ids: list[int] = Field(
        description='ID использованных документов.'
    )
    needs_human_support: bool = Field(
        description='Требуется ли помощь поддержки.'
    )