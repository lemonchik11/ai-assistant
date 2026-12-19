from typing import Annotated

from fastapi import APIRouter, Depends

from langchain.chat_models import BaseChatModel
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.ask import ChatResponse, ChatRequesr
from app.services.chat import answer
from app.ai.llm import get_llm

router = APIRouter()


@router.post('/ask')
def ask(
        payload: ChatRequesr,
        llm: Annotated[BaseChatModel, Depends(get_llm)],
        db: Annotated[Session, Depends(get_db)]
    ) -> ChatResponse:
    return ChatResponse(answer=answer(db, payload.question, llm))