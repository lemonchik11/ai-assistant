from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy.orm import Session

from app.ai.prompts import SYSTEM_PROMPT
from app.schemas.ask import ChatResponse
from app.services.knowledge import get_context


def answer(db: Session, question: str, llm: ChatGoogleGenerativeAI) -> ChatResponse:
    context = get_context(db, question)

    print(context)

    if not context:
        return ChatResponse(
            answer='В базе знаний нет информации для ответа.',
            source_ids=[],
            needs_human_support=True
        )

    promt = ChatPromptTemplate.from_messages([
        ('system', SYSTEM_PROMPT),
        ('human', 'Контекст: {context}. Вопрос: {question}')
    ])

    llm = llm.with_structured_output(ChatResponse)

    chain = promt | llm
    return chain.invoke({'context': context, 'question': question})
