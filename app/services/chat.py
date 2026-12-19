from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy.orm import Session

from app.repositories.chunks import search_chunks
from app.ai.prompts import SYSTEM_PROMPT
from app.services.knowledge import get_context


def answer(db: Session, question: str, llm: ChatGoogleGenerativeAI):
    context = get_context(db, question)

    promt = ChatPromptTemplate.from_messages([
        ('system', SYSTEM_PROMPT),
        ('human', 'Контекст: {context}. Вопрос: {question}')
    ])

    chain = promt | llm
    return chain.invoke({'context': context, 'question': question}).text
