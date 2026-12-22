from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import ToolRuntime
from langchain.agents.structured_output import ToolStrategy

from app.ai.prompts import SYSTEM_PROMPT
from app.db.session import SessionLocal
from app.repositories.support_tickets import save_ticket
from app.services.billing import read_payment_history, read_subscription
from app.services.knowledge import get_context
from app.schemas.ask import AgentResponse

memory_saver = InMemorySaver()


BILLING_ID = 'demo-billing-1'


@tool
def get_subscription() -> dict:
    """Возвращает информацию о текущей подписке пользователя: тарифный план (plan), статус (status) и идентификатор биллинга (billing_id)."""
    return read_subscription()


@tool
def get_payment_history(billing_id: str) -> list[dict] | str:
    """Возвращает историю платежей пользователя по его billing_id. Сначала получи billing_id через get_subscription."""
    return read_payment_history(billing_id)


@tool
def create_support_ticket(description: str, runtime: ToolRuntime) -> dict:
    """Создаёт тикет (обращение) в службу поддержки с описанием проблемы пользователя и возвращает ID созданного тикета."""
    thread_id = runtime.config['configurable']['thread_id']

    with SessionLocal() as db:
        with db.begin():
            ticket_id = save_ticket(db, thread_id, description)

    return {'ticket_id': ticket_id}


@tool
def search_base(question: str):
    """Ищет документы векторным поиском по запросу пользователя."""
    with SessionLocal() as db:
        return get_context(db, question)


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[
            search_base,
            get_subscription,
            get_payment_history,
            create_support_ticket,
        ],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory_saver,
        response_format=ToolStrategy(AgentResponse)
    )