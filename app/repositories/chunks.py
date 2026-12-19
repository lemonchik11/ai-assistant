from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk
from app.config import settings


def search_chunks(db: Session, vector: list[float], top_k: int = 3):
    distance = Chunk.embedding.cosine_distance(vector)
    stmt = (select(
        Chunk.id, Chunk.content, distance
    )
    .where(distance <= settings.MAX_DISTANCE)
    .order_by(distance)
    .limit(top_k))
    return db.execute(stmt)


def add_chuncs(
    db: Session,
    texts: list[str],
    vectors: list[float]
):
    new_chunks = [
        Chunk(content=text, embedding=vector)
        for text, vector in zip(texts, vectors)
    ]
    db.add_all(new_chunks)
