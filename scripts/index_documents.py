from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import BASE_DIR
from app.ai.embeddings import embed, EmbeddingTaskType
from app.db.session import SessionLocal
from app.repositories.chunks import add_chuncs


def main() -> None:
    paths = sorted((BASE_DIR / 'data' / 'docs').glob('*.md'))
    texts = [path.read_text(encoding='utf-8') for path in paths]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = []

    for text in texts:
        chunks.extend(splitter.split_text(text))

    vectors = embed(chunks, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with SessionLocal.begin() as db:
        add_chuncs(db, chunks, vectors)

    print(f'Проиндексировано документов: {len(chunks)}')


if __name__ == '__main__':
    main()