from collections.abc import Iterator
import os

from dotenv import load_dotenv
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy import create_engine


load_dotenv()

database_url = os.environ.get('DATABASE_URL')

if not database_url:
    raise RuntimeError('Variable DATABASE_URL not found in the environment')

engine = create_engine(database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()