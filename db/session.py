import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .models import Base

_engine = None
_SessionFactory = None


def init_engine(database_url: str = None):
    """Call once per process (e.g. inside a Modal function/container)."""
    global _engine, _SessionFactory
    database_url = database_url or os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL not set")
    if _engine is None:
        _engine = create_engine(database_url, pool_pre_ping=True)
        _SessionFactory = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
        Base.metadata.create_all(_engine)
    return _engine


def get_session():
    """Returns a fresh Session. Caller is responsible for closing it."""
    if _SessionFactory is None:
        init_engine()
    return _SessionFactory()
