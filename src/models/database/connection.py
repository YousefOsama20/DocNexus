"""SQLAlchemy session factories for PostgreSQL and the local SQLite fallback."""

from functools import lru_cache
from pathlib import Path

from sqlalchemy import URL, create_engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

SECRETS = Path(__file__).resolve().parents[3] / ".secrets"


def password(name: str) -> str:
    """Read a Compose secret without placing the password in configuration or logs."""
    try:
        return (SECRETS / name).read_text(encoding="ascii").strip()
    except OSError as error:
        raise SQLAlchemyError("Database password file unavailable") from error


@lru_cache(maxsize=4)
def postgres_sessions(url: str) -> sessionmaker:
    """Reuse a bounded pool and give each operation its own transaction."""
    target = make_url(url).set(drivername="postgresql+psycopg", password=password("app_password"))
    engine = create_engine(
        target, pool_pre_ping=True, pool_size=5, max_overflow=5,
        connect_args={"connect_timeout": 5}, hide_parameters=True,
    )
    return sessionmaker(engine, expire_on_commit=False)


def local_sessions(path: Path, model) -> sessionmaker:
    """Initialize one legacy SQLite table and close each connection after use."""
    engine = create_engine(
        URL.create("sqlite", database=str(path)), poolclass=NullPool,
        connect_args={"timeout": 30}, hide_parameters=True,
    )
    model.__table__.create(engine, checkfirst=True)
    return sessionmaker(engine, expire_on_commit=False)
