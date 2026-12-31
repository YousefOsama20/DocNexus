"""Initialize the local Docker database from DocNexus SQLAlchemy models."""

import argparse

from sqlalchemy import (
    DDL,
    URL,
    column,
    create_engine,
    exists,
    func,
    inspect,
    select,
    table,
)

from models.database.connection import password
from models.database.models import Base


def initialize(rebuild_empty: bool = False, *, port: int = 5401) -> None:
    """Create the schema and restricted application role in one PostgreSQL transaction.

    Args:
        rebuild_empty: Recreate only the modeled tables after locking and checking them.
        port: Local PostgreSQL port, overridable for an isolated integration test.

    Raises:
        RuntimeError: If a requested rebuild would remove stored data.
        SQLAlchemyError: If PostgreSQL rejects a setup operation.
    """
    target = URL.create(
        "postgresql+psycopg", username="docnexus_admin", password=password("admin_password"),
        host="127.0.0.1", port=port, database="docnexus",
    )
    engine = create_engine(target, hide_parameters=True, connect_args={"connect_timeout": 5})
    try:
        with engine.begin() as db:
            db.execute(select(func.pg_advisory_xact_lock(func.hashtext("docnexus.schema"))))
            db.execute(DDL("CREATE EXTENSION IF NOT EXISTS vector"))
            roles = table("pg_roles", column("rolname"), schema="pg_catalog")
            if not db.scalar(select(exists().where(roles.c.rolname == "docnexus_app"))):
                # Role DDL cannot use a bound password. Keep the secret transaction-local.
                db.scalar(select(func.set_config("docnexus.app_password", password("app_password"), True)))
                db.execute(DDL("""
                    DO $role$
                    BEGIN
                        EXECUTE format('CREATE ROLE docnexus_app LOGIN PASSWORD %%L',
                                       current_setting('docnexus.app_password'));
                    END
                    $role$
                """))
            if rebuild_empty:
                existing = set(inspect(db).get_table_names(schema="public"))
                for model_table in Base.metadata.sorted_tables:
                    if model_table.name in existing:
                        db.execute(DDL(f"LOCK TABLE public.{model_table.name} IN ACCESS EXCLUSIVE MODE"))
                        if db.scalar(select(exists().select_from(model_table))):
                            raise RuntimeError(f"Rebuild refused because {model_table.name} contains records")
                Base.metadata.drop_all(db)
            Base.metadata.create_all(db)
            db.execute(DDL("GRANT SELECT, INSERT ON documents, document_files TO docnexus_app"))
            db.execute(DDL("GRANT SELECT, INSERT, UPDATE ON jobs TO docnexus_app"))
    finally:
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-empty", action="store_true", help="Recreate empty DocNexus tables only")
    initialize(parser.parse_args().rebuild_empty)
    print("DocNexus SQLAlchemy schema ready.")
