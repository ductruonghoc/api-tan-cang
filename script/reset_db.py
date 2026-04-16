"""
script/reset_db.py
Utility to reset the SQLite database.

Modes:
  default (--soft)  : DELETE all rows, keep schema intact. Fast, preserves structure.
  --schema          : DROP all tables + recreate from ORM models. Use after schema changes.

Usage:
    python -m script.reset_db           # soft reset (data only)
    python -m script.reset_db --schema  # hard reset (schema + data)
"""
import argparse
import sys
from pathlib import Path
from sqlalchemy import create_engine, text

sys.path.append(str(Path(__file__).parent.parent))

from core.config import get_settings
from core.database import Base, init_db


def _clean_faiss_files(settings) -> None:
    for path in [settings.FAISS_INDEX_PATH, settings.FAISS_MAPPING_PATH]:
        if path.exists():
            path.unlink()
            print(f"  Removed: {path.name}")


def hard_reset(settings) -> None:
    """Drop all tables and recreate schema from ORM models. Resolves any schema mismatch."""
    print(">>> HARD RESET — dropping all tables and recreating schema...")
    engine = create_engine(settings.sqlite_sync_url)

    with engine.begin() as conn:
        conn.execute(text("PRAGMA foreign_keys = OFF;"))

        # Drop FTS virtual table and its triggers manually (not tracked by SQLAlchemy)
        for obj in [
            "media_chunks_au", "media_chunks_ad", "media_chunks_ai",  # triggers
            "media_chunks_fts",                                         # FTS virtual table
        ]:
            conn.execute(text(f"DROP TRIGGER IF EXISTS {obj};") if "trigger" not in obj.lower()
                         else text(f"DROP TRIGGER IF EXISTS {obj};"))

        conn.execute(text("DROP TABLE IF EXISTS media_chunks_fts;"))

        conn.execute(text("PRAGMA foreign_keys = ON;"))

    # Drop all ORM-tracked tables
    Base.metadata.drop_all(engine)
    print("  All tables dropped.")

    # Recreate everything (tables + FTS + triggers + indexes)
    init_db(db_path=settings.sqlite_url, sync_url=settings.sqlite_sync_url)
    print("  Schema recreated from ORM models.")

    _clean_faiss_files(settings)

    with engine.connect() as conn:
        conn.execute(text("VACUUM;"))
    print("  Database vacuumed.")
    print(">>> Hard reset complete.\n")


def soft_reset(settings) -> None:
    """Delete all rows but keep the existing schema intact."""
    print(">>> SOFT RESET — clearing all data...")
    engine = create_engine(settings.sqlite_sync_url)

    with engine.begin() as conn:
        conn.execute(text("PRAGMA foreign_keys = OFF;"))

        # Clear FTS index before deleting media_chunks to avoid trigger errors
        try:
            conn.execute(text("DELETE FROM media_chunks_fts;"))
            print("  Cleared: media_chunks_fts")
        except Exception as e:
            print(f"  FTS clear skipped: {e}")

        # Delete in FK-safe dependency order (children before parents)
        tables_to_clear = [
            "faiss_indexes",
            "media_similarity",
            "messages",
            "sessions",
            "media_chunks",
            "media_files",
            "categories",
            "users",
        ]
        for table_name in tables_to_clear:
            try:
                conn.execute(text(f"DELETE FROM {table_name};"))
                print(f"  Cleared: {table_name}")
            except Exception as e:
                print(f"  Skipped {table_name}: {e}")

        # Reset AUTOINCREMENT counters
        try:
            conn.execute(text("DELETE FROM sqlite_sequence;"))
        except Exception:
            pass

        conn.execute(text("PRAGMA foreign_keys = ON;"))

    _clean_faiss_files(settings)

    with engine.connect() as conn:
        conn.execute(text("VACUUM;"))
    print("  Database vacuumed.")
    print(">>> Soft reset complete.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reset the RAG database.")
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Hard reset: drop all tables and recreate schema (use after schema changes).",
    )
    args = parser.parse_args()

    cfg = get_settings()
    print(f"Target DB: {cfg.DB_PATH}\n")

    if args.schema:
        hard_reset(cfg)
    else:
        soft_reset(cfg)