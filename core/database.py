"""
core/database.py
SQLAlchemy ORM models (media_files, media_chunks, categories, faiss_indexes)
that match the ERD exactly.  Provides both sync and async session factories.
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import Optional
import uuid

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
    Enum as SAEnum,
    JSON,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, backref, relationship
from sqlalchemy.sql import func


# ── Enums ─────────────────────────────────────────────────────────────────────


class ProcessedState(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class StorageMethod(str, enum.Enum):
    LOCAL = "local"
    S3 = "s3"


class UserRole(str, enum.Enum):
    MANAGER = "manager"
    STAFF = "staff"


class MessageRole(str, enum.Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


# ── Base ──────────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    pass


# ── Models ────────────────────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    phone: Mapped[str] = Column(String(20), nullable=False, unique=True, index=True)
    role: Mapped[UserRole] = Column(
        SAEnum(UserRole, name="user_role", native_enum=False),
        default=UserRole.STAFF,
        nullable=False,
    )
    password_hash: Mapped[str] = Column(String(255), nullable=False)
    display_name: Mapped[Optional[str]] = Column(String(100), nullable=True)
    is_active: Mapped[bool] = Column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = Column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    sessions: Mapped[list["ChatSession"]] = relationship(
        "ChatSession", back_populates="user", lazy="select"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} phone={self.phone!r} role={self.role}>"

class ChatSession(Base):
    __tablename__ = "sessions"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = Column(
        String(36),
        default=lambda: str(uuid.uuid4()),
        unique=True,
        nullable=False,
        index=True,
    )
    user_id: Mapped[Optional[int]] = Column(
        Integer, ForeignKey("users.id"), nullable=True, index=True
    )
    title: Mapped[Optional[str]] = Column(String(200), nullable=True)
    category_id: Mapped[Optional[int]] = Column(
        Integer, ForeignKey("categories.id"), nullable=True
    )
    created_at: Mapped[datetime] = Column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = Column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )
    # Soft delete (backup)
    is_deleted: Mapped[bool] = Column(Boolean, default=False, nullable=False)

    messages: Mapped[list["ChatMessage"]] = relationship(
        "ChatMessage",
        back_populates="session",
        order_by="ChatMessage.turn_index",
        cascade="all, delete-orphan",
        lazy="select",
    )
    user: Mapped[Optional["User"]] = relationship("User", back_populates="sessions")


class ChatMessage(Base):
    __tablename__ = "messages"

    __table_args__ = (
        UniqueConstraint("session_id", "turn_index", name="uq_messages_session_turn"),
        Index("ix_messages_session_created", "session_id", "created_at"),
    )

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = Column(
        Integer,
        ForeignKey("sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[MessageRole] = Column(
        SAEnum(MessageRole, name="message_role", native_enum=False), nullable=False
    )
    content: Mapped[str] = Column(Text, nullable=False)
    turn_index: Mapped[int] = Column(Integer, nullable=False)  # 0-based, dùng ORDER BY
    created_at: Mapped[datetime] = Column(DateTime, server_default=func.now())
    session: Mapped["ChatSession"] = relationship(
        "ChatSession", back_populates="messages"
    )


class Category(Base):
    __tablename__ = "categories"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    category: Mapped[str] = Column(String(200), nullable=False, unique=True)

    # Relationships
    media_files: Mapped[list["MediaFile"]] = relationship(
        "MediaFile", back_populates="category", lazy="select"
    )
    media_chunks: Mapped[list["MediaChunk"]] = relationship(
        "MediaChunk", back_populates="category", lazy="select"
    )

    def __repr__(self) -> str:
        return f"<Category id={self.id} category={self.category!r}>"


class MediaFile(Base):
    __tablename__ = "media_files"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    owner_id: Mapped[Optional[int]] = Column(Integer, nullable=True)
    organization_id: Mapped[Optional[int]] = Column(Integer, nullable=True)
    category_id: Mapped[Optional[int]] = Column(
        Integer, ForeignKey("categories.id"), nullable=True
    )
    storage_path: Mapped[str] = Column(String(1000), nullable=False)
    storage_method: Mapped[str] = Column(
        String(20), default=StorageMethod.LOCAL.value, nullable=False
    )
    original_name: Mapped[Optional[str]] = Column(String(500), nullable=True)
    file_size_bytes: Mapped[Optional[int]] = Column(Integer, nullable=True)
    mime_type: Mapped[Optional[str]] = Column(String(100), nullable=True)
    checksum: Mapped[Optional[str]] = Column(String(64), nullable=True)
    processed_state: Mapped[str] = Column(
        String(20), default=ProcessedState.PENDING.value, nullable=False
    )
    version: Mapped[int] = Column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False
    )

    # Relationships
    category: Mapped[Optional["Category"]] = relationship(
        "Category", back_populates="media_files"
    )
    chunks: Mapped[list["MediaChunk"]] = relationship(
        "MediaChunk",
        back_populates="media_file",
        foreign_keys="MediaChunk.media_file_id",
        cascade="all, delete-orphan",
    )

    summary: Mapped[Optional[str]] = Column(Text, nullable=True)
    summary_embedded: Mapped[bool] = Column(Integer, default=0)  # 0: False, 1: True

    # ── 5W Metadata (What, Which, Who, Why, When) ─────────────────────────────
    # Populated at ingest time by metadata_extractor.extract_doc_metadata()
    # Indexed in init_db() for fast SQL filtering in the media picker.
    # Each field is a noun phrase for keyword search (noun-centric).
    meta_what: Mapped[Optional[str]] = Column(
        String(150), nullable=True
    )  # main entity/event (5-10 words)
    meta_which: Mapped[Optional[str]] = Column(
        String(100), nullable=True
    )  # category/classification (3-7 words)
    meta_who: Mapped[Optional[str]] = Column(
        String(80), nullable=True
    )  # stakeholder/person (3-5 words)
    meta_why: Mapped[Optional[str]] = Column(
        String(150), nullable=True
    )  # purpose/goal (10-15 words)
    meta_when: Mapped[Optional[str]] = Column(
        String(80), nullable=True
    )  # timeframe (3-5 words, e.g. "Tháng 01/2026")

    # Priority weight: higher-authority docs score higher in reranking.
    # Default 1.0; set to 1.5 for Nghị định, 1.3 for Thông tư, etc.
    doc_priority: Mapped[float] = Column(
        __import__("sqlalchemy", fromlist=["Float"]).Float,
        default=1.0,
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<MediaFile id={self.id} name={self.original_name!r} state={self.processed_state}>"


class MediaChunk(Base):
    """
    Stores both parent chunks (parent_id IS NULL) and
    child chunks (parent_id references a parent chunk).
    Child chunks are what get embedded and stored in FAISS.
    Parent chunks provide the full-paragraph context for generation.
    """

    __tablename__ = "media_chunks"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    media_file_id: Mapped[int] = Column(
        Integer, ForeignKey("media_files.id", ondelete="CASCADE"), nullable=False
    )
    category_id: Mapped[Optional[int]] = Column(
        Integer, ForeignKey("categories.id"), nullable=True
    )
    parent_id: Mapped[Optional[int]] = Column(
        Integer, ForeignKey("media_chunks.id"), nullable=True
    )
    content: Mapped[str] = Column(Text, nullable=False)
    token_count: Mapped[Optional[int]] = Column(Integer, nullable=True)
    page_number: Mapped[Optional[int]] = Column(Integer, nullable=True)
    chunk_index: Mapped[int] = Column(Integer, default=0, nullable=False)
    char_start: Mapped[Optional[int]] = Column(Integer, nullable=True)
    char_end: Mapped[Optional[int]] = Column(Integer, nullable=True)
    checksum: Mapped[Optional[str]] = Column(String(64), nullable=True)

    # Relationships
    media_file: Mapped["MediaFile"] = relationship(
        "MediaFile", back_populates="chunks", foreign_keys=[media_file_id]
    )
    category: Mapped[Optional["Category"]] = relationship(
        "Category", back_populates="media_chunks"
    )
    children: Mapped[list["MediaChunk"]] = relationship(
        "MediaChunk",
        backref=backref("parent", remote_side="MediaChunk.id"),
        foreign_keys=[parent_id],
        lazy="select",
    )
    faiss_index: Mapped[Optional["FaissIndex"]] = relationship(
        "FaissIndex",
        back_populates="chunk",
        uselist=False,
        cascade="all, delete-orphan",
    )

    @property
    def is_parent(self) -> bool:
        return self.parent_id is None

    def __repr__(self) -> str:
        kind = "parent" if self.is_parent else "child"
        return (
            f"<MediaChunk id={self.id} {kind} "
            f"file_id={self.media_file_id} idx={self.chunk_index}>"
        )


class FaissIndex(Base):
    """
    Metadata sidecar for each FAISS vector.
    The actual float32 vectors live in the FAISS index file on disk.
    id == media_chunks.id (FK + PK).
    """

    __tablename__ = "faiss_indexes"

    id: Mapped[int] = Column(
        Integer, ForeignKey("media_chunks.id", ondelete="CASCADE"), primary_key=True
    )
    model_name: Mapped[str] = Column(String(200), nullable=False)
    created_at: Mapped[datetime] = Column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    # Relationship
    chunk: Mapped["MediaChunk"] = relationship(
        "MediaChunk", back_populates="faiss_index"
    )

    def __repr__(self) -> str:
        return f"<FaissIndex chunk_id={self.id} model={self.model_name!r}>"


class MediaSimilarity(Base):
    """
    Pre-computed pairwise similarity between MediaFiles, built at ingest time.

    Invariant: media1_id < media2_id  (canonical order, no duplicate pairs).

    score  – hybrid similarity ∈ [0, 1] from compute_wh_score + cosine fusion.
    Used by the FOCUSED-mode neighbor expander to widen context without a full
    DISCOVERY search.
    """

    __tablename__ = "media_similarity"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    media1_id: Mapped[int] = Column(
        Integer, ForeignKey("media_files.id", ondelete="CASCADE"), nullable=False
    )
    media2_id: Mapped[int] = Column(
        Integer, ForeignKey("media_files.id", ondelete="CASCADE"), nullable=False
    )
    score: Mapped[float] = Column(
        __import__("sqlalchemy", fromlist=["Float"]).Float,
        nullable=False,
    )
    created_at: Mapped[datetime] = Column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    media1: Mapped["MediaFile"] = relationship("MediaFile", foreign_keys=[media1_id])
    media2: Mapped["MediaFile"] = relationship("MediaFile", foreign_keys=[media2_id])

    def __repr__(self) -> str:
        return f"<MediaSimilarity ({self.media1_id}↔{self.media2_id}) score={self.score:.3f}>"

class Task(Base):
    __tablename__ = "tasks"
 
    id          = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title       = Column(String(500), nullable=False)
    description = Column(Text, nullable=False)
    assignees   = Column(JSON,  nullable=False, default=list)   # list[str]
    deadline    = Column(String(64), nullable=True)
    priority    = Column(
        SAEnum("low", "normal", "high", "urgent", name="task_priority"),
        default="normal",
    )
    category    = Column(String(200), nullable=True)
    raw_query   = Column(Text, nullable=True)
    status      = Column(
        SAEnum("pending", "in_progress", "done", "cancelled", name="task_status"),
        default="pending",
    )
    created_at  = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at  = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    def __repr__(self) -> str:
        return f"<Task id={self.id} title={self.title!r} status={self.status}>"

# ── Engine & Session factories ────────────────────────────────────────────────

_async_engine = None
_async_session_factory = None
_sync_engine = None


def init_db(db_path: str, sync_url: str) -> None:
    """
    Initialise both async and sync engines, create all tables.
    Call once at application startup (from app/main.py lifespan).
    """
    global _async_engine, _async_session_factory, _sync_engine

    _async_engine = create_async_engine(db_path, echo=False, future=True)
    _async_session_factory = async_sessionmaker(
        _async_engine, class_=AsyncSession, expire_on_commit=False
    )

    # Sync engine for table creation (aiosqlite doesn't support DDL easily)
    _sync_engine = create_engine(sync_url, echo=False, future=True)

    # Enable WAL mode for better concurrent read performance
    @event.listens_for(_sync_engine, "connect")
    def set_wal(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA journal_mode=WAL")
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(_sync_engine)

    # ── SQL Statements từ file .sql (FTS5 & Triggers) ─────────────────────────
    statements = [
        # 1. Tạo bảng ảo FTS5
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS media_chunks_fts USING fts5(
            chunk_id UNINDEXED,
            media_file_id UNINDEXED,
            content,
            tokenize='unicode61'
        );
        """,
        # 2. Trigger: Insert
        """
        CREATE TRIGGER IF NOT EXISTS media_chunks_ai AFTER INSERT ON media_chunks BEGIN
          INSERT INTO media_chunks_fts(chunk_id, media_file_id, content) 
          VALUES (new.id, new.media_file_id, new.content);
        END;
        """,
        # 3. Trigger: Delete
        """
        CREATE TRIGGER IF NOT EXISTS media_chunks_ad AFTER DELETE ON media_chunks BEGIN
          INSERT INTO media_chunks_fts(media_chunks_fts, chunk_id, media_file_id, content) 
          VALUES('delete', old.id, old.media_file_id, old.content);
        END;
        """,
        # 4. Trigger: Update
        """
        CREATE TRIGGER IF NOT EXISTS media_chunks_au AFTER UPDATE ON media_chunks BEGIN
          INSERT INTO media_chunks_fts(media_chunks_fts, chunk_id, media_file_id, content) 
          VALUES('delete', old.id, old.media_file_id, old.content);
          INSERT INTO media_chunks_fts(chunk_id, media_file_id, content) 
          VALUES (new.id, new.media_file_id, new.content);
        END;
        """,
        # 5. Các Index bổ sung cho 5W metadata và Similarity
        "CREATE INDEX IF NOT EXISTS ix_mf_meta_what  ON media_files (meta_what)",
        "CREATE INDEX IF NOT EXISTS ix_mf_meta_which ON media_files (meta_which)",
        "CREATE INDEX IF NOT EXISTS ix_mf_meta_who   ON media_files (meta_who)",
        "CREATE INDEX IF NOT EXISTS ix_mf_meta_why   ON media_files (meta_why)",
        "CREATE INDEX IF NOT EXISTS ix_mf_meta_when  ON media_files (meta_when)",
        "CREATE INDEX IF NOT EXISTS ix_ms_media1 ON media_similarity (media1_id, score DESC)",
        "CREATE INDEX IF NOT EXISTS ix_ms_media2 ON media_similarity (media2_id, score DESC)",
        "CREATE UNIQUE INDEX IF NOT EXISTS ix_ms_pair ON media_similarity (media1_id, media2_id)",
        "CREATE INDEX IF NOT EXISTS ix_messages_session_created ON messages (session_id, created_at)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_messages_session_turn ON messages (session_id, turn_index)",
    ]

    with _sync_engine.connect() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
        conn.commit()


async def get_session() -> AsyncSession:  # type: ignore[return]
    """FastAPI dependency: yield an AsyncSession."""
    if _async_session_factory is None:
        raise RuntimeError("Database not initialised. Call init_db() first.")
    async with _async_session_factory() as session:
        yield session


__all__ = [
    "Base",
    "User",
    "ChatSession",
    "ChatMessage",
    "Category",
    "MediaFile",
    "MediaChunk",
    "FaissIndex",
    "MediaSimilarity",
    "MessageRole",
    "ProcessedState",
    "StorageMethod",
    "UserRole",
    "init_db",
    "get_session",
]
