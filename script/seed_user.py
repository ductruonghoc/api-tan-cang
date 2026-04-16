"""
script/seed_user.py
Seed a test user into the database for login/session testing.

Usage:
    python script/seed_user.py
    python script/seed_user.py --phone 0xxxxxxxxx --password mypassword --role manager
"""
import sys
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from core.config import get_settings
from core.database import Base, User, UserRole, init_db
from app.services.auth.utils import get_password_hash


def seed_user(phone: str, password: str, display_name: str, role: UserRole) -> None:
    settings = get_settings()
    init_db(db_path=settings.sqlite_url, sync_url=settings.sqlite_sync_url)

    engine = create_engine(settings.sqlite_sync_url)

    with Session(engine) as session:
        existing = session.query(User).filter(User.phone == phone).first()
        if existing:
            print(f"[!] User với phone '{phone}' đã tồn tại (id={existing.id}), bỏ qua.")
            return

        user = User(
            phone=phone,
            password_hash=get_password_hash(password),
            display_name=display_name,
            role=role,
            is_active=True,
        )
        session.add(user)
        session.commit()
        session.refresh(user)

        print(f"[✓] Đã tạo user:")
        print(f"    id           : {user.id}")
        print(f"    phone        : {user.phone}")
        print(f"    display_name : {user.display_name}")
        print(f"    role         : {user.role.value}")
        print(f"    password     : {password}  (raw, chỉ hiện lúc seed)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed a test user into the database.")
    parser.add_argument("--phone",        default="0901234567",  help="Phone number (dùng làm username khi login)")
    parser.add_argument("--password",     default="test1234",    help="Raw password")
    parser.add_argument("--name",         default="Test User",   help="Display name")
    parser.add_argument("--role",         default="staff",       choices=["manager", "staff"], help="User role")
    args = parser.parse_args()

    role = UserRole.MANAGER if args.role == "manager" else UserRole.STAFF
    seed_user(
        phone=args.phone,
        password=args.password,
        display_name=args.name,
        role=role,
    )
