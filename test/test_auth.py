"""
test/test_auth.py
Integration tests for auth endpoints:
  POST /auth/login
  GET  /auth/me

Requires the server running at http://localhost:8000.

Run:
    pytest test/test_auth.py -v
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

BASE_URL = "http://localhost:8000"

# ── Dedicated test accounts (without real data) ────────────────────────
_MANAGER = {
    "phone": "0999900001",
    "password": "Test@Manager1",
    "name": "Test Manager",
    "role": "manager",
}
_STAFF = {
    "phone": "0999900002",
    "password": "Test@Staff1",
    "name": "Test Staff",
    "role": "staff",
}
_INACTIVE = {
    "phone": "0999900003",
    "password": "Test@Inactive1",
    "name": "Inactive User",
    "role": "staff",
}


# ── Session fixtures ──────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def client():
    return httpx.Client(base_url=BASE_URL, timeout=30)


@pytest.fixture(scope="session", autouse=True)
def seed_test_users():
    """
    Tạo các user test trước khi chạy suite, xóa sạch sau khi xong.
    Dùng sync engine để tránh phụ thuộc vào event loop đang chạy.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.services.auth.utils import get_password_hash
    from core.config import get_settings
    from core.database import User, UserRole, init_db

    settings = get_settings()
    init_db(db_path=settings.sqlite_url, sync_url=settings.sqlite_sync_url)
    engine = create_engine(settings.sqlite_sync_url)

    all_phones = [_MANAGER["phone"], _STAFF["phone"], _INACTIVE["phone"]]

    def _role(r: str) -> UserRole:
        return UserRole.MANAGER if r == "manager" else UserRole.STAFF

    with Session(engine) as s:
        # Xóa user cũ nếu còn sót từ run trước
        for phone in all_phones:
            u = s.query(User).filter(User.phone == phone).first()
            if u:
                s.delete(u)
        s.commit()

        for spec, active in [(_MANAGER, True), (_STAFF, True), (_INACTIVE, False)]:
            s.add(
                User(
                    phone=spec["phone"],
                    password_hash=get_password_hash(spec["password"]),
                    display_name=spec["name"],
                    role=_role(spec["role"]),
                    is_active=active,
                )
            )
        s.commit()

    yield  # ← tests run here

    # Teardown
    with Session(engine) as s:
        for phone in all_phones:
            u = s.query(User).filter(User.phone == phone).first()
            if u:
                s.delete(u)
        s.commit()


@pytest.fixture(scope="session")
def manager_token(client) -> str:
    resp = client.post(
        "/auth/login",
        json={"phone": _MANAGER["phone"], "password": _MANAGER["password"]},
    )
    assert resp.status_code == 200, f"Fixture login failed: {resp.text}"
    return resp.json()["access_token"]


@pytest.fixture(scope="session")
def staff_token(client) -> str:
    resp = client.post(
        "/auth/login", json={"phone": _STAFF["phone"], "password": _STAFF["password"]}
    )
    assert resp.status_code == 200, f"Fixture login failed: {resp.text}"
    return resp.json()["access_token"]


# ── POST /auth/login ──────────────────────────────────────────────────────────


class TestLogin:
    """Happy paths + edge cases cho POST /auth/login."""

    # ── Happy paths ───────────────────────────────────────────────────────────

    def test_manager_login_returns_200_and_token(self, client):
        resp = client.post(
            "/auth/login",
            json={"phone": _MANAGER["phone"], "password": _MANAGER["password"]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

    def test_login_user_info_fields(self, client):
        resp = client.post(
            "/auth/login",
            json={"phone": _MANAGER["phone"], "password": _MANAGER["password"]},
        )
        info = resp.json()["user_info"]
        assert info["phone"] == _MANAGER["phone"]
        assert info["role"] == "manager"
        assert info["is_active"] is True
        assert isinstance(info["id"], int)
        assert "display_name" in info

    def test_staff_login_returns_staff_role(self, client):
        resp = client.post(
            "/auth/login",
            json={"phone": _STAFF["phone"], "password": _STAFF["password"]},
        )
        assert resp.status_code == 200
        assert resp.json()["user_info"]["role"] == "staff"

    def test_token_is_valid_jwt_structure(self, client):
        """JWT phải có đúng 3 phần header.payload.signature."""
        resp = client.post(
            "/auth/login",
            json={"phone": _MANAGER["phone"], "password": _MANAGER["password"]},
        )
        token = resp.json()["access_token"]
        assert len(token.split(".")) == 3

    def test_token_payload_contains_sub_and_role(self, client):
        resp = client.post(
            "/auth/login",
            json={"phone": _MANAGER["phone"], "password": _MANAGER["password"]},
        )
        token = resp.json()["access_token"]
        raw = token.split(".")[1]
        raw += "=" * (4 - len(raw) % 4)
        payload = json.loads(base64.b64decode(raw))
        assert payload["sub"] == _MANAGER["phone"]
        assert payload["role"] == "manager"
        assert "exp" in payload

    # ── Auth failures ─────────────────────────────────────────────────────────

    def test_wrong_password_returns_401(self, client):
        resp = client.post(
            "/auth/login",
            json={"phone": _MANAGER["phone"], "password": "wrong_password"},
        )
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Incorrect credentials"

    def test_nonexistent_phone_returns_401(self, client):
        resp = client.post(
            "/auth/login", json={"phone": "0000000000", "password": "any"}
        )
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Incorrect credentials"

    def test_inactive_user_returns_403(self, client):
        resp = client.post(
            "/auth/login",
            json={"phone": _INACTIVE["phone"], "password": _INACTIVE["password"]},
        )
        assert resp.status_code == 403
        assert resp.json()["detail"] == "User is not active"

    def test_wrong_password_does_not_leak_user_existence(self, client):
        """Cả phone không tồn tại lẫn sai mật khẩu đều phải trả cùng detail."""
        resp_wrong_pw = client.post(
            "/auth/login", json={"phone": _MANAGER["phone"], "password": "x"}
        )
        resp_no_user = client.post(
            "/auth/login", json={"phone": "0000000001", "password": "x"}
        )
        assert resp_wrong_pw.json()["detail"] == resp_no_user.json()["detail"]

    # ── Validation / malformed input ──────────────────────────────────────────

    def test_missing_phone_field_returns_422(self, client):
        resp = client.post("/auth/login", json={"password": "test1234"})
        assert resp.status_code == 422

    def test_missing_password_field_returns_422(self, client):
        resp = client.post("/auth/login", json={"phone": _MANAGER["phone"]})
        assert resp.status_code == 422

    def test_empty_body_returns_422(self, client):
        resp = client.post("/auth/login", json={})
        assert resp.status_code == 422

    def test_empty_phone_returns_401(self, client):
        """Chuỗi rỗng pass Pydantic nhưng phải fail auth."""
        resp = client.post("/auth/login", json={"phone": "", "password": "test1234"})
        assert resp.status_code == 401

    def test_empty_password_returns_401(self, client):
        resp = client.post(
            "/auth/login", json={"phone": _MANAGER["phone"], "password": ""}
        )
        assert resp.status_code == 401

    def test_non_json_body_returns_422(self, client):
        resp = client.post(
            "/auth/login",
            content="not-json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422

    def test_sql_injection_in_phone_returns_401(self, client):
        """SQL injection phải bị từ chối, không được gây lỗi 500."""
        resp = client.post(
            "/auth/login", json={"phone": "' OR '1'='1", "password": "x"}
        )
        assert resp.status_code in (401, 422)

    def test_very_long_phone_does_not_crash(self, client):
        resp = client.post("/auth/login", json={"phone": "0" * 500, "password": "x"})
        assert resp.status_code in (401, 422)

    def test_unicode_password_does_not_crash(self, client):
        resp = client.post(
            "/auth/login",
            json={"phone": _MANAGER["phone"], "password": "密码🔑パスワード"},
        )
        assert resp.status_code == 401  # wrong password, but no 500


# ── GET /auth/me ──────────────────────────────────────────────────────────────


class TestGetMe:
    """Happy paths + edge cases cho GET /auth/me."""

    # ── Happy paths ───────────────────────────────────────────────────────────

    def test_manager_me_returns_200(self, client, manager_token):
        resp = client.get(
            "/auth/me", headers={"Authorization": f"Bearer {manager_token}"}
        )
        assert resp.status_code == 200

    def test_manager_me_response_fields(self, client, manager_token):
        data = client.get(
            "/auth/me", headers={"Authorization": f"Bearer {manager_token}"}
        ).json()
        assert data["phone"] == _MANAGER["phone"]
        assert data["role"] == "manager"
        assert data["is_active"] is True
        assert "id" in data
        assert "display_name" in data

    def test_staff_me_returns_correct_role(self, client, staff_token):
        data = client.get(
            "/auth/me", headers={"Authorization": f"Bearer {staff_token}"}
        ).json()
        assert data["role"] == "staff"
        assert data["phone"] == _STAFF["phone"]

    # ── Auth failures ─────────────────────────────────────────────────────────

    def test_no_token_returns_401(self, client):
        resp = client.get("/auth/me")
        assert resp.status_code == 401

    def test_invalid_token_returns_401(self, client):
        resp = client.get(
            "/auth/me", headers={"Authorization": "Bearer invalid.token.here"}
        )
        assert resp.status_code == 401

    def test_malformed_bearer_header_returns_401(self, client):
        """Thiếu prefix 'Bearer ' phải bị từ chối."""
        resp = client.get("/auth/me", headers={"Authorization": "just_a_token"})
        assert resp.status_code == 401

    def test_empty_bearer_returns_401(self, client):
        resp = client.get("/auth/me", headers={"Authorization": "Bearer a"})
        assert resp.status_code == 401

    def test_tampered_token_returns_401(self, client, manager_token):
        """Token bị sửa phần signature phải bị từ chối."""
        parts = manager_token.split(".")
        tampered = parts[0] + "." + parts[1] + ".invalidsignature"
        resp = client.get("/auth/me", headers={"Authorization": f"Bearer {tampered}"})
        assert resp.status_code == 401

    def test_two_calls_with_same_token_both_succeed(self, client, manager_token):
        """Token không bị invalidated sau lần dùng đầu."""
        headers = {"Authorization": f"Bearer {manager_token}"}
        assert client.get("/auth/me", headers=headers).status_code == 200
        assert client.get("/auth/me", headers=headers).status_code == 200
