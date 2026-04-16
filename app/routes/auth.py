import asyncio

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from datetime import timedelta

from core.database import get_session, User
from core.config import get_settings
from app.services.auth.utils import verify_password, create_access_token
from app.services.auth.dependencies import get_current_user

router = APIRouter(prefix="/auth", tags=["Authentication"])


class UserInfoResponse(BaseModel):
    id: int
    phone: str
    display_name: str | None
    role: str
    is_active: bool


class LoginRequest(BaseModel):
    phone: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str
    user_info: UserInfoResponse


@router.post("/login", response_model=LoginResponse)
async def login(
    body: LoginRequest,
    db: AsyncSession = Depends(get_session),
):
    """Login by phone + password, return JWT access token."""
    stmt = select(User).where(User.phone == body.phone)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()


    password_ok = user is not None and await asyncio.to_thread(
        verify_password, body.password, user.password_hash
    )
    if not user or not password_ok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="User is not active"
        )

    settings = get_settings()
    access_token = create_access_token(
        data={"sub": user.phone, "role": user.role.value},
        expires_delta=timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user_info": {
            "id": user.id,
            "phone": user.phone,
            "display_name": user.display_name,
            "role": user.role.value,
            "is_active": user.is_active,
        },
    }


@router.get("/me", response_model=UserInfoResponse)
async def get_me(current_user: User = Depends(get_current_user)):
    """Return the information of the currently logged in user (requires a valid Bearer token)."""
    return UserInfoResponse(
        id=current_user.id,
        phone=current_user.phone,
        display_name=current_user.display_name,
        role=current_user.role.value,
        is_active=current_user.is_active,
    )
