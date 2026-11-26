"""Authentication routes: single-email registration, 40s Email-OTP login/resend, 5-day JWT & revocation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import APIError, build_user_profile, get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.redis_client import redis_manager
from app.core.security import (
    create_access_token,
    generate_otp,
    hash_otp,
    normalize_email,
    verify_otp_hash,
)
from app.models.tables import User
from app.schemas.auth import (
    MessageResponse,
    OTPRequest,
    OTPRequestResponse,
    OTPVerifyRequest,
    RegisterRequest,
    RegisterResponse,
    TokenResponse,
    UserProfile,
)
from app.services.email_service import EmailDeliveryUnavailableError, send_otp_email
from app.services.localization import get_localized_message

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@router.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: RegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> RegisterResponse:
    """Register a new Lite account enforcing strictly 1 email = 1 account."""
    email = normalize_email(str(payload.email))

    existing = await db.execute(select(User.id).where(User.email == email))
    if existing.scalar_one_or_none() is not None:
        raise APIError(
            status_code=status.HTTP_409_CONFLICT,
            detail="This email address is already registered. Please log in instead.",
            code="EMAIL_ALREADY_REGISTERED",
        )

    user = User(
        email=email,
        username=payload.username.strip(),
        country=payload.country.strip(),
        gender=payload.gender.strip(),
        plan_tier="lite",
        output_language="en",
        voice_mode="tap",
        speaker_enabled=True,
        token_version=1,
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise APIError(
            status_code=status.HTTP_409_CONFLICT,
            detail="This email address is already registered. Please log in instead.",
            code="EMAIL_ALREADY_REGISTERED",
        )

    return RegisterResponse(
        message="Registration successful. Please log in with your email.",
        email=email,
    )


@router.post("/login/request-otp", response_model=OTPRequestResponse)
async def request_login_otp(
    payload: OTPRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> OTPRequestResponse:
    """Issue a 6-digit 40-second Email-OTP (works for initial login and resend; max 3 req / 15 min)."""
    settings = get_settings()
    email = normalize_email(str(payload.email))
    client_ip = _client_ip(request)

    res = await db.execute(select(User).where(User.email == email))
    user = res.scalar_one_or_none()
    if user is None:
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No account found with this email. Please register first.",
            code="USER_NOT_FOUND",
        )

    # Rate limit: max 3 OTP requests / 15 minutes per email and per IP
    email_allowed, _ = await redis_manager.check_and_increment_rate_limit(
        f"rl:otp:email:{email}", limit=3, window_seconds=900
    )
    ip_allowed, _ = await redis_manager.check_and_increment_rate_limit(
        f"rl:otp:ip:{client_ip}", limit=15, window_seconds=900
    )
    if not email_allowed or not ip_allowed:
        raise APIError(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many OTP requests. Please wait 15 minutes before trying again.",
            code="OTP_RATE_LIMITED",
            headers={"Retry-After": "900"},
        )

    otp_code = generate_otp()
    otp_digest = hash_otp(email, otp_code)

    try:
        dev_otp = await send_otp_email(email, otp_code)
    except EmailDeliveryUnavailableError:
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=get_localized_message("email_delivery_unavailable", user.output_language),
            code="EMAIL_DELIVERY_UNAVAILABLE",
        )

    # Start the 40-second OTP validity window AFTER Brevo accepts delivery so email latency never steals user time
    await redis_manager.store_otp(email, otp_digest, settings.OTP_EXPIRE_SECONDS)

    return OTPRequestResponse(
        message="OTP sent",
        expires_in_seconds=settings.OTP_EXPIRE_SECONDS,
        dev_otp=dev_otp,
    )


@router.post("/login/verify-otp", response_model=TokenResponse)
async def verify_login_otp(
    payload: OTPVerifyRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Verify 40s OTP (max 5 wrong attempts) and issue a 5-day revocable JWT."""
    settings = get_settings()
    email = normalize_email(str(payload.email))

    res = await db.execute(select(User).where(User.email == email))
    user = res.scalar_one_or_none()
    if user is None:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="OTP is expired or invalid.",
            code="OTP_EXPIRED_OR_INVALID",
        )

    record = await redis_manager.get_otp_record(email)
    if not record:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="OTP is expired or invalid. Please request a new code.",
            code="OTP_EXPIRED_OR_INVALID",
        )

    if not verify_otp_hash(email, payload.otp, str(record.get("hash", ""))):
        attempts = await redis_manager.increment_otp_attempts(email)
        if attempts >= 5:
            raise APIError(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Maximum OTP attempts exceeded. Please request a new verification code.",
                code="OTP_MAX_ATTEMPTS",
            )
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid OTP code. Please check the 6-digit code and try again.",
            code="OTP_EXPIRED_OR_INVALID",
        )

    await redis_manager.clear_otp(email)
    access_token = create_access_token(str(user.id), user.token_version)
    profile = await build_user_profile(user)

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in_days=settings.JWT_EXPIRE_DAYS,
        user=profile,
    )


@router.get("/me", response_model=UserProfile)
async def get_me(current_user: User = Depends(get_current_user)) -> UserProfile:
    """Return the authenticated user's profile, tier, preferences, quota, and retention policy."""
    return await build_user_profile(current_user)


@router.post("/logout", response_model=MessageResponse)
async def logout(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    """Increment `token_version` to immediately revoke all active JWTs for this user."""
    current_user.token_version += 1
    await db.commit()
    return MessageResponse(message="Logged out")
