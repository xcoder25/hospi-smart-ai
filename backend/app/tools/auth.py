import logging
from typing import Annotated, Optional, List, Dict, Any

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError
from pydantic import BaseModel, Field

from app.core import security
from app.config import settings

logger = logging.getLogger(__name__)

# OAuth2PasswordBearer is a FastAPI utility that expects a JWT in the Authorization header
# (e.g., "Bearer eyJhbGciOi..."). It extracts the token string.
# The 'tokenUrl' parameter specifies where clients can obtain a token (e.g., login endpoint).
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")

# --- Pydantic Schemas for Authentication Context ---
# These schemas represent the data structure expected from decoded JWTs and
# the authenticated user object passed through dependencies.
# In a larger application, these would typically reside in `app/schemas/user.py`
# or `app/schemas/auth.py`. They are defined here for self-containment given the
# current project structure constraints.

class TokenData(BaseModel):
    """
    Schema representing the decoded payload of a JWT token,
    specifically focusing on claims relevant to user identification and authorization.
    """
    username: Optional[str] = Field(None, description="The subject (username) of the token.")
    user_id: Optional[str] = Field(None, description="Unique identifier for the user.")
    roles: List[str] = Field(default_factory=list, description="List of roles assigned to the user.")

class User(BaseModel):
    """
    A minimal Pydantic model representing an authenticated user within the application.
    This model is returned by authentication dependencies.
    """
    id: str = Field(..., description="Unique identifier for the user.")
    username: str = Field(..., description="The user's unique username.")
    is_active: bool = Field(True, description="Indicates if the user account is active.")
    roles: List[str] = Field(default_factory=list, description="List of roles assigned to the user.")

    # Pydantic V2 specific configuration for ORM compatibility.
    # If the user object is fetched from a SQLAlchemy model, this allows direct conversion.
    model_config = {
        "from_attributes": True
    }

# --- FastAPI Authentication Dependencies ---

async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> User:
    """
    FastAPI dependency to retrieve and validate the current authenticated user
    from the provided JWT token.

    This function decodes the token, extracts user information, and performs
    basic validation. In a real-world scenario with a database, it would
    also fetch the user from the database to ensure the user still exists
    and their status is current.

    Args:
        token: The JWT token string extracted from the Authorization header by `oauth2_scheme`.

    Returns:
        User: A Pydantic `User` model representing the authenticated user.

    Raises:
        HTTPException:
            - 401 UNAUTHORIZED: If the token is invalid, expired, malformed,
              or if crucial user information (like username) is missing from the payload.
            - 404 NOT FOUND (hypothetically): If a user is not found in the database
              after token validation (not implemented in this mock).
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload: Optional[Dict[str, Any]] = security.decode_access_token(token)
        if payload is None:
            logger.warning("Token decoding failed or token is expired/invalid.")
            raise credentials_exception

        username: Optional[str] = payload.get("sub")
        roles: List[str] = payload.get("roles", [])
        user_id: Optional[str] = payload.get("user_id")

        if username is None:
            logger.warning("Token payload missing 'sub' (username).")
            raise credentials_exception

        # In a complete application, you would typically fetch the user from your database here
        # using the username or user_id to confirm their existence and active status.
        # Example (conceptual, requires database models and service):
        # from app.services.user_service import user_service
        # db_user = await user_service.get_user_by_username(db_session, username)
        # if not db_user:
        #     raise credentials_exception
        # return User.model_validate(db_user) # Convert ORM model to Pydantic schema

        # For demonstration, we create a mock User based on the token payload.
        # Assume `is_active` is True unless explicitly handled otherwise in token or database.
        mock_user = User(
            id=user_id if user_id else username, # Use user_id if available, otherwise username
            username=username,
            is_active=True,  # This would come from DB in a real app.
            roles=roles
        )
        logger.debug(f"Authenticated user: {mock_user.username} with roles: {mock_user.roles}")
        return mock_user
    except JWTError as e:
        logger.warning(f"JWTError during token decoding: {e}", exc_info=True)
        raise credentials_exception
    except Exception as e:
        logger.error(f"Unexpected error during token processing: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal server error occurred during authentication."
        )


async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)]
) -> User:
    """
    FastAPI dependency to retrieve the current authenticated and *active* user.

    This builds upon `get_current_user` by adding a check for the user's `is_active` status.

    Args:
        current_user: The `User` object resolved by `get_current_user`.

    Returns:
        User: The active authenticated user.

    Raises:
        HTTPException:
            - 400 BAD REQUEST: If the user is found but is marked as inactive.
    """
    if not current_user.is_active:
        logger.warning(f"Inactive user '{current_user.username}' attempted to access protected resource.")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Inactive user")
    return current_user


async def get_current_active_admin(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> User:
    """
    FastAPI dependency to retrieve the current authenticated, active, and 'admin' user.

    This function verifies if the authenticated user has the "admin" role.

    Args:
        current_user: The `User` object resolved by `get_current_active_user`.

    Returns:
        User: The active admin user.

    Raises:
        HTTPException:
            - 403 FORBIDDEN: If the user does not have the 'admin' role.
    """
    if "admin" not in current_user.roles:
        logger.warning(f"User '{current_user.username}' (roles: {current_user.roles}) attempted admin access without 'admin' role.")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized: Admin privileges required")
    return current_user


async def get_current_active_doctor(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> User:
    """
    FastAPI dependency to retrieve the current authenticated, active, and 'doctor' user.

    This function verifies if the authenticated user has the "doctor" role.

    Args:
        current_user: The `User` object resolved by `get_current_active_user`.

    Returns:
        User: The active doctor user.

    Raises:
        HTTPException:
            - 403 FORBIDDEN: If the user does not have the 'doctor' role.
    """
    if "doctor" not in current_user.roles:
        logger.warning(f"User '{current_user.username}' (roles: {current_user.roles}) attempted doctor access without 'doctor' role.")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized: Doctor privileges required")
    return current_user

# Additional role-specific dependencies can be added here following the same pattern,
# e.g., `get_current_active_lab_agent`, `get_current_active_pharmacy_agent`, etc.
# These allow fine-grained access control to API endpoints.


if __name__ == "__main__":
    import asyncio
    import os
    from datetime import timedelta, datetime, UTC

    # Setup basic logging for the test
    from app.core import logging as core_logging
    core_logging.setup_logging()

    print("\n--- Auth Tools Module Test Start ---")

    # --- Mock Settings for Security Module ---
    # These settings are essential for the security module to generate and decode tokens.
    class MockSettings:
        SECRET_KEY: str = "super_secret_test_key_for_dev_only_do_not_use_in_prod"
        ALGORITHM: str = "HS256"
        ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
        LOG_LEVEL: str = "INFO"

    # Temporarily override the global settings objects used by `app.core.security`
    # and `app.config` for the duration of this test script.
    # In a real FastAPI app, `settings` objects are loaded once at startup.
    security.settings = MockSettings()
    settings.LOG_LEVEL = "INFO" # Ensure logging is active for this test file itself.

    # --- Test User Payloads ---
    test_user_payload_admin = {"sub": "admin_user", "user_id": "U001", "roles": ["admin", "doctor"]}
    test_user_payload_doctor = {"sub": "doc_user", "user_id": "U002", "roles": ["doctor"]}
    test_user_payload_patient = {"sub": "patient_user", "user_id": "U003", "roles": ["patient"]}
    
    # Payload for an "inactive" user (will be mocked as inactive by test utility)
    inactive_user_payload = {"sub": "inactive_user", "user_id": "U004", "roles": ["patient", "inactive"]}

    # --- Generate Tokens for Testing ---
    admin_token = security.create_access_token(test_user_payload_admin)
    doctor_token = security.create_access_token(test_user_payload_doctor)
    patient_token = security.create_access_token(test_user_payload_patient)
    inactive_token = security.create_access_token(inactive_user_payload)
    expired_token = security.create_access_token(test_user_payload_admin, expires_delta=timedelta(seconds=-1))
    invalid_signature_token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ0ZXN0dXNlciIsInJvbGVzIjpbImRvY3RvciIsImFkbWluIl0sImV4cCI6MTcxNTM0MzcwMH0.FAKE_SIGNATURE"
    malformed_token = "definitely.not.a.jwt"

    # --- Helper Function to Test Dependencies ---
    async def run_dependency_test(dependency_func, token: str, expected_fail: bool = False, description: str = "") -> Optional[User]:
        """
        Runs a test for a given FastAPI authentication dependency.
        This simulates how FastAPI resolves dependencies by directly calling the
        underlying `__wrapped__` function and manually passing resolved dependencies.
        """
        print(f"\n--- Test: {dependency_func.__name__} - {description} ---")
        try:
            # Simulate FastAPI resolving `token` for `get_current_user`
            if dependency_func.__name__ == "get_current_user":
                user_result = await dependency_func.__wrapped__(token=token)
            else:
                # For role-based and active user dependencies, they depend on `get_current_user`.
                # We first resolve `get_current_user` to get the `current_user` object.
                # For testing `get_current_active_user` with an inactive user, we specifically mock `is_active`.
                resolved_current_user: User

                if token == inactive_token and dependency_func.__name__ == "get_current_active_user":
                    # Special mock for inactive user for get_current_active_user test
                    payload = security.decode_access_token(token)
                    resolved_current_user = User(
                        id=payload.get("user_id", payload.get("sub")),
                        username=payload.get("sub"),
                        is_active=False, # Mock as inactive
                        roles=payload.get("roles", [])
                    )
                    print(f"  MOCK: Simulating inactive user for '{resolved_current_user.username}'.")
                else:
                    resolved_current_user = await get_current_user.__wrapped__(token=token)
                    if not resolved_current_user: # If get_current_user failed, no further test
                        if not expected_fail:
                            print(f"  ❌ Failed (Pre-req): get_current_user failed for '{token[:10]}...'.")
                        return None
                    if not resolved_current_user.is_active and dependency_func.__name__ != "get_current_active_user":
                         print(f"  WARN: Pre-req user is inactive, but testing non-active specific dependency: '{resolved_current_user.username}'.")


                # Now call the target dependency with the resolved `current_user`
                user_result = await dependency_func.__wrapped__(current_user=resolved_current_user)

            if expected_fail:
                print(f"  ❌ Failed: {dependency_func.__name__} for token '{token[:10]}...': Expected failure, but succeeded. User: {user_result.username}")
                return user_result
            else:
                print(f"  ✅ Success: {dependency_func.__name__} for token '{token[:10]}...': {user_result.username}, Roles: {user_result.roles}, Active: {user_result.is_active}")
                return user_result
        except HTTPException as e:
            if expected_fail:
                print(f"  ✅ Success: {dependency_func.__name__} for token '{token[:10]}...': Correctly raised HTTPException ({e.status_code} - {e.detail}) as expected.")
            else:
                print(f"  ❌ Failed: {dependency_func.__name__} for token '{token[:10]}...': Unexpected HTTPException ({e.status_code} - {e.detail}).")
            return None
        except Exception as e:
            print(f"  ❌ Error: {dependency_func.__name__} for token '{token[:10]}...': Unexpected error: {e}")
            return None

    # --- Execute Tests for each Dependency ---

    # Test `get_current_user`
    await run_dependency_test(get_current_user, admin_token, description="Valid admin token")
    await run_dependency_test(get_current_user, doctor_token, description="Valid doctor token")
    await run_dependency_test(get_current_user, patient_token, description="Valid patient token")
    await run_dependency_test(get_current_user, expired_token, expected_fail=True, description="Expired token")
    await run_dependency_test(get_current_user, invalid_signature_token, expected_fail=True, description="Token with invalid signature")
    await run_dependency_test(get_current_user, malformed_token, expected_fail=True, description="Malformed token")
    await run_dependency_test(get_current_user, inactive_token, description="Token for user that will be mocked as inactive")


    # Test `get_current_active_user`
    await run_dependency_test(get_current_active_user, admin_token, description="Valid and active user (admin)")
    await run_dependency_test(get_current_active_user, inactive_token, expected_fail=True, description="Inactive user (mocked)")
    await run_dependency_test(get_current_active_user, expired_token, expected_fail=True, description="Expired token (implicitly inactive)")


    # Test `get_current_active_admin`
    await run_dependency_test(get_current_active_admin, admin_token, description="User with 'admin' role")
    await run_dependency_test(get_current_active_admin, doctor_token, expected_fail=True, description="User without 'admin' role (doctor only)")
    await run_dependency_test(get_current_active_admin, patient_token, expected_fail=True, description="User without 'admin' role (patient only)")


    # Test `get_current_active_doctor`
    await run_dependency_test(get_current_active_doctor, admin_token, description="User with 'admin' and 'doctor' role")
    await run_dependency_test(get_current_active_doctor, doctor_token, description="User with 'doctor' role")
    await run_dependency_test(get_current_active_doctor, patient_token, expected_fail=True, description="User without 'doctor' role")


    print("\n--- Auth Tools Module Test End ---")
