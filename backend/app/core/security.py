"""
This module provides utilities for security-related tasks, including password hashing
and verification, as well as JSON Web Token (JWT) creation, verification, and decoding.

It uses passlib for secure password management and python-jose for JWT handling.
Configuration values like the JWT secret key, algorithm, and token expiration
are sourced from the application's settings.
"""

from datetime import datetime, timedelta, UTC
from typing import Optional, Dict, Any

from jose import jwt, JWTError
from passlib.context import CryptContext

from app.core.settings import settings

# Initialize CryptContext for password hashing using bcrypt algorithm
# The schemes list specifies the preferred hashing algorithms.
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# JWT configuration
# ALGORITHM and SECRET_KEY are loaded from application settings for security.
ALGORITHM = settings.ALGORITHM
SECRET_KEY = settings.SECRET_KEY
ACCESS_TOKEN_EXPIRE_MINUTES = settings.ACCESS_TOKEN_EXPIRE_MINUTES


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verifies a plain-text password against a hashed password.

    Args:
        plain_password: The password provided by the user (not hashed).
        hashed_password: The securely hashed password stored in the database.

    Returns:
        True if the plain password matches the hashed password, False otherwise.
    """
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """
    Hashes a plain-text password using the configured hashing scheme.

    Args:
        password: The plain-text password to hash.

    Returns:
        The securely hashed password string.
    """
    return pwd_context.hash(password)


def create_access_token(data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
    """
    Creates a new JWT access token.

    The token payload includes the 'sub' (subject) which typically identifies the user,
    and an 'exp' (expiration time) claim.

    Args:
        data: A dictionary containing the claims to encode into the token.
              It's recommended to include at least a 'sub' claim.
        expires_delta: An optional timedelta object specifying how long the
                       token should be valid from now. If None, it defaults
                       to ACCESS_TOKEN_EXPIRE_MINUTES from settings.

    Returns:
        The encoded JWT string.
    """
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(UTC) + expires_delta
    else:
        expire = datetime.now(UTC) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Decodes and validates a JWT access token.

    Verifies the token's signature, checks for expiration, and returns the payload.

    Args:
        token: The JWT string to decode.

    Returns:
        A dictionary containing the token's payload if valid, otherwise None.
    """
    try:
        # Decode the token, verifying the signature and expiration
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        # This exception catches various JWT issues, including invalid signature,
        # expired token, incorrect algorithm, etc.
        return None
    except Exception:
        # Catch any other unexpected errors during token decoding
        return None


# Example usage (for internal testing/understanding, not part of actual app flow)
if __name__ == "__main__":
    print("--- Security Module Test ---")

    # Test password hashing
    plain_pass = "mysecretpassword"
    hashed_pass = get_password_hash(plain_pass)
    print(f"Plain password: '{plain_pass}'")
    print(f"Hashed password: '{hashed_pass}'")

    # Test password verification
    is_valid = verify_password(plain_pass, hashed_pass)
    print(f"Verification of correct password: {is_valid}")
    is_invalid = verify_password("wrongpassword", hashed_pass)
    print(f"Verification of incorrect password: {is_invalid}")

    # Test JWT creation and decoding
    user_data = {"sub": "testuser", "roles": ["doctor", "admin"]}
    token = create_access_token(user_data)
    print(f"\nGenerated JWT: {token}")

    decoded_payload = decode_access_token(token)
    print(f"Decoded payload: {decoded_payload}")
    assert decoded_payload is not None
    assert decoded_payload["sub"] == "testuser"
    assert "exp" in decoded_payload

    # Test expired token (simulated)
    # Create a token that expires very quickly
    expired_token = create_access_token(user_data, expires_delta=timedelta(seconds=-1))
    print(f"\nSimulated expired JWT: {expired_token}")
    decoded_expired_payload = decode_access_token(expired_token)
    print(f"Decoded expired payload: {decoded_expired_payload}")
    assert decoded_expired_payload is None

    # Test malformed token
    malformed_token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ.invalid_signature"
    print(f"\nMalformed JWT: {malformed_token}")
    decoded_malformed_payload = decode_access_token(malformed_token)
    print(f"Decoded malformed payload: {decoded_malformed_payload}")
    assert decoded_malformed_payload is None

    print("\n--- Security Module Test Complete ---")
