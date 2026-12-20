from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi import HTTPException

from src.api.security import (ALGO, SECRET, create_token, get_current_user,
                              hash_password, verify_password)


def test_password_hash_roundtrip():
    h = hash_password("secret123")
    assert h != "secret123"
    assert verify_password("secret123", h)
    assert not verify_password("wrong", h)


def test_token_roundtrip():
    assert get_current_user(create_token("alice")) == "alice"


def test_tampered_token_rejected():
    header, payload, sig = create_token("alice").split(".")
    payload = ("A" if payload[0] != "A" else "B") + payload[1:]
    with pytest.raises(HTTPException) as e:
        get_current_user(".".join([header, payload, sig]))
    assert e.value.status_code == 401


def test_expired_token_rejected():
    expired = jwt.encode(
        {"sub": "alice", "exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
        SECRET, algorithm=ALGO)
    with pytest.raises(HTTPException) as e:
        get_current_user(expired)
    assert e.value.status_code == 401