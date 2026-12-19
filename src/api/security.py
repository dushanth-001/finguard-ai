import os
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer

load_dotenv()
SECRET = os.getenv("JWT_SECRET")
if not SECRET:
  raise RuntimeError("JWT_SECRET missing in .env")

ALGO = "HS256"
EXPIRE_MIN = 60
oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/login")


def hash_password(password: str) -> str:
  return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
  return bcrypt.checkpw(password.encode(), hashed.encode())


def create_token(username: str) -> str:
  payload = {
      "sub": username,
      "exp": datetime.now(timezone.utc) + timedelta(minutes=EXPIRE_MIN),
  }
  return jwt.encode(payload, SECRET, algorithm=ALGO)


def get_current_user(token: str = Depends(oauth2)) -> str:
  try:
    return jwt.decode(token, SECRET, algorithms=[ALGO])["sub"]
  except jwt.PyJWTError:
    raise HTTPException(status_code=401, detail="Invalid or expired token")