import json
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.api.db import engine, init_db
from src.api.schemas import ChatRequest, Customer, UserCreate
from src.api.security import (create_token, get_current_user,
                              hash_password, verify_password)
from src.logger import get_logger
from src.models.explain import predict_and_explain

log = get_logger("finguard.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    log.info("FinGuard API started")
    yield


app = FastAPI(title="FinGuard AI", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    ms = (time.time() - start) * 1000
    log.info(f"{request.method} {request.url.path} -> {response.status_code} ({ms:.0f} ms)")
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception(f"Unhandled error on {request.url.path}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------- Auth ----------
@app.post("/auth/register", status_code=201)
def register(body: UserCreate):
    try:
        with engine.begin() as conn:
            conn.execute(
                text("INSERT INTO users (username, password_hash) VALUES (:u, :p)"),
                {"u": body.username, "p": hash_password(body.password)})
    except IntegrityError:
        raise HTTPException(status_code=409, detail="Username already exists")
    log.info(f"New user registered: {body.username}")
    return {"message": "User created"}


@app.post("/auth/login")
def login(form: OAuth2PasswordRequestForm = Depends()):
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT password_hash FROM users WHERE username = :u"),
            {"u": form.username}).fetchone()
    if not row or not verify_password(form.password, row[0]):
        log.warning(f"Failed login: {form.username}")
        raise HTTPException(status_code=401, detail="Wrong username or password")
    return {"access_token": create_token(form.username), "token_type": "bearer"}


# ---------- Prediction ----------
def _score_and_store(customer: Customer, user: str) -> dict:
    data = customer.model_dump()
    result = predict_and_explain(data)
    with engine.begin() as conn:
        conn.execute(
            text("""INSERT INTO predictions (username, input, decision, probability)
                    VALUES (:u, CAST(:i AS JSONB), :d, :p)"""),
            {"u": user, "i": json.dumps(data),
             "d": result["decision"], "p": result["default_probability"]})
    return result


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer, user: str = Depends(get_current_user)):
    return _score_and_store(customer, user)


@app.post("/advise")
def advise_endpoint(customer: Customer, user: str = Depends(get_current_user)):
    from src.advisor.advisor import advise   # lazy import: faster startup
    result = _score_and_store(customer, user)
    if result["decision"] == "APPROVED":
        return {**result, "advice": "Loan approved. No corrective steps needed."}
    try:
        return {**result, "advice": advise(result)}
    except Exception:
        log.exception("Advisor failed")
        raise HTTPException(status_code=502, detail="Advisor service unavailable")


@app.post("/chat")
def chat(body: ChatRequest, user: str = Depends(get_current_user)):
    from src.advisor.agent import run_agent
    try:
        answer = run_agent(body.question, body.customer.model_dump())
    except Exception:
        log.exception("Agent failed")
        raise HTTPException(status_code=502, detail="Agent service unavailable")
    return {"answer": answer}


@app.get("/history")
def history(user: str = Depends(get_current_user)):
    with engine.connect() as conn:
        rows = conn.execute(
            text("""SELECT decision, probability, created_at FROM predictions
                    WHERE username = :u ORDER BY created_at DESC LIMIT 20"""),
            {"u": user}).fetchall()
    return [{"decision": r[0], "probability": r[1],
             "created_at": r[2].isoformat()} for r in rows]