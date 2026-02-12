import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers.health import router as health_router
from app.routers.predict import router as predict_router
from app.routers.recommend import router as recommend_router



app = FastAPI(title="EAF Backend")


def _normalize_origin(origin: str) -> str:
    trimmed = origin.strip()
    if not trimmed:
        return ""
    if trimmed == "*":
        return "*"
    with_protocol = trimmed if "://" in trimmed else f"http://{trimmed}"
    return with_protocol.rstrip("/")


origins_env = os.getenv("FRONTEND_ORIGINS", "")
allow_origins = [_normalize_origin(o) for o in origins_env.split(",")]
allow_origins = [o for o in allow_origins if o] or ["*"]
if "*" in allow_origins:
    allow_origins = ["*"]
allow_credentials = False if allow_origins == ["*"] else True

@app.get("/")
def root():
    return {"status": "ok", "message": "EAF Backend running"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(predict_router)
app.include_router(recommend_router)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port)
