from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

router = APIRouter(prefix="/health", tags=["health"])

class HealthResponse(BaseModel):
    status: str
    model_config = ConfigDict(
        json_schema_extra={"example": {"status": "ok"}}
    )

@router.get("/", response_model=HealthResponse)
def health() -> HealthResponse:
    return {"status": "ok"}
