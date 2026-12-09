"""Optional local FastAPI interface for the fitted assignment pipeline."""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from predict import EMPTY, InputError, load_pipeline, predict_row, validate_features


@asynccontextmanager
async def lifespan(app):
    app.state.pipeline = load_pipeline()
    yield


app = FastAPI(title="Breast tissue classification", version="1.0",
              description="Educational predictions for the sklearn Wisconsin dataset.", lifespan=lifespan)


@app.exception_handler(InputError)
async def invalid_input(request, exc):
    return JSONResponse(status_code=400, content={"error": str(exc)})


@app.exception_handler(RequestValidationError)
async def invalid_body(request, exc):
    missing = any(error["type"] == "missing" for error in exc.errors())
    message = EMPTY if missing else "Invalid JSON. Provide an object with a features array."
    return JSONResponse(status_code=400, content={"error": message})


@app.post("/predict", responses={400: {"description": "Invalid prediction input"}})
def predict(request: Request, payload: Annotated[object, Body(description="JSON object with 30 ordered numeric features")]):
    numbers = validate_features(payload)
    return predict_row(request.app.state.pipeline, numbers)
