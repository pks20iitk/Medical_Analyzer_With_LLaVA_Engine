"""
api_server.py
──────────────
Production FastAPI server for LLaVA inference.

Endpoints:
  POST /v1/analyze/image          — Single image analysis
  POST /v1/analyze/medical        — Medical image analysis (structured)
  POST /v1/analyze/batch          — Batch image analysis
  POST /v1/analyze/compare        — Compare two medical images
  POST /v1/stream/image           — Streaming token response (SSE)
  GET  /v1/health                 — Health check
  GET  /v1/metrics                — Engine metrics
  GET  /v1/models                 — Available models info

Auth:
  Bearer token via X-API-Key header (configurable via env var LLAVA_API_KEYS)

Rate Limiting:
  Simple in-memory per-IP sliding window (use Redis in production)

Usage:
  uvicorn src.api_server:app --host 0.0.0.0 --port 8000 --workers 1
  (Single worker: GPU is not shared safely across multiple processes)

Environment Variables:
  LLAVA_MODEL_ID      — HuggingFace model ID (default: llava-hf/llava-v1.6-mistral-7b-hf)
  LLAVA_QUANT_MODE    — "none" | "int8" | "int4" (default: int4)
  LLAVA_API_KEYS      — Comma-separated API keys (default: dev-key-123)
  LLAVA_MAX_TOKENS    — Max generation tokens (default: 512)
  LLAVA_ENABLE_MED    — "true" | "false" enable medical endpoints (default: true)
  LLAVA_LOG_LEVEL     — Logging level (default: INFO)
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Any, AsyncGenerator, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, validator

from .inference_engine import EngineConfig, LLaVAEngine, QuantMode
from .medical_analyzer import ImagingModality, MedicalImageAnalyzer
from .image_preprocessor import ImagePreprocessor, PreprocessConfig

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Config from Environment
# ──────────────────────────────────────────────────────────────────────────────

MODEL_ID      = os.getenv("LLAVA_MODEL_ID",   "llava-hf/llava-v1.6-mistral-7b-hf")
QUANT_MODE    = os.getenv("LLAVA_QUANT_MODE",  "int4")
API_KEYS      = set(os.getenv("LLAVA_API_KEYS", "dev-key-123").split(","))
MAX_TOKENS    = int(os.getenv("LLAVA_MAX_TOKENS", "512"))
ENABLE_MED    = os.getenv("LLAVA_ENABLE_MED", "true").lower() == "true"
LOG_LEVEL     = os.getenv("LLAVA_LOG_LEVEL", "INFO")
RATE_LIMIT    = int(os.getenv("LLAVA_RATE_LIMIT_RPM", "60"))  # requests per minute

logging.basicConfig(level=getattr(logging, LOG_LEVEL))


# ──────────────────────────────────────────────────────────────────────────────
# Global Engine Instances (initialised at startup)
# ──────────────────────────────────────────────────────────────────────────────

_engine: Optional[LLaVAEngine] = None
_medical: Optional[MedicalImageAnalyzer] = None
_preprocessor = ImagePreprocessor(PreprocessConfig())


# ──────────────────────────────────────────────────────────────────────────────
# Lifespan (startup / shutdown)
# ──────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup, release at shutdown."""
    global _engine, _medical
    logger.info("Starting LLaVA API server — loading model %s", MODEL_ID)

    quant = QuantMode(QUANT_MODE)
    config = EngineConfig(
        model_id=MODEL_ID,
        quant_mode=quant,
        max_new_tokens=MAX_TOKENS,
        log_level=LOG_LEVEL,
    )
    _engine = LLaVAEngine(config)
    _engine.warmup()

    if ENABLE_MED:
        _medical = MedicalImageAnalyzer(engine=_engine)
        logger.info("Medical analyzer initialised.")

    logger.info("Server ready.")
    yield

    # Cleanup
    logger.info("Shutting down LLaVA server.")
    _engine = None
    _medical = None


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="LLaVA Vision API",
    description=(
        "Production API for LLaVA multimodal inference. "
        "Supports image analysis, medical imaging, batch processing, and streaming."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────────────────────
# Rate Limiter (in-memory sliding window)
# ──────────────────────────────────────────────────────────────────────────────

_rate_windows: dict[str, deque] = defaultdict(lambda: deque())

def _check_rate_limit(client_ip: str) -> bool:
    """Return True if request is allowed, False if rate limited."""
    now = time.monotonic()
    window = _rate_windows[client_ip]
    cutoff = now - 60.0  # 1 minute window
    while window and window[0] < cutoff:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        return False
    window.append(now)
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Auth & Dependencies
# ──────────────────────────────────────────────────────────────────────────────

async def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> str:
    if not API_KEYS or "dev-key-123" in API_KEYS:
        return "dev"  # Auth disabled in dev mode
    if x_api_key not in API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Pass X-Api-Key header.",
        )
    return x_api_key


async def check_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: {RATE_LIMIT} requests/minute.",
        )


async def require_engine() -> LLaVAEngine:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialised.")
    return _engine


async def require_medical() -> MedicalImageAnalyzer:
    if not ENABLE_MED or _medical is None:
        raise HTTPException(status_code=404, detail="Medical endpoints are disabled.")
    return _medical


# ──────────────────────────────────────────────────────────────────────────────
# Request / Response Schemas
# ──────────────────────────────────────────────────────────────────────────────

class ImageSource(BaseModel):
    """Image provided as URL or base64 data URI."""
    url: Optional[str] = Field(None, description="HTTP/HTTPS image URL")
    base64: Optional[str] = Field(None, description="Base64-encoded image (with or without data URI prefix)")

    @validator("base64", pre=True, always=True)
    def validate_source(cls, v, values):
        if v is None and values.get("url") is None:
            raise ValueError("Either 'url' or 'base64' must be provided.")
        return v

    def to_pil(self):
        from PIL import Image
        import requests
        if self.url:
            resp = requests.get(self.url, timeout=10)
            resp.raise_for_status()
            return Image.open(BytesIO(resp.content)).convert("RGB")
        else:
            data = self.base64
            if data.startswith("data:"):
                import re
                match = re.match(r"data:image/[^;]+;base64,(.+)", data, re.DOTALL)
                data = match.group(1) if match else data
            return Image.open(BytesIO(base64.b64decode(data))).convert("RGB")


class AnalyzeImageRequest(BaseModel):
    image: ImageSource
    prompt: str = Field(..., min_length=1, max_length=2000)
    system_prompt: Optional[str] = Field(None, max_length=2000)
    json_mode: bool = False
    max_new_tokens: Optional[int] = Field(None, ge=1, le=2048)
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    do_sample: Optional[bool] = None


class AnalyzeMedicalRequest(BaseModel):
    image: ImageSource
    modality: ImagingModality = ImagingModality.GENERAL
    extra_prompt: Optional[str] = Field(None, max_length=1000)
    json_mode: bool = True


class CompareMedicalRequest(BaseModel):
    image_before: ImageSource
    image_after: ImageSource
    modality: ImagingModality = ImagingModality.GENERAL
    context: str = "pre-treatment vs post-treatment"


class BatchItem(BaseModel):
    image: ImageSource
    prompt: str = Field(..., min_length=1, max_length=2000)
    system_prompt: Optional[str] = None


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_items=1, max_items=16)


class InferenceResponse(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model_id: str
    cached: bool
    structured: Optional[dict] = None
    error: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Utility: request → extra_gen_kwargs
# ──────────────────────────────────────────────────────────────────────────────

def _build_gen_kwargs(req: AnalyzeImageRequest) -> dict:
    kwargs: dict[str, Any] = {}
    if req.max_new_tokens is not None:
        kwargs["max_new_tokens"] = req.max_new_tokens
    if req.temperature is not None:
        kwargs["temperature"] = req.temperature
    if req.do_sample is not None:
        kwargs["do_sample"] = req.do_sample
    return kwargs or None


# ──────────────────────────────────────────────────────────────────────────────
# Routes — General
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/v1/health", tags=["System"])
async def health_check():
    """Returns server health and model load status."""
    return {
        "status": "ok" if _engine is not None else "loading",
        "model_id": MODEL_ID,
        "quant_mode": QUANT_MODE,
        "medical_enabled": ENABLE_MED,
        "timestamp": time.time(),
    }


@app.get("/v1/metrics", tags=["System"])
async def get_metrics(
    _key: str = Depends(verify_api_key),
    engine: LLaVAEngine = Depends(require_engine),
):
    """Returns inference metrics: request counts, latency, cache stats."""
    return engine.get_metrics()


@app.get("/v1/models", tags=["System"])
async def list_models():
    """Returns information about available LLaVA model variants."""
    return {
        "current_model": MODEL_ID,
        "available_families": {
            "llava_15":    ["llava-hf/llava-1.5-7b-hf", "llava-hf/llava-1.5-13b-hf"],
            "llava_next":  ["llava-hf/llava-v1.6-mistral-7b-hf", "llava-hf/llava-v1.6-vicuna-13b-hf", "llava-hf/llava-v1.6-34b-hf"],
            "llava_video": ["llava-hf/LLaVA-NeXT-Video-7B-hf", "llava-hf/LLaVA-NeXT-Video-7B-DPO-hf"],
            "llava_ov":    ["llava-hf/llava-onevision-qwen2-7b-ov-hf", "llava-hf/llava-onevision-qwen2-72b-ov-hf"],
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
# Routes — Image Analysis
# ──────────────────────────────────────────────────────────────────────────────

@app.post(
    "/v1/analyze/image",
    response_model=InferenceResponse,
    tags=["Vision"],
    summary="Analyze a single image with a text prompt",
)
async def analyze_image(
    body: AnalyzeImageRequest,
    _key: str = Depends(verify_api_key),
    _rate: None = Depends(check_rate_limit),
    engine: LLaVAEngine = Depends(require_engine),
):
    """
    Send an image (URL or base64) and a text prompt.
    Returns the model's text response with token counts and latency.

    Set `json_mode=true` to receive a structured JSON response from the model.
    """
    try:
        pil_image = body.image.to_pil()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image load failed: {exc}")

    result = await engine.ainfer_image(
        image_path=pil_image,
        prompt=body.prompt,
        system_prompt=body.system_prompt,
        json_mode=body.json_mode,
    )

    if result.error:
        raise HTTPException(status_code=500, detail=result.error)

    return InferenceResponse(**result.to_dict())


@app.post(
    "/v1/analyze/upload",
    response_model=InferenceResponse,
    tags=["Vision"],
    summary="Analyze an uploaded image file",
)
async def analyze_upload(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WEBP, TIFF)"),
    prompt: str = Form(...),
    system_prompt: Optional[str] = Form(None),
    json_mode: bool = Form(False),
    _key: str = Depends(verify_api_key),
    _rate: None = Depends(check_rate_limit),
    engine: LLaVAEngine = Depends(require_engine),
):
    """
    Upload an image file directly (multipart/form-data).
    Useful when you have local files rather than URLs.
    """
    from PIL import Image
    content = await file.read()
    try:
        pil_image = Image.open(BytesIO(content)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot open uploaded image: {exc}")

    result = await engine.ainfer_image(
        image_path=pil_image,
        prompt=prompt,
        system_prompt=system_prompt,
        json_mode=json_mode,
    )

    if result.error:
        raise HTTPException(status_code=500, detail=result.error)

    return InferenceResponse(**result.to_dict())


# ──────────────────────────────────────────────────────────────────────────────
# Routes — Batch
# ──────────────────────────────────────────────────────────────────────────────

@app.post(
    "/v1/analyze/batch",
    response_model=list[InferenceResponse],
    tags=["Vision"],
    summary="Analyze multiple images in one request",
)
async def analyze_batch(
    body: BatchRequest,
    _key: str = Depends(verify_api_key),
    _rate: None = Depends(check_rate_limit),
    engine: LLaVAEngine = Depends(require_engine),
):
    """
    Submit up to 16 image+prompt pairs for batched inference.
    All images are processed together for higher GPU throughput.
    Results are returned in the same order as the input.
    """
    items: list[dict] = []
    for item in body.items:
        try:
            pil_image = item.image.to_pil()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Image load failed: {exc}")
        items.append({
            "image": pil_image,
            "prompt": item.prompt,
            "system_prompt": item.system_prompt,
        })

    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(None, lambda: engine.infer_batch(items))
    return [InferenceResponse(**r.to_dict()) for r in results]


# ──────────────────────────────────────────────────────────────────────────────
# Routes — Streaming
# ──────────────────────────────────────────────────────────────────────────────

@app.post(
    "/v1/stream/image",
    tags=["Vision"],
    summary="Stream token-by-token response (Server-Sent Events)",
    response_class=StreamingResponse,
)
async def stream_image(
    body: AnalyzeImageRequest,
    _key: str = Depends(verify_api_key),
    _rate: None = Depends(check_rate_limit),
    engine: LLaVAEngine = Depends(require_engine),
):
    """
    Streaming endpoint — tokens are sent as Server-Sent Events (SSE).
    Useful for chat UIs that need live token display.

    Client receives: `data: <token>\\n\\n`  on each token.
    Ends with:       `data: [DONE]\\n\\n`
    """
    try:
        pil_image = body.image.to_pil()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image load failed: {exc}")

    async def event_generator() -> AsyncGenerator[str, None]:
        async for chunk in engine.ainfer_stream(
            image_path=pil_image,
            prompt=body.prompt,
            system_prompt=body.system_prompt,
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# Routes — Medical
# ──────────────────────────────────────────────────────────────────────────────

@app.post(
    "/v1/analyze/medical",
    tags=["Medical"],
    summary="Analyze a medical image with domain-specific prompting",
)
async def analyze_medical(
    body: AnalyzeMedicalRequest,
    _key: str = Depends(verify_api_key),
    _rate: None = Depends(check_rate_limit),
    medical: MedicalImageAnalyzer = Depends(require_medical),
):
    """
    Medical image analysis with radiology-grade system prompts.
    Returns structured findings, impression, urgency, and red flags.

    ⚠️ FOR RESEARCH USE ONLY — not a clinical diagnostic tool.

    Supported modalities:
      chest_xray | ct_scan | mri | pathology | ophthalmology | dermatology | dental_xray | general
    """
    try:
        pil_image = body.image.to_pil()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image load failed: {exc}")

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: medical.analyze(
            image_path=pil_image,
            modality=body.modality,
            extra_prompt=body.extra_prompt,
            json_mode=body.json_mode,
        ),
    )

    if result.error:
        raise HTTPException(status_code=500, detail=result.error)

    return result.to_dict()


@app.post(
    "/v1/analyze/compare",
    tags=["Medical"],
    summary="Compare two medical images (before/after)",
)
async def compare_medical(
    body: CompareMedicalRequest,
    _key: str = Depends(verify_api_key),
    _rate: None = Depends(check_rate_limit),
    medical: MedicalImageAnalyzer = Depends(require_medical),
):
    """
    Submit two images for comparative analysis.
    Useful for tracking disease progression or treatment response.

    ⚠️ FOR RESEARCH USE ONLY.
    """
    try:
        img_before = body.image_before.to_pil()
        img_after  = body.image_after.to_pil()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image load failed: {exc}")

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: medical.compare(
            image_before=img_before,
            image_after=img_after,
            modality=body.modality,
            context=body.context,
        ),
    )

    if result.error:
        raise HTTPException(status_code=500, detail=result.error)

    return result.to_dict()


@app.post(
    "/v1/analyze/medical/report",
    tags=["Medical"],
    summary="Get formatted text report for a medical image",
)
async def medical_text_report(
    body: AnalyzeMedicalRequest,
    _key: str = Depends(verify_api_key),
    _rate: None = Depends(check_rate_limit),
    medical: MedicalImageAnalyzer = Depends(require_medical),
):
    """Returns a plain-text formatted radiology-style report."""
    try:
        pil_image = body.image.to_pil()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image load failed: {exc}")

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: medical.analyze(
            image_path=pil_image,
            modality=body.modality,
            extra_prompt=body.extra_prompt,
            json_mode=body.json_mode,
        ),
    )

    report_text = MedicalImageAnalyzer.format_report(result)
    return {"report": report_text, "urgency": result.urgency.value}


# ──────────────────────────────────────────────────────────────────────────────
# Exception Handlers
# ──────────────────────────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )
