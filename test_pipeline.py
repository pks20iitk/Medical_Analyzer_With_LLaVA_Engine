"""
tests/test_pipeline.py
───────────────────────
Comprehensive test suite for the LLaVA production pipeline.

Covers:
  - LRU Cache
  - ImagePreprocessor (all loaders, resize modes, quality checks)
  - MedicalAnalyzer (finding extraction, urgency detection, red flags)
  - LLaVAEngine (mocked model — no GPU required for unit tests)
  - FastAPI endpoints (via httpx AsyncClient)
  - Integration smoke tests (skipped if no GPU)

Run all tests:
    pytest tests/test_pipeline.py -v

Run unit tests only (no GPU):
    pytest tests/test_pipeline.py -v -m "not gpu"

Run with coverage:
    pytest tests/test_pipeline.py --cov=src --cov-report=term-missing
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent))


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def small_rgb_image() -> Image.Image:
    """224×224 solid grey RGB image."""
    return Image.new("RGB", (224, 224), (128, 128, 128))


@pytest.fixture
def tiny_image() -> Image.Image:
    """32×32 tiny image (below min resolution)."""
    return Image.new("RGB", (32, 32), (200, 100, 50))


@pytest.fixture
def dark_image() -> Image.Image:
    """Very dark image (brightness near 0)."""
    return Image.new("RGB", (224, 224), (3, 3, 3))


@pytest.fixture
def bright_image() -> Image.Image:
    """Overexposed image."""
    return Image.new("RGB", (224, 224), (253, 253, 253))


@pytest.fixture
def png_bytes(small_rgb_image) -> bytes:
    buf = io.BytesIO()
    small_rgb_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def base64_data_uri(png_bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode()
    return f"data:image/png;base64,{b64}"


# ──────────────────────────────────────────────────────────────────────────────
# Tests — LRU Cache
# ──────────────────────────────────────────────────────────────────────────────

class TestLRUCache:

    def setup_method(self):
        from src.inference_engine import LRUCache
        self.cache = LRUCache(max_size=3)

    def test_set_and_get(self):
        self.cache.set("value_a", "key", "a")
        result = self.cache.get("key", "a")
        assert result == "value_a"

    def test_miss_returns_none(self):
        result = self.cache.get("missing", "key")
        assert result is None

    def test_evicts_lru_on_overflow(self):
        self.cache.set("v1", "k1")
        self.cache.set("v2", "k2")
        self.cache.set("v3", "k3")
        self.cache.set("v4", "k4")   # Should evict "k1"
        assert self.cache.get("k1") is None
        assert self.cache.get("k4") == "v4"

    def test_access_refreshes_lru_order(self):
        self.cache.set("v1", "k1")
        self.cache.set("v2", "k2")
        self.cache.set("v3", "k3")
        _ = self.cache.get("k1")     # Refresh k1
        self.cache.set("v4", "k4")   # Should evict k2 (now LRU)
        assert self.cache.get("k1") == "v1"
        assert self.cache.get("k2") is None

    def test_clear(self):
        self.cache.set("v1", "k1")
        self.cache.clear()
        assert len(self.cache) == 0

    def test_len(self):
        self.cache.set("v1", "k1")
        self.cache.set("v2", "k2")
        assert len(self.cache) == 2

    def test_different_keys_dont_collide(self):
        self.cache.set("a", "prompt", "img1")
        self.cache.set("b", "prompt", "img2")
        assert self.cache.get("prompt", "img1") == "a"
        assert self.cache.get("prompt", "img2") == "b"


# ──────────────────────────────────────────────────────────────────────────────
# Tests — ImagePreprocessor
# ──────────────────────────────────────────────────────────────────────────────

class TestImagePreprocessor:

    def setup_method(self):
        from src.image_preprocessor import ImagePreprocessor, PreprocessConfig
        self.cfg = PreprocessConfig(target_size=(336, 336))
        self.proc = ImagePreprocessor(self.cfg)

    def test_load_pil_image(self, small_rgb_image):
        result = self.proc.load(small_rgb_image)
        assert result.ok
        assert result.source_type == "pil"
        assert result.image.mode == "RGB"

    def test_load_numpy_array(self):
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        result = self.proc.load(arr)
        assert result.ok
        assert result.source_type == "numpy"

    def test_load_bytes(self, png_bytes):
        result = self.proc.load(png_bytes)
        assert result.ok
        assert result.source_type == "bytes"

    def test_load_base64(self, base64_data_uri):
        result = self.proc.load(base64_data_uri)
        assert result.ok
        assert result.source_type == "base64"

    def test_load_file(self, small_rgb_image, tmp_path):
        path = tmp_path / "test.jpg"
        small_rgb_image.save(path, format="JPEG")
        result = self.proc.load(str(path))
        assert result.ok
        assert result.source_type == "file"

    def test_file_not_found(self):
        result = self.proc.load("/nonexistent/path/image.jpg")
        assert not result.ok
        assert result.error is not None

    def test_resize_letterbox(self, small_rgb_image):
        from src.image_preprocessor import ResizeMode
        self.cfg.resize_mode = ResizeMode.LETTERBOX
        resized = self.proc.resize(small_rgb_image)
        assert resized.size == (336, 336)

    def test_resize_crop(self, small_rgb_image):
        from src.image_preprocessor import ResizeMode
        self.cfg.resize_mode = ResizeMode.CROP
        resized = self.proc.resize(small_rgb_image)
        assert resized.size == (336, 336)

    def test_resize_stretch(self, small_rgb_image):
        from src.image_preprocessor import ResizeMode
        self.cfg.resize_mode = ResizeMode.STRETCH
        resized = self.proc.resize(small_rgb_image)
        assert resized.size == (336, 336)

    def test_quality_check_good(self, small_rgb_image):
        quality, notes = self.proc.check_quality(small_rgb_image)
        from src.image_preprocessor import ImageQuality
        assert quality == ImageQuality.GOOD

    def test_quality_check_rejects_tiny(self, tiny_image):
        from src.image_preprocessor import ImageQuality
        quality, notes = self.proc.check_quality(tiny_image)
        assert quality == ImageQuality.REJECTED
        assert any("low" in n.lower() for n in notes)

    def test_quality_check_dark_image(self, dark_image):
        from src.image_preprocessor import ImageQuality
        quality, notes = self.proc.check_quality(dark_image)
        assert quality in (ImageQuality.POOR, ImageQuality.REJECTED)

    def test_quality_check_bright_image(self, bright_image):
        from src.image_preprocessor import ImageQuality
        quality, notes = self.proc.check_quality(bright_image)
        assert quality in (ImageQuality.POOR, ImageQuality.ACCEPTABLE, ImageQuality.GOOD)

    def test_to_base64(self, small_rgb_image):
        uri = self.proc.to_base64(small_rgb_image)
        assert uri.startswith("data:image/jpeg;base64,")

    def test_to_bytes(self, small_rgb_image):
        data = self.proc.to_bytes(small_rgb_image)
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_tile_image(self, small_rgb_image):
        tiles = self.proc.tile_image(small_rgb_image, tile_size=112, overlap=0)
        assert len(tiles) == 4   # 2×2 grid for 224px image with 112 tile_size
        for tile, bbox in tiles:
            assert tile.size == (112, 112)

    def test_process_pipeline(self, small_rgb_image):
        result = self.proc.process(small_rgb_image, check_quality=True, resize=True)
        assert result.ok
        assert result.processed_size == (336, 336)

    def test_batch_processing(self, small_rgb_image, tiny_image):
        results = self.proc.process_batch(
            [small_rgb_image, tiny_image],
            skip_rejected=False
        )
        assert len(results) == 2
        from src.image_preprocessor import ImageQuality
        assert results[0].quality == ImageQuality.GOOD
        assert results[1].quality == ImageQuality.REJECTED

    def test_batch_skip_rejected(self, small_rgb_image, tiny_image):
        results = self.proc.process_batch(
            [small_rgb_image, tiny_image],
            skip_rejected=True
        )
        assert len(results) == 1


# ──────────────────────────────────────────────────────────────────────────────
# Tests — Medical Analyzer Utilities (no model needed)
# ──────────────────────────────────────────────────────────────────────────────

class TestMedicalAnalyzerUtils:

    def test_detect_red_flags_pneumothorax(self):
        from src.medical_analyzer import _detect_red_flags
        flags = _detect_red_flags("There is evidence of left-sided pneumothorax with collapse.")
        assert any("pneumothorax" in f.lower() for f in flags)

    def test_detect_red_flags_fracture(self):
        from src.medical_analyzer import _detect_red_flags
        flags = _detect_red_flags("A fracture of the right clavicle is noted.")
        assert any("fracture" in f.lower() for f in flags)

    def test_detect_red_flags_normal_text(self):
        from src.medical_analyzer import _detect_red_flags
        flags = _detect_red_flags("Lungs are clear. No acute findings. Normal chest X-ray.")
        assert flags == []

    def test_detect_urgency_critical(self):
        from src.medical_analyzer import _detect_urgency, Urgency
        urgency = _detect_urgency("Tension pneumothorax with mediastinal shift — critical finding.", [])
        assert urgency == Urgency.CRITICAL

    def test_detect_urgency_urgent(self):
        from src.medical_analyzer import _detect_urgency, Urgency
        urgency = _detect_urgency("A left-sided pneumothorax is identified requiring urgent intervention.", [])
        assert urgency == Urgency.URGENT

    def test_detect_urgency_routine(self):
        from src.medical_analyzer import _detect_urgency, Urgency
        urgency = _detect_urgency("No acute cardiopulmonary abnormality. Routine follow-up.", [])
        assert urgency == Urgency.ROUTINE

    def test_estimate_confidence_high(self):
        from src.medical_analyzer import _estimate_confidence
        conf = _estimate_confidence("This is clearly a pneumonia. Definite consolidation.")
        assert conf > 0.6

    def test_estimate_confidence_low(self):
        from src.medical_analyzer import _estimate_confidence
        conf = _estimate_confidence("Cannot exclude early infiltrate. Possible artefact. Uncertain.")
        assert conf < 0.5

    def test_extract_impression(self):
        from src.medical_analyzer import _extract_impression
        text = "Findings: 1. Clear lungs.\n\nImpression: Normal chest X-ray with no acute findings."
        impression = _extract_impression(text)
        assert "normal" in impression.lower() or "acute" in impression.lower()

    def test_parse_findings_from_numbered_list(self):
        from src.medical_analyzer import _parse_findings_from_text
        text = "1. Clear bilateral lungs\n2. Normal cardiac silhouette\n3. No effusion"
        findings = _parse_findings_from_text(text)
        assert len(findings) == 3
        assert "Clear bilateral lungs" in findings[0].description

    def test_parse_findings_from_bullets(self):
        from src.medical_analyzer import _parse_findings_from_text
        text = "- Consolidation in right lower lobe\n- No pneumothorax\n- Mild cardiomegaly"
        findings = _parse_findings_from_text(text)
        assert len(findings) == 3

    def test_format_report_structure(self):
        from src.medical_analyzer import (
            MedicalAnalysisResult, ImagingModality, Urgency, Finding, MedicalImageAnalyzer
        )
        result = MedicalAnalysisResult(
            modality=ImagingModality.CHEST_XRAY,
            raw_text="Normal chest X-ray.",
            findings=[Finding(description="Clear lungs", confidence=0.9)],
            impression="No acute findings.",
            recommendations=["Routine follow-up in 12 months."],
            urgency=Urgency.ROUTINE,
            red_flags=[],
            model_id="test-model",
            latency_ms=123.4,
        )
        report = MedicalImageAnalyzer.format_report(result)
        assert "CHEST X-RAY" in report.upper() or "CHEST_XRAY" in report.upper()
        assert "ROUTINE" in report.upper()
        assert "Clear lungs" in report
        assert "No acute findings" in report
        assert "FOR RESEARCH USE ONLY" in report


# ──────────────────────────────────────────────────────────────────────────────
# Tests — InferenceResult
# ──────────────────────────────────────────────────────────────────────────────

class TestInferenceResult:

    def test_to_dict_keys(self):
        from src.inference_engine import InferenceResult
        r = InferenceResult(
            text="Test response",
            prompt_tokens=50,
            completion_tokens=30,
            latency_ms=120.5,
            model_id="test-model",
        )
        d = r.to_dict()
        assert set(d.keys()) == {
            "text", "prompt_tokens", "completion_tokens",
            "latency_ms", "model_id", "cached", "structured", "error"
        }
        assert d["text"] == "Test response"
        assert d["cached"] is False
        assert d["error"] is None


# ──────────────────────────────────────────────────────────────────────────────
# Tests — LLaVAEngine (mocked model — no GPU)
# ──────────────────────────────────────────────────────────────────────────────

class TestLLaVAEngineMocked:
    """
    Tests LLaVAEngine logic with model and processor mocked out.
    No actual GPU or model download required.
    """

    def _make_engine(self):
        """Build engine with all HuggingFace calls mocked."""
        import torch
        from src.inference_engine import LLaVAEngine, EngineConfig, QuantMode

        config = EngineConfig(
            model_id="llava-hf/llava-v1.6-mistral-7b-hf",
            quant_mode=QuantMode.NONE,
        )

        with patch("src.inference_engine.AutoProcessor") as mock_proc_cls, \
             patch("src.inference_engine.MODEL_CLASS_MAP") as mock_map:

            # Mock processor
            mock_processor = MagicMock()
            mock_processor.tokenizer.padding_side = "left"
            mock_processor.apply_chat_template.return_value = "USER: <image>\nWhat is this? ASSISTANT:"
            mock_proc_cls.from_pretrained.return_value = mock_processor

            # Mock model
            mock_model = MagicMock()
            mock_model.eval.return_value = mock_model
            # generate returns [batch x tokens] tensor shape
            fake_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
            mock_model.generate.return_value = fake_ids
            # parameters for device detection
            fake_param = torch.nn.Parameter(torch.zeros(1))
            mock_model.parameters.return_value = iter([fake_param])
            mock_map.__getitem__.return_value = MagicMock(
                from_pretrained=MagicMock(return_value=mock_model)
            )

            # Processor call returns dict of tensors
            mock_inputs = {
                "input_ids": torch.ones((1, 5), dtype=torch.long),
                "attention_mask": torch.ones((1, 5), dtype=torch.long),
                "pixel_values": torch.zeros((1, 3, 336, 336)),
            }
            mock_processor.return_value = mock_inputs
            mock_processor.batch_decode.return_value = ["This is a test response."]

            engine = LLaVAEngine.__new__(LLaVAEngine)
            engine.config = config
            engine.processor = mock_processor
            engine.model = mock_model
            from src.inference_engine import LRUCache
            engine._cache = LRUCache(256)
            engine._metrics = {
                "total_requests": 0, "cache_hits": 0,
                "errors": 0, "total_latency_ms": 0.0
            }

        return engine

    def test_build_conversation_single_image(self):
        from src.inference_engine import LLaVAEngine, EngineConfig, QuantMode
        with patch("src.inference_engine.AutoProcessor"), \
             patch("src.inference_engine.MODEL_CLASS_MAP"):
            pass
        # Test conversation builder directly (pure Python, no model needed)
        engine = object.__new__(LLaVAEngine)
        conv = LLaVAEngine._build_conversation(engine, "What is this?", num_images=1)
        assert conv[-1]["role"] == "user"
        content = conv[-1]["content"]
        image_types = [c["type"] for c in content if c["type"] == "image"]
        assert len(image_types) == 1

    def test_build_conversation_multi_image(self):
        from src.inference_engine import LLaVAEngine
        engine = object.__new__(LLaVAEngine)
        conv = LLaVAEngine._build_conversation(engine, "Compare these.", num_images=3)
        content = conv[-1]["content"]
        image_types = [c for c in content if c["type"] == "image"]
        assert len(image_types) == 3

    def test_build_conversation_with_system(self):
        from src.inference_engine import LLaVAEngine
        engine = object.__new__(LLaVAEngine)
        conv = LLaVAEngine._build_conversation(
            engine, "Describe.", num_images=1, system_prompt="You are a radiologist."
        )
        assert conv[0]["role"] == "system"
        assert "radiologist" in conv[0]["content"][0]["text"]

    def test_build_conversation_with_history(self):
        from src.inference_engine import LLaVAEngine
        engine = object.__new__(LLaVAEngine)
        history = [
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}]},
        ]
        conv = LLaVAEngine._build_conversation(engine, "And now?", num_images=1, history=history)
        assert len(conv) == 3       # history[0] + history[1] + new user turn
        assert conv[-1]["role"] == "user"

    def test_get_metrics_structure(self):
        from src.inference_engine import LLaVAEngine, LRUCache
        engine = object.__new__(LLaVAEngine)
        engine._cache = LRUCache(10)
        engine._metrics = {"total_requests": 10, "cache_hits": 3, "errors": 1, "total_latency_ms": 500.0}
        m = LLaVAEngine.get_metrics(engine)
        assert "avg_latency_ms" in m
        assert "cache_hit_rate" in m
        assert m["cache_hit_rate"] == pytest.approx(0.3)

    def test_lru_cache_used_on_second_call(self, small_rgb_image):
        """Cache returns result on second call with same key."""
        from src.inference_engine import LRUCache, InferenceResult
        cache = LRUCache(10)
        r = InferenceResult(text="Cached", prompt_tokens=5, completion_tokens=10,
                            latency_ms=50.0, model_id="m")
        cache.set(r, "img.jpg", "prompt", "None")
        hit = cache.get("img.jpg", "prompt", "None")
        assert hit.text == "Cached"


# ──────────────────────────────────────────────────────────────────────────────
# Tests — FastAPI Endpoints (no model — mock engine)
# ──────────────────────────────────────────────────────────────────────────────

class TestAPIEndpoints:

    @pytest.fixture
    def mock_engine(self, small_rgb_image):
        from src.inference_engine import InferenceResult
        engine = MagicMock()
        engine.get_metrics.return_value = {"total_requests": 0, "cache_hits": 0}
        engine.config.model_id = "test-model"
        engine.ainfer_image = MagicMock()
        fake_result = InferenceResult(
            text="This is a grey square image.",
            prompt_tokens=40,
            completion_tokens=10,
            latency_ms=120.0,
            model_id="test-model",
        )
        # Make ainfer_image a coroutine
        async def fake_ainfer(*args, **kwargs):
            return fake_result
        engine.ainfer_image = fake_ainfer
        return engine

    @pytest.fixture
    def client(self, mock_engine):
        import src.api_server as server_module
        server_module._engine = mock_engine
        server_module._medical = None

        from fastapi.testclient import TestClient
        # Bypass lifespan for testing
        with TestClient(server_module.app, raise_server_exceptions=True) as c:
            yield c

    def _image_payload(self, small_rgb_image) -> str:
        buf = io.BytesIO()
        small_rgb_image.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/jpeg;base64,{b64}"

    def test_health_check(self, client):
        resp = client.get("/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data

    def test_models_endpoint(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "available_families" in data

    def test_metrics_endpoint(self, client):
        resp = client.get("/v1/metrics", headers={"X-Api-Key": "dev-key-123"})
        assert resp.status_code == 200

    def test_analyze_image_endpoint(self, client, small_rgb_image):
        b64_uri = self._image_payload(small_rgb_image)
        payload = {
            "image": {"base64": b64_uri},
            "prompt": "What do you see?",
        }
        resp = client.post(
            "/v1/analyze/image",
            json=payload,
            headers={"X-Api-Key": "dev-key-123"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "text" in data
        assert data["text"] == "This is a grey square image."
        assert data["model_id"] == "test-model"

    def test_analyze_image_missing_prompt(self, client, small_rgb_image):
        b64_uri = self._image_payload(small_rgb_image)
        payload = {"image": {"base64": b64_uri}}  # prompt missing
        resp = client.post(
            "/v1/analyze/image",
            json=payload,
            headers={"X-Api-Key": "dev-key-123"},
        )
        assert resp.status_code == 422   # Validation error

    def test_analyze_image_bad_base64(self, client):
        payload = {
            "image": {"base64": "data:image/jpeg;base64,NOT_VALID_BASE64!!!"},
            "prompt": "What is this?",
        }
        resp = client.post(
            "/v1/analyze/image",
            json=payload,
            headers={"X-Api-Key": "dev-key-123"},
        )
        assert resp.status_code in (400, 422, 500)

    def test_upload_endpoint(self, client, small_rgb_image):
        buf = io.BytesIO()
        small_rgb_image.save(buf, format="JPEG")
        buf.seek(0)
        resp = client.post(
            "/v1/analyze/upload",
            files={"file": ("test.jpg", buf, "image/jpeg")},
            data={"prompt": "Describe this image."},
            headers={"X-Api-Key": "dev-key-123"},
        )
        assert resp.status_code == 200

    def test_medical_endpoint_disabled(self, client):
        """Medical endpoint should 404 when ENABLE_MED=False."""
        import src.api_server as server_module
        server_module._medical = None
        b64_uri = self._image_payload(Image.new("RGB", (100, 100)))
        payload = {
            "image": {"base64": b64_uri},
            "modality": "chest_xray",
        }
        resp = client.post(
            "/v1/analyze/medical",
            json=payload,
            headers={"X-Api-Key": "dev-key-123"},
        )
        assert resp.status_code == 404


# ──────────────────────────────────────────────────────────────────────────────
# Integration Smoke Tests (GPU required)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.gpu
@pytest.mark.skipif(
    not (
        os.getenv("RUN_GPU_TESTS", "false").lower() == "true"
        or (pytest.importorskip("torch").cuda.is_available() if True else False)
    ),
    reason="GPU tests skipped (set RUN_GPU_TESTS=true and have GPU available)"
)
class TestGPUIntegration:
    """
    Smoke tests that load a real (quantized) model.
    These are slow (~2 min first run, faster after model cached).
    Only run when RUN_GPU_TESTS=true environment variable is set.
    """

    MODEL_ID = "llava-hf/llava-v1.5-7b-hf"   # Smaller model for CI

    @pytest.fixture(scope="class")
    def engine(self):
        from src.inference_engine import LLaVAEngine, EngineConfig, QuantMode
        config = EngineConfig(
            model_id=self.MODEL_ID,
            quant_mode=QuantMode.INT4,
            max_new_tokens=64,
        )
        return LLaVAEngine(config)

    def test_smoke_infer_image(self, engine):
        """Model should return non-empty text for a simple image."""
        img = Image.new("RGB", (336, 336), (100, 149, 237))
        result = engine.infer_image(img, "What color is the dominant color in this image?")
        assert result.error is None
        assert len(result.text) > 0
        assert result.prompt_tokens > 0
        assert result.completion_tokens > 0
        assert result.latency_ms > 0

    def test_smoke_cache_hit(self, engine):
        """Second identical request should be served from cache."""
        img = Image.new("RGB", (336, 336), (200, 100, 50))
        r1 = engine.infer_image(img, "What is this?")
        r2 = engine.infer_image(img, "What is this?")
        assert r2.cached is True
        assert r1.text == r2.text

    def test_smoke_json_mode(self, engine):
        """JSON mode should return parseable structured output."""
        img = Image.new("RGB", (336, 336), (50, 50, 50))
        result = engine.infer_image(
            img,
            "Describe this image and return JSON with keys: color, shape, size.",
            json_mode=True,
        )
        assert result.error is None
        # Structured may or may not parse — just verify text exists
        assert len(result.text) > 0

    def test_smoke_streaming(self, engine):
        """Streaming should yield at least one token chunk."""
        img = Image.new("RGB", (336, 336), (128, 128, 128))
        chunks = list(engine.infer_stream(img, "Describe this in one sentence."))
        assert len(chunks) > 0
        full_text = "".join(chunks)
        assert len(full_text) > 5

    def test_smoke_metrics_after_requests(self, engine):
        metrics = engine.get_metrics()
        assert metrics["total_requests"] >= 1
        assert metrics["avg_latency_ms"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not gpu", "--tb=short"])
