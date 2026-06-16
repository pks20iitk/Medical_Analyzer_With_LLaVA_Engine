"""
medical_analyzer.py
────────────────────
Domain-specific medical image analysis built on top of LLaVAEngine.

Modalities supported:
  - Chest X-Ray (CXR)
  - CT Scan (slice-level)
  - MRI
  - Pathology (H&E stained slides)
  - Ophthalmology (fundus / OCT)
  - Dermatology
  - Dental X-Ray

Each modality has:
  - Curated system prompt (radiologist-style instruction)
  - Structured output schema (parsed from LLaVA JSON mode)
  - Confidence scoring heuristic
  - Red-flag detection (urgent findings)

⚠️  DISCLAIMER
   This module is for research and educational purposes ONLY.
   Outputs are NOT clinical diagnoses and must NOT be used
   for patient care without review by a licensed physician.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union

from PIL import Image

from .inference_engine import EngineConfig, InferenceResult, LLaVAEngine, QuantMode

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Enums & Data Models
# ──────────────────────────────────────────────────────────────────────────────

class ImagingModality(str, Enum):
    CHEST_XRAY   = "chest_xray"
    CT_SCAN      = "ct_scan"
    MRI          = "mri"
    PATHOLOGY    = "pathology"
    OPHTHALMOLOGY = "ophthalmology"
    DERMATOLOGY  = "dermatology"
    DENTAL_XRAY  = "dental_xray"
    GENERAL      = "general"


class Urgency(str, Enum):
    ROUTINE  = "routine"
    URGENT   = "urgent"
    CRITICAL = "critical"
    UNKNOWN  = "unknown"


@dataclass
class Finding:
    """A single clinical finding extracted from the image."""
    description: str
    location: Optional[str] = None
    severity: Optional[str] = None          # mild | moderate | severe
    confidence: float = 0.0                 # 0.0–1.0 heuristic score


@dataclass
class MedicalAnalysisResult:
    """Structured output from the medical analyzer."""
    modality: ImagingModality
    raw_text: str                            # Full LLaVA output
    findings: list[Finding] = field(default_factory=list)
    impression: str = ""                     # Summary / bottom line
    recommendations: list[str] = field(default_factory=list)
    urgency: Urgency = Urgency.UNKNOWN
    red_flags: list[str] = field(default_factory=list)
    structured: Optional[dict] = None       # Parsed JSON if json_mode=True
    latency_ms: float = 0.0
    model_id: str = ""
    cached: bool = False
    error: Optional[str] = None
    disclaimer: str = (
        "⚠️ FOR RESEARCH USE ONLY. Not a clinical diagnosis. "
        "Always consult a licensed physician."
    )

    def to_dict(self) -> dict:
        return {
            "modality": self.modality.value,
            "raw_text": self.raw_text,
            "findings": [
                {
                    "description": f.description,
                    "location": f.location,
                    "severity": f.severity,
                    "confidence": round(f.confidence, 3),
                }
                for f in self.findings
            ],
            "impression": self.impression,
            "recommendations": self.recommendations,
            "urgency": self.urgency.value,
            "red_flags": self.red_flags,
            "structured": self.structured,
            "latency_ms": round(self.latency_ms, 2),
            "model_id": self.model_id,
            "cached": self.cached,
            "error": self.error,
            "disclaimer": self.disclaimer,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Prompt Templates
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPTS: dict[ImagingModality, str] = {

    ImagingModality.CHEST_XRAY: """You are an experienced radiologist analyzing a chest X-ray.
Provide a systematic review in the following order:
1. Technical quality (PA/AP, rotation, penetration, inspiratory effort)
2. Lungs (aeration, infiltrates, consolidation, effusion, pneumothorax, masses)
3. Heart (size, contour, cardiothoracic ratio)
4. Mediastinum (width, tracheal position, hilar structures)
5. Pleura (effusion, thickening, pneumothorax)
6. Bones and soft tissues (fractures, lesions)
7. Impression and recommendations

Be precise, use standard radiological terminology, and flag urgent findings immediately.""",

    ImagingModality.CT_SCAN: """You are an expert radiologist analyzing a CT scan image (single slice or series).
Provide systematic analysis:
1. Scout/localizer description (if visible)
2. Window/level setting inferred (lung, bone, soft tissue, brain)
3. Structures visible in this slice and their appearance
4. Any abnormalities: density changes, masses, fluid, enhancement patterns
5. Relevant anatomical landmarks
6. Impression with differential diagnosis

Note: This is a single slice; full series interpretation may differ.""",

    ImagingModality.MRI: """You are a neuroradiologist / MSK radiologist analyzing an MRI image.
Provide:
1. Sequence type inferred (T1, T2, FLAIR, DWI, GRE, etc.)
2. Anatomical region
3. Signal characteristics of key structures
4. Abnormal signal, morphology, enhancement patterns
5. Relevant measurements if visible
6. Impression and differential diagnosis""",

    ImagingModality.PATHOLOGY: """You are a pathologist analyzing a histopathology slide (likely H&E stained).
Describe:
1. Tissue type and overall architecture
2. Cellular morphology (nuclear size, pleomorphism, mitotic figures)
3. Stroma, vascularity, inflammatory infiltrate
4. Any dysplasia, malignant features, or benign findings
5. Grade if applicable (low/high)
6. Impression: benign, pre-malignant, or malignant; tissue of origin""",

    ImagingModality.OPHTHALMOLOGY: """You are an ophthalmologist analyzing a fundus photograph or OCT image.
For fundus: describe optic disc (cup-to-disc ratio, rim), macula (foveal reflex, drusen), 
vessels (caliber, A/V ratio, nicking), retinal background (hemorrhages, exudates, pigment).
For OCT: describe retinal layers, fluid (intraretinal, subretinal, sub-RPE), 
drusen, RPE integrity, photoreceptor layer.
Impression: normal / diabetic retinopathy / AMD / glaucoma / other.""",

    ImagingModality.DERMATOLOGY: """You are a dermatologist analyzing a clinical skin lesion photograph.
Apply the ABCDE criteria:
A - Asymmetry
B - Border irregularity
C - Color variation
D - Diameter (estimate if scale visible)
E - Evolution (cannot assess from single image)
Also describe: surface texture, ulceration, satellite lesions, dermoscopy patterns if visible.
Impression: likely benign (nevus, seborrheic keratosis, etc.) vs. suspicious 
(atypical nevus, melanoma, BCC, SCC, etc.)""",

    ImagingModality.DENTAL_XRAY: """You are a dentist/oral radiologist analyzing a dental X-ray 
(periapical, bitewing, panoramic, or CBCT).
Describe:
1. Type of radiograph
2. Teeth present, numbering system (FDI/Universal)
3. Caries: location, depth (enamel/dentin/pulpal)
4. Periapical pathology: abscess, cyst, granuloma
5. Bone levels: normal, horizontal/vertical loss
6. Restorations, implants, impactions
7. Impression and priority treatment needs""",

    ImagingModality.GENERAL: """You are a medical imaging expert. Analyze this medical image carefully.
Describe:
1. Image modality (X-ray, CT, MRI, ultrasound, pathology, fundus, etc.)
2. Anatomical region
3. Key findings, both normal and abnormal
4. Any urgent or critical findings
5. Overall impression""",
}


JSON_SCHEMA_PROMPT = """
Respond ONLY with a JSON object matching this exact schema — no markdown, no preamble:
{
  "technical_quality": "string",
  "findings": [
    {
      "description": "string",
      "location": "string or null",
      "severity": "mild|moderate|severe|null"
    }
  ],
  "impression": "string",
  "recommendations": ["string"],
  "urgency": "routine|urgent|critical",
  "red_flags": ["string"]
}
If a field is unknown, use null for strings or [] for arrays. Never omit keys.
"""


# ──────────────────────────────────────────────────────────────────────────────
# Red Flag Patterns
# ──────────────────────────────────────────────────────────────────────────────

RED_FLAG_PATTERNS = [
    (r"pneumothorax",         "Pneumothorax detected"),
    (r"tension pneumothorax", "CRITICAL: Tension pneumothorax"),
    (r"aortic dissection",    "CRITICAL: Aortic dissection"),
    (r"pulmonary embolism",   "Pulmonary embolism"),
    (r"massive hemorrhage",   "CRITICAL: Massive hemorrhage"),
    (r"midline shift",        "Midline shift — herniation risk"),
    (r"acute stroke",         "Acute stroke pattern"),
    (r"ischemi[ac]",          "Ischemic change detected"),
    (r"malignant",            "Malignant features — biopsy recommended"),
    (r"metastas[is|es]",      "Metastatic disease pattern"),
    (r"fracture",             "Fracture identified"),
    (r"abscess",              "Abscess formation"),
    (r"mass effect",          "Mass effect present"),
    (r"perforat",             "Perforation pattern"),
    (r"melanoma",             "Melanoma concern — urgent referral"),
]

URGENCY_KEYWORDS = {
    Urgency.CRITICAL: [
        "tension pneumothorax", "aortic dissection", "massive hemorrhage",
        "critical", "emergency", "immediate", "life-threatening", "herniation"
    ],
    Urgency.URGENT: [
        "pneumothorax", "fracture", "abscess", "urgent", "pulmonary embolism",
        "acute stroke", "malignant", "melanoma", "severe", "significant"
    ],
    Urgency.ROUTINE: [
        "normal", "unremarkable", "no acute", "routine", "stable", "no significant"
    ],
}


# ──────────────────────────────────────────────────────────────────────────────
# Confidence Heuristic
# ──────────────────────────────────────────────────────────────────────────────

def _estimate_confidence(text: str) -> float:
    """
    Heuristic confidence score based on linguistic certainty markers in LLaVA output.
    This is NOT a calibrated probability — use only as a relative signal.
    """
    high_conf  = ["clearly", "definite", "obvious", "diagnostic of", "consistent with",
                   "confirmed", "no doubt", "certain"]
    med_conf   = ["likely", "probable", "appears", "suggests", "compatible with",
                   "may represent", "consider"]
    low_conf   = ["possible", "cannot exclude", "questionable", "artifact",
                   "limited by", "unclear", "uncertain", "cannot rule out"]

    text_lower = text.lower()
    score = 0.5  # baseline

    for phrase in high_conf:
        if phrase in text_lower:
            score = min(score + 0.15, 0.95)
    for phrase in med_conf:
        if phrase in text_lower:
            score = min(score + 0.05, 0.95)
    for phrase in low_conf:
        if phrase in text_lower:
            score = max(score - 0.10, 0.10)

    return round(score, 3)


def _detect_red_flags(text: str) -> list[str]:
    flags: list[str] = []
    text_lower = text.lower()
    for pattern, label in RED_FLAG_PATTERNS:
        if re.search(pattern, text_lower):
            if label not in flags:
                flags.append(label)
    return flags


def _detect_urgency(text: str, red_flags: list[str]) -> Urgency:
    text_lower = text.lower()
    for kw in URGENCY_KEYWORDS[Urgency.CRITICAL]:
        if kw in text_lower:
            return Urgency.CRITICAL
    if any("CRITICAL" in f for f in red_flags):
        return Urgency.CRITICAL
    for kw in URGENCY_KEYWORDS[Urgency.URGENT]:
        if kw in text_lower:
            return Urgency.URGENT
    for kw in URGENCY_KEYWORDS[Urgency.ROUTINE]:
        if kw in text_lower:
            return Urgency.ROUTINE
    return Urgency.UNKNOWN


def _parse_findings_from_text(text: str) -> list[Finding]:
    """
    Extract findings from free-text output when JSON mode is not used.
    Uses simple line-based heuristic: numbered items or bullet points.
    """
    findings: list[Finding] = []
    conf = _estimate_confidence(text)

    # Match numbered items: "1. Finding description"
    numbered = re.findall(r"^\s*\d+[\.\)]\s+(.+)$", text, re.MULTILINE)
    for match in numbered:
        findings.append(Finding(description=match.strip(), confidence=conf))

    # Match bullet items: "- Finding" or "• Finding"
    if not numbered:
        bullets = re.findall(r"^\s*[-•*]\s+(.+)$", text, re.MULTILINE)
        for match in bullets:
            findings.append(Finding(description=match.strip(), confidence=conf))

    # Fallback: no structure found — treat whole text as single finding
    if not findings:
        findings.append(Finding(description=text[:500], confidence=conf))

    return findings


def _extract_impression(text: str) -> str:
    """Extract the IMPRESSION section from free-form radiology text."""
    patterns = [
        r"(?:impression|conclusion|summary|assessment)[:\s]*\n?(.*?)(?:\n\n|\Z)",
        r"(?:in summary|overall)[,:\s]+(.*?)(?:\n|\Z)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()[:500]
    # Fallback: last paragraph
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return paragraphs[-1][:500] if paragraphs else text[:200]


# ──────────────────────────────────────────────────────────────────────────────
# MedicalImageAnalyzer
# ──────────────────────────────────────────────────────────────────────────────

class MedicalImageAnalyzer:
    """
    High-level medical image analysis pipeline.

    Wraps LLaVAEngine with:
      - Modality-specific system prompts
      - Structured JSON output parsing
      - Red-flag detection
      - Urgency classification
      - Confidence scoring
      - Multi-image comparison (e.g., pre/post treatment)

    Recommended model: llava-hf/llava-v1.6-mistral-7b-hf
    Best model:        microsoft/llava-med-v1.5-mistral-7b (if available)
    """

    def __init__(
        self,
        engine: Optional[LLaVAEngine] = None,
        model_id: str = "llava-hf/llava-v1.6-mistral-7b-hf",
        quant_mode: QuantMode = QuantMode.INT4,
    ):
        if engine is not None:
            self.engine = engine
        else:
            config = EngineConfig(model_id=model_id, quant_mode=quant_mode)
            self.engine = LLaVAEngine(config)

    # ── Core Analysis ──────────────────────────────────────────────────────────

    def analyze(
        self,
        image_path: Union[str, Path, Image.Image],
        modality: ImagingModality = ImagingModality.GENERAL,
        extra_prompt: Optional[str] = None,
        json_mode: bool = True,
        max_new_tokens: int = 768,
    ) -> MedicalAnalysisResult:
        """
        Analyze a single medical image.

        Args:
            image_path: Path to image or PIL Image.
            modality: ImagingModality enum to select prompt template.
            extra_prompt: Additional specific question appended to system prompt.
            json_mode: If True, returns structured JSON output.
            max_new_tokens: Max tokens to generate.

        Returns:
            MedicalAnalysisResult with structured findings, urgency, red flags.
        """
        system_prompt = SYSTEM_PROMPTS[modality]
        prompt = "Analyze this medical image and provide a complete report."
        if extra_prompt:
            prompt += f"\n\nSpecific question: {extra_prompt}"
        if json_mode:
            prompt += "\n\n" + JSON_SCHEMA_PROMPT

        result: InferenceResult = self.engine.infer_image(
            image_path=image_path,
            prompt=prompt,
            system_prompt=system_prompt,
            json_mode=json_mode,
            extra_gen_kwargs={"max_new_tokens": max_new_tokens},
        )

        return self._build_medical_result(result, modality, json_mode)

    def _build_medical_result(
        self,
        result: InferenceResult,
        modality: ImagingModality,
        json_mode: bool,
    ) -> MedicalAnalysisResult:
        """Convert InferenceResult → MedicalAnalysisResult."""
        if result.error:
            return MedicalAnalysisResult(
                modality=modality,
                raw_text="",
                error=result.error,
                latency_ms=result.latency_ms,
                model_id=result.model_id,
            )

        raw_text = result.text
        structured = result.structured

        # ── Parse findings ────────────────────────────────────────────────────
        findings: list[Finding] = []
        impression = ""
        recommendations: list[str] = []
        conf = _estimate_confidence(raw_text)

        if json_mode and structured:
            for f in structured.get("findings", []):
                findings.append(Finding(
                    description=f.get("description", ""),
                    location=f.get("location"),
                    severity=f.get("severity"),
                    confidence=conf,
                ))
            impression = structured.get("impression", "")
            recommendations = structured.get("recommendations", [])
        else:
            findings = _parse_findings_from_text(raw_text)
            impression = _extract_impression(raw_text)

        # ── Red flags & urgency ───────────────────────────────────────────────
        red_flags = _detect_red_flags(raw_text)
        urgency_from_json = None
        if json_mode and structured:
            try:
                urgency_from_json = Urgency(structured.get("urgency", "unknown"))
            except ValueError:
                pass
            red_flags = structured.get("red_flags", red_flags)

        urgency = urgency_from_json or _detect_urgency(raw_text, red_flags)

        return MedicalAnalysisResult(
            modality=modality,
            raw_text=raw_text,
            findings=findings,
            impression=impression,
            recommendations=recommendations,
            urgency=urgency,
            red_flags=red_flags,
            structured=structured,
            latency_ms=result.latency_ms,
            model_id=result.model_id,
            cached=result.cached,
        )

    # ── Batch Analysis ─────────────────────────────────────────────────────────

    def analyze_batch(
        self,
        images: list[Union[str, Path, Image.Image]],
        modality: ImagingModality = ImagingModality.GENERAL,
        extra_prompt: Optional[str] = None,
    ) -> list[MedicalAnalysisResult]:
        """Analyze multiple images of the same modality."""
        return [
            self.analyze(img, modality=modality, extra_prompt=extra_prompt)
            for img in images
        ]

    # ── Comparison Analysis ────────────────────────────────────────────────────

    def compare(
        self,
        image_before: Union[str, Path, Image.Image],
        image_after: Union[str, Path, Image.Image],
        modality: ImagingModality = ImagingModality.GENERAL,
        context: str = "pre-treatment vs post-treatment",
    ) -> MedicalAnalysisResult:
        """
        Compare two medical images (e.g., before/after treatment).
        Uses multi-image inference.
        """
        system_prompt = SYSTEM_PROMPTS[modality]
        prompt = (
            f"You are comparing TWO medical images: {context}.\n"
            "Image 1 is provided first, Image 2 is provided second.\n"
            "Describe:\n"
            "1. Key differences between the two images\n"
            "2. Any improvement, progression, or stability\n"
            "3. New findings in Image 2 not present in Image 1\n"
            "4. Findings resolved in Image 2\n"
            "5. Overall impression of change\n\n"
            + JSON_SCHEMA_PROMPT
        )

        result = self.engine.infer_multi_image(
            image_paths=[image_before, image_after],
            prompt=prompt,
            system_prompt=system_prompt,
        )
        return self._build_medical_result(result, modality, json_mode=True)

    # ── Specialty Shortcuts ────────────────────────────────────────────────────

    def analyze_chest_xray(
        self, image_path: Union[str, Path, Image.Image], **kwargs
    ) -> MedicalAnalysisResult:
        return self.analyze(image_path, ImagingModality.CHEST_XRAY, **kwargs)

    def analyze_pathology(
        self, image_path: Union[str, Path, Image.Image], **kwargs
    ) -> MedicalAnalysisResult:
        return self.analyze(image_path, ImagingModality.PATHOLOGY, **kwargs)

    def analyze_skin_lesion(
        self, image_path: Union[str, Path, Image.Image], **kwargs
    ) -> MedicalAnalysisResult:
        return self.analyze(image_path, ImagingModality.DERMATOLOGY, **kwargs)

    def analyze_fundus(
        self, image_path: Union[str, Path, Image.Image], **kwargs
    ) -> MedicalAnalysisResult:
        return self.analyze(image_path, ImagingModality.OPHTHALMOLOGY, **kwargs)

    def analyze_mri(
        self, image_path: Union[str, Path, Image.Image], **kwargs
    ) -> MedicalAnalysisResult:
        return self.analyze(image_path, ImagingModality.MRI, **kwargs)

    def analyze_ct(
        self, image_path: Union[str, Path, Image.Image], **kwargs
    ) -> MedicalAnalysisResult:
        return self.analyze(image_path, ImagingModality.CT_SCAN, **kwargs)

    # ── Report Formatting ──────────────────────────────────────────────────────

    @staticmethod
    def format_report(result: MedicalAnalysisResult) -> str:
        """Format MedicalAnalysisResult as a human-readable text report."""
        sep = "─" * 60
        lines = [
            sep,
            f"  MEDICAL IMAGE ANALYSIS REPORT",
            f"  Modality : {result.modality.value.upper().replace('_', ' ')}",
            f"  Urgency  : {result.urgency.value.upper()}",
            f"  Model    : {result.model_id}",
            f"  Latency  : {result.latency_ms:.1f} ms",
            sep,
        ]

        if result.red_flags:
            lines.append("\n🚨 RED FLAGS:")
            for flag in result.red_flags:
                lines.append(f"  ⚠️  {flag}")

        lines.append("\n📋 FINDINGS:")
        for i, f in enumerate(result.findings, 1):
            loc = f" [{f.location}]" if f.location else ""
            sev = f" ({f.severity})" if f.severity else ""
            conf = f" — confidence: {f.confidence:.0%}"
            lines.append(f"  {i}.{loc}{sev} {f.description}{conf}")

        if result.impression:
            lines.append(f"\n🔍 IMPRESSION:\n  {result.impression}")

        if result.recommendations:
            lines.append("\n💊 RECOMMENDATIONS:")
            for rec in result.recommendations:
                lines.append(f"  • {rec}")

        lines.append(f"\n{sep}")
        lines.append(f"  {result.disclaimer}")
        lines.append(sep)
        return "\n".join(lines)
