# 🦙👁️ LLaVA — Large Language and Vision Assistant
## The Definitive Production Guide: Architecture · Versions · Datasets · Use Cases · Code

> **Maintained Reference** | Covers LLaVA v1.0 through LLaVA-NeXT (LLaVA-1.6) and community variants  
> Last updated: June 2026 | Original Paper: [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)

---

## Table of Contents

1. [What is LLaVA?](#1-what-is-llava)
2. [Core Architecture](#2-core-architecture)
3. [Version History & Model Zoo](#3-version-history--model-zoo)
4. [Datasets — Pretraining & Fine-Tuning](#4-datasets--pretraining--fine-tuning)
5. [Training Pipeline Deep Dive](#5-training-pipeline-deep-dive)
6. [All Use Cases](#6-all-use-cases)
7. [Benchmarks & Evaluation](#7-benchmarks--evaluation)
8. [Production Setup](#8-production-setup)
9. [Complex Use Case: Medical Image Analysis System](#9-complex-use-case-medical-image-analysis-system)
10. [Fine-Tuning LLaVA](#10-fine-tuning-llava)
11. [Deployment Patterns](#11-deployment-patterns)
12. [Resource Links](#12-resource-links)
13. [Limitations & Ethics](#13-limitations--ethics)

---

## 1. What is LLaVA?

**LLaVA** (Large Language and Vision Assistant) is a family of open-source **multimodal large language models** that connect a **vision encoder** (CLIP) to a **large language model** (LLaMA / Mistral / Qwen) via a learnable projection layer, enabling natural-language reasoning over images.

It was introduced by **Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee** at the University of Wisconsin–Madison and Microsoft Research, published on **April 17, 2023**.

### Core Thesis
```
Visual Instruction Tuning = CLIP Vision Encoder + Projection Layer + LLM
```

Instead of training a vision-language model from scratch, LLaVA **reuses pretrained components** and only trains the glue (projection) + instruction-following ability on top.

### Key Innovations
| Innovation | Description |
|------------|-------------|
| **Visual Instruction Tuning** | First work to apply instruction tuning paradigm to multimodal models |
| **GPT-4 Data Generation** | Used GPT-4 to auto-generate 158K multimodal instruction-following data |
| **Two-Stage Training** | Stage 1: align vision↔language; Stage 2: end-to-end visual instruction tuning |
| **Minimal New Parameters** | Only the projection layer + LoRA adapters are new — rest is pretrained |
| **Open Source** | Full weights, data, and training code publicly released |

---

## 2. Core Architecture

### 2.1 High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           LLaVA Architecture                             │
│                                                                          │
│  ┌─────────────┐    ┌──────────────────┐    ┌──────────────────────────┐│
│  │   Image     │    │  Vision Encoder  │    │   Projection Layer       ││
│  │  (H×W×3)   │───▶│  CLIP ViT-L/14  │───▶│  Linear / MLP            ││
│  └─────────────┘    │  224×224 or      │    │  Maps visual tokens to   ││
│                     │  336×336 patches │    │  LLM embedding space     ││
│                     └──────────────────┘    └──────────────┬───────────┘│
│                                                            │             │
│  ┌─────────────┐                                           │             │
│  │   Text      │                              Visual Tokens│             │
│  │  Prompt     │──────────────────────────────────────────▼             │
│  └─────────────┘                          ┌────────────────────────┐    │
│                                           │   Large Language Model │    │
│                                           │   LLaMA / Mistral /    │    │
│                                           │   Vicuna / Qwen        │    │
│                                           └────────────────────────┘    │
│                                                        │                 │
│                                                        ▼                 │
│                                              ┌──────────────────┐        │
│                                              │   Text Response  │        │
│                                              └──────────────────┘        │
└──────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Vision Encoder

All LLaVA variants use **CLIP (Contrastive Language-Image Pretraining)** as the visual backbone:

| Component | LLaVA 1.0/1.1 | LLaVA 1.5 | LLaVA-NeXT (1.6) |
|-----------|--------------|-----------|------------------|
| Model | CLIP ViT-L/14 | CLIP ViT-L/14@336 | CLIP ViT-L/14@336 |
| Resolution | 224×224 | 336×336 | Dynamic (up to 672×672+) |
| Visual Tokens | 256 | 576 | 576–2880 (tiled) |
| Patch Size | 14×14 | 14×14 | 14×14 |

### 2.3 Projection Layer (The "Connector")

```
LLaVA 1.0/1.1: Linear Projection
  z_v = W · f_v(X_v)
  
LLaVA 1.5:     2-Layer MLP with GELU
  z_v = MLP(f_v(X_v)) = W2 · GELU(W1 · f_v(X_v) + b1) + b2
  
LLaVA-NeXT:    Same MLP + AnyRes tiling
  Tiles image into sub-images → encode each → concatenate → project
```

### 2.4 Language Model Backbone

| LLaVA Version | LLM Options | Parameters |
|---------------|-------------|------------|
| LLaVA-1.0 | LLaMA-13B, Vicuna-13B | 13B |
| LLaVA-1.5 | Vicuna-7B, Vicuna-13B | 7B / 13B |
| LLaVA-1.6 (NeXT) | Vicuna-7B, Mistral-7B, Nous-Hermes-Yi-34B, LLaMA-3-8B | 7B–34B |
| LLaVA-Med | BioMedLM, LLaMA | 7B–13B |
| LLaVA-Plus | LLaMA-based | 13B |

### 2.5 AnyRes (LLaVA-NeXT Innovation)

```
High-Resolution Strategy in LLaVA-NeXT:

Original Image (e.g. 1024×768)
         │
         ▼
┌────────────────────────────────┐
│   AnyRes Tiling Strategy       │
│                                │
│  ┌──────┐ ┌──────┐ ┌──────┐  │  Each tile = 336×336
│  │Tile 1│ │Tile 2│ │Tile 3│  │  Visual tokens = 576/tile
│  └──────┘ └──────┘ └──────┘  │
│  ┌──────┐ ┌──────┐ ┌──────┐  │
│  │Tile 4│ │Tile 5│ │Tile 6│  │
│  └──────┘ └──────┘ └──────┘  │
│           +                   │
│  ┌──────────────────────────┐ │
│  │  Global Thumbnail (336)  │ │
│  └──────────────────────────┘ │
└────────────────────────────────┘
         │
         ▼
  Concatenate tile features
  + positional awareness
         │
         ▼
  Project to LLM space
```

---

## 3. Version History & Model Zoo

### 3.1 LLaVA v1.0 (April 2023)
- **Paper**: [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)
- **Released**: April 17, 2023
- **Core Contribution**: First visual instruction tuning framework
- **Architecture**: CLIP ViT-L/14 (224px) + Linear Projection + LLaMA/Vicuna-13B
- **Training Data**: 158K GPT-4 generated multimodal conversations

| Model | HuggingFace Link | Parameters | Notes |
|-------|-----------------|------------|-------|
| LLaVA-7B | [liuhaotian/llava-llama-2-7b-chat-lightning-lora-preview](https://huggingface.co/liuhaotian/llava-llama-2-7b-chat-lightning-lora-preview) | 7B | LoRA preview |
| LLaVA-13B | [liuhaotian/llava-llama-2-13b-chat-lightning-preview](https://huggingface.co/liuhaotian/llava-llama-2-13b-chat-lightning-preview) | 13B | Full model |
| LLaVA-v1-7B | [liuhaotian/LLaVA-7b-delta-v0](https://huggingface.co/liuhaotian/LLaVA-7b-delta-v0) | 7B | Delta weights |
| LLaVA-v1-13B | [liuhaotian/LLaVA-13b-delta-v0](https://huggingface.co/liuhaotian/LLaVA-13b-delta-v0) | 13B | Delta weights |

### 3.2 LLaVA v1.5 (October 2023)
- **Paper**: [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744)
- **Released**: October 2023
- **Key Improvements**:
  - Replaced Linear projection → **MLP connector**
  - Upgraded CLIP resolution: 224 → **336×336**
  - Academic task data added (VQA, OCR, region-level data)
  - Training data scaled and quality improved
  - SOTA on 11/12 benchmarks at time of release

| Model | HuggingFace Link | Parameters | VRAM |
|-------|-----------------|------------|------|
| LLaVA-1.5-7B | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b) | 7B | ~16GB |
| LLaVA-1.5-13B | [liuhaotian/llava-v1.5-13b](https://huggingface.co/liuhaotian/llava-v1.5-13b) | 13B | ~28GB |
| LLaVA-1.5-7B-4bit | [TheBloke/llava-v1.5-7B-GGUF](https://huggingface.co/TheBloke/llava-v1.5-7B-GGUF) | 7B | ~6GB (4-bit) |
| LLaVA-1.5-13B-4bit | [TheBloke/llava-v1.5-13B-GGUF](https://huggingface.co/TheBloke/llava-v1.5-13B-GGUF) | 13B | ~10GB (4-bit) |

### 3.3 LLaVA-NeXT / LLaVA-1.6 (January 2024)
- **Blog Post**: [LLaVA-NeXT: Improved reasoning, OCR, and world knowledge](https://llava-vl.github.io/blog/2024-01-30-llava-next/)
- **Released**: January 30, 2024
- **Key Improvements**:
  - **AnyRes** tiling for high-resolution images (up to 4× more visual tokens)
  - Better OCR capability
  - Improved chart/document understanding
  - Stronger reasoning
  - Multiple LLM backends (Mistral, Yi-34B, LLaMA-3)

| Model | HuggingFace Link | Parameters | VRAM |
|-------|-----------------|------------|------|
| LLaVA-NeXT-7B (Vicuna) | [liuhaotian/llava-v1.6-vicuna-7b](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b) | 7B | ~16GB |
| LLaVA-NeXT-13B (Vicuna) | [liuhaotian/llava-v1.6-vicuna-13b](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-13b) | 13B | ~28GB |
| LLaVA-NeXT-7B (Mistral) | [liuhaotian/llava-v1.6-mistral-7b](https://huggingface.co/liuhaotian/llava-v1.6-mistral-7b) | 7B | ~16GB |
| LLaVA-NeXT-34B (Yi) | [liuhaotian/llava-v1.6-34b](https://huggingface.co/liuhaotian/llava-v1.6-34b) | 34B | ~70GB |
| LLaVA-NeXT-8B (LLaMA-3) | [lmms-lab/llava-next-llama3](https://huggingface.co/lmms-lab/llava-next-llama3) | 8B | ~18GB |

### 3.4 Specialized Variants

#### LLaVA-Med (Medical)
- **Paper**: [LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day](https://arxiv.org/abs/2306.00890)
- **HuggingFace**: [microsoft/llava-med-v1.5-mistral-7b](https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b)
- **Dataset**: PMC-15M biomedical image-text pairs
- **Use**: Radiology, pathology, ophthalmology

#### LLaVA-Plus
- **Paper**: [LLaVA-Plus: Learning to Use Tools for Creating Multimodal Agents](https://arxiv.org/abs/2311.05437)
- **Capability**: Tool use — web search, code execution, API calls from visual context

#### LLaVA-Interactive
- **Paper**: [LLaVA-Interactive: An All-in-One Demo for Image Chat, Segmentation, Generation and Editing](https://arxiv.org/abs/2311.00571)
- **Capability**: Combines VQA + SAM segmentation + image generation/editing

#### BakLLaVA
- **HuggingFace**: [SkunkworksAI/BakLLaVA-1](https://huggingface.co/SkunkworksAI/BakLLaVA-1)
- **Base LLM**: Mistral-7B-v0.1 + LLaVA-1.5 training recipe
- **Advantage**: Better language understanding than Vicuna backend

#### ShareGPT4V
- **Paper**: [ShareGPT4V: Improving Large Multi-Modal Models with Better Captions](https://arxiv.org/abs/2311.12793)
- **HuggingFace**: [Lin-Chen/ShareGPT4V-7B](https://huggingface.co/Lin-Chen/ShareGPT4V-7B)
- **Key**: Uses GPT-4V to generate higher-quality captions for training

#### LLaVA-HR (High-Resolution)
- **Paper**: [LLaVA-HR: High-Resolution Large Language and Vision Assistant](https://arxiv.org/abs/2403.03003)
- **Innovation**: Mix-of-Resolution Adaptation (MRA) — dual encoder approach

#### InternLM-XComposer / InternVL (Community)
Architecturally similar to LLaVA, strong community alternatives:
- [InternVL2-8B](https://huggingface.co/OpenGVLab/InternVL2-8B)
- [InternVL2-26B](https://huggingface.co/OpenGVLab/InternVL2-26B)

### 3.5 Version Comparison Table

| Feature | LLaVA 1.0 | LLaVA 1.5 | LLaVA-NeXT |
|---------|-----------|-----------|------------|
| Vision Enc | CLIP ViT-L/14 (224) | CLIP ViT-L/14 (336) | CLIP ViT-L/14 (336+AnyRes) |
| Projection | Linear | MLP (2-layer) | MLP (2-layer) |
| Max Resolution | 224×224 | 336×336 | Dynamic (~1344×1344) |
| Visual Tokens | 256 | 576 | 576–2880 |
| LLM Options | LLaMA/Vicuna 13B | Vicuna 7B/13B | Vicuna/Mistral/Yi/LLaMA-3 |
| Training Data | 158K GPT-4 | 665K (academic + GPT-4) | ~760K |
| OCR Quality | Poor | Moderate | Strong |
| Chart/Doc Understanding | Poor | Moderate | Good |
| Best Use Case | General VQA | General + Academic | Complex reasoning + OCR |

---

## 4. Datasets — Pretraining & Fine-Tuning

### 4.1 Pretraining Datasets (Stage 1 — Vision-Language Alignment)

| Dataset | Size | Description | Link |
|---------|------|-------------|------|
| **CC3M (Conceptual Captions 3M)** | 3.3M | Web-scraped image-caption pairs | [Google](https://ai.google.com/research/ConceptualCaptions/download) |
| **CC595K** | 595K | Filtered subset of CC3M used by LLaVA-1.5 | [liuhaotian/LLaVA-CC3M-Pretrain-595K](https://huggingface.co/datasets/liuhaotian/LLaVA-CC3M-Pretrain-595K) |
| **LAION-400M** | 400M | Large-scale noisy image-text pairs | [LAION](https://laion.ai/blog/laion-400-open-dataset/) |
| **LAION-5B** | 5B | Largest open image-text dataset | [LAION-5B](https://laion.ai/blog/laion-5b/) |
| **COYO-700M** | 700M | High-quality alt-text image pairs | [HuggingFace](https://huggingface.co/datasets/kakaobrain/coyo-700m) |

### 4.2 Instruction Fine-Tuning Datasets (Stage 2)

#### LLaVA-Instruct-158K (Original)
- **Link**: [liuhaotian/LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K)
- **Size**: 158K conversations
- **Source**: GPT-4 generated from COCO image annotations (captions + bounding boxes)
- **Format**: Conversation, Detailed Description, Complex Reasoning
- **Three types**:
  1. **Conversation** (58K): Multi-turn Q&A about an image
  2. **Detail** (23K): Detailed image description tasks
  3. **Complex Reasoning** (77K): In-depth reasoning chains

```json
{
  "id": "000000033471",
  "image": "000000033471.jpg",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nWhat are the colors of the bus in the image?"
    },
    {
      "from": "gpt",
      "value": "The bus in the image is white and blue."
    }
  ]
}
```

#### LLaVA-1.5 Mixed Training Data (665K)
- **Link**: [liuhaotian/LLaVA-Instruct-665K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-665K)
- **Composition**:

| Sub-dataset | Size | Purpose |
|-------------|------|---------|
| LLaVA-Instruct-150K | 150K | General conversation |
| ShareGPT | 40K | General language |
| VQAv2 | 83K | Visual question answering |
| GQA | 72K | Compositional reasoning |
| OKVQA | 9K | Knowledge-based VQA |
| OCR-VQA | 80K | OCR understanding |
| TextVQA | 21K | Text in images |
| RefCOCO | 48K | Grounding / region reference |
| Visual Genome | 86K | Region-level descriptions |
| ShareGPT4V | 100K | GPT-4V quality captions |

### 4.3 Evaluation / Benchmark Datasets

| Dataset | Task | Link |
|---------|------|------|
| **COCO** | VQA, captioning, segmentation | [cocodataset.org](https://cocodataset.org/) |
| **VQAv2** | Binary/open-ended VQA | [visualqa.org](https://visualqa.org/download.html) |
| **GQA** | Compositional scene understanding | [cs.stanford.edu/~dorarad/gqa](https://cs.stanford.edu/~dorarad/gqa/download.html) |
| **MMBench** | Comprehensive multimodal eval | [HuggingFace](https://huggingface.co/datasets/Aeala/ShareGPT4V) |
| **SEED-Bench** | Multimodal evaluation (19K MCQ) | [HuggingFace](https://huggingface.co/datasets/AILab-CVC/SEED-Bench) |
| **LLaVA-Bench (Wild)** | Open-ended real-world tasks | [liuhaotian/LLaVA-Bench](https://huggingface.co/datasets/liuhaotian/LLaVA-Bench-Cot-Instructions) |
| **LLaVA-Bench (COCO)** | In-distribution VQA | From LLaVA repo |
| **TextVQA** | Text recognition in images | [textvqa.org](https://textvqa.org/dataset/) |
| **DocVQA** | Document understanding | [docvqa.org](https://www.docvqa.org/datasets) |
| **ChartQA** | Chart understanding & reasoning | [HuggingFace](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) |
| **ScienceQA** | Multi-modal science exam | [HuggingFace](https://huggingface.co/datasets/derek-thomas/ScienceQA) |
| **MME** | Comprehensive perception+cognition | [GitHub](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation) |
| **POPE** | Object hallucination eval | [HuggingFace](https://huggingface.co/datasets/lmms-lab/POPE) |

### 4.4 Domain-Specific Fine-Tuning Datasets

| Domain | Dataset | Size | Link |
|--------|---------|------|------|
| **Medical** | PMC-15M | 15M | [PMC Open Access](https://www.ncbi.nlm.nih.gov/pmc/tools/openftlist/) |
| **Medical** | VQA-RAD | 3.5K | [HuggingFace](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) |
| **Medical** | PathVQA | 32K | [HuggingFace](https://huggingface.co/datasets/flaviagiammarino/path-vqa) |
| **Medical** | SLAKE | 7K | [GitHub](https://github.com/med-vqa/SLAKE) |
| **Remote Sensing** | RSVQA-LR | 772K | [zenodo](https://zenodo.org/record/6344334) |
| **Remote Sensing** | DOTA-v2 | 11K | [captain-whu.github.io](https://captain-whu.github.io/DOTA/) |
| **Document** | DocVQA | 50K | [docvqa.org](https://www.docvqa.org/) |
| **Chart** | Chart-to-Text | 44K | [HuggingFace](https://huggingface.co/datasets/khhuang/chart-to-text) |
| **Science** | FigureQA | 100K | [HuggingFace](https://huggingface.co/datasets/princeton-nlp/figure-qa) |

---

## 5. Training Pipeline Deep Dive

### 5.1 Two-Stage Training

```
╔══════════════════════════════════════════════════════════╗
║  STAGE 1: Feature Alignment (Pre-training)               ║
║                                                          ║
║  Goal: Teach projection layer to map visual features    ║
║        into LLM's language space                         ║
║                                                          ║
║  Frozen: CLIP encoder + LLM weights                      ║
║  Trainable: Projection layer ONLY                        ║
║                                                          ║
║  Data: CC595K (image-caption pairs)                      ║
║  Duration: ~1 epoch, few hours on A100                   ║
║  Task: "Describe this image briefly" → caption           ║
╚══════════════════════════════════════════════════════════╝
                           │
                           ▼
╔══════════════════════════════════════════════════════════╗
║  STAGE 2: Visual Instruction Tuning (Fine-tuning)        ║
║                                                          ║
║  Goal: Train for instruction following over images       ║
║                                                          ║
║  Frozen: CLIP encoder only                               ║
║  Trainable: Projection layer + LLM (full or LoRA)        ║
║                                                          ║
║  Data: LLaVA-Instruct-665K (mixed)                       ║
║  Duration: ~1 epoch, ~20 hours on 8×A100                 ║
║  Task: Multi-turn visual conversations                   ║
╚══════════════════════════════════════════════════════════╝
```

### 5.2 Conversation Template (Vicuna)

```
System: A chat between a curious user and an artificial intelligence assistant...

USER: <image>
What breed is the dog in this image?
ASSISTANT: The dog appears to be a Golden Retriever. You can identify it by its dense,
water-repellent golden coat, friendly expression, and medium-to-large build.
The breed is known for its gentle temperament and intelligence.
```

### 5.3 Loss Function

Only **response tokens** are supervised (human turns masked):

```python
# Autoregressive cross-entropy on assistant tokens only
loss = cross_entropy(
    logits[:, :-1, :],   # predictions
    labels[:, 1:],        # targets (human turns = -100, ignored)
    ignore_index=-100
)
```

### 5.4 Hardware Requirements

| Model | Full Fine-tune | LoRA Fine-tune | Inference |
|-------|---------------|----------------|-----------|
| 7B | 4×A100 (80GB) | 1×A100 (40GB) | 1×RTX 3090 (24GB) |
| 13B | 8×A100 (80GB) | 2×A100 (40GB) | 2×RTX 3090 |
| 34B | 16×A100 | 4×A100 | 4×RTX 3090 |

---

## 6. All Use Cases

### 6.1 Visual Question Answering (VQA)
Answering free-form questions about images.
```
Input: Image + "How many people are in this image?"
Output: "There are 3 people in the image."
```
**Models**: LLaVA-1.5-7B, LLaVA-NeXT-Mistral-7B  
**Benchmarks**: VQAv2 (80.0%), GQA (63.3%)

### 6.2 Image Captioning
Generate textual descriptions of images.
```
Input: Image + "Describe this image in detail."
Output: Paragraph describing all visual elements, relationships, context
```
**Best model**: LLaVA-NeXT-34B or ShareGPT4V-7B

### 6.3 Document & Receipt Understanding
Extract structured data from documents, invoices, receipts.
```
Input: Photo of receipt + "Extract the total amount and list all items."
Output: JSON with line items, totals, date, merchant name
```
**Best models**: LLaVA-NeXT (strong OCR), DocOwl

### 6.4 Chart & Graph Interpretation
Reason over charts, plots, infographics.
```
Input: Bar chart + "What year had the highest sales and by how much did it exceed 2020?"
Output: Analytical text with numbers extracted from chart
```
**Best model**: LLaVA-NeXT-34B (ChartQA: 70.2%)

### 6.5 Medical Image Analysis
Interpret radiology, pathology, ophthalmology images.
```
Input: Chest X-ray + "Are there any signs of pneumonia in this chest X-ray?"
Output: Findings with localization and confidence
```
**Best models**: LLaVA-Med, Med-LLaVA, BioViL-T  
**Warning**: Not for clinical diagnosis without physician oversight.

### 6.6 Remote Sensing / Satellite Image Analysis
Land use classification, change detection, object detection in aerial imagery.
```
Input: Satellite image + "Identify all water bodies and estimate their area."
Output: Structured analysis of geographic features
```

### 6.7 OCR and Text Extraction
Read text in images, signs, handwriting (printed).
```
Input: Photo of whiteboard + "Transcribe all text visible on the whiteboard."
Output: Verbatim transcription maintaining layout
```
**Best models**: LLaVA-NeXT (TextVQA: 81.6%)

### 6.8 Multi-Image / Video Understanding
Compare multiple frames, analyze video clips.
```
Input: [frame1, frame2, frame3] + "What changed between these frames?"
Output: Temporal description of changes
```
**Models**: LLaVA-NeXT-Video, Video-LLaVA

### 6.9 Spatial Reasoning & Grounding
Identify positions, count objects, understand spatial relationships.
```
Input: Image + "Is the red ball to the left or right of the blue cube?"
Output: Spatial relationship answer with reasoning
```

### 6.10 Code & UI Screenshot Understanding
Analyze UI mockups, code screenshots, error messages.
```
Input: Screenshot of error + "What is causing this error and how do I fix it?"
Output: Explanation + fix
```

### 6.11 Product Recognition & E-commerce
Identify products, read labels, compare items.
```
Input: Product photo + "What is the nutritional information for this food item?"
Output: Extracted nutrition facts
```

### 6.12 Accessibility Tools
Describe images for visually impaired users, generate alt text.
```
Input: Any image + "Describe this image for a visually impaired person."
Output: Detailed, structured scene description
```

### 6.13 Educational Applications
Solve textbook problems, explain diagrams, visual math.
```
Input: Math problem image + "Solve this geometry problem step by step."
Output: Solution with work shown
```
**Best models**: LLaVA + ScienceQA fine-tune (90.92% on ScienceQA)

### 6.14 Security & Surveillance
Describe unusual activity, identify objects in security footage.
```
Input: CCTV frame + "Describe any unusual activity in this image."
Output: Activity description with object details
```

### 6.15 Autonomous Driving & Scene Understanding
Parse road scenes, identify hazards, understand traffic signs.
```
Input: Dashboard camera frame + "What is the driving situation ahead?"
Output: Scene analysis, hazards, recommended action
```

### 6.16 Manufacturing Quality Control
Detect defects in product images on assembly lines.
```
Input: Product inspection image + "Are there any defects or anomalies in this product?"
Output: Defect locations, types, severity
```

---

## 7. Benchmarks & Evaluation

### 7.1 Key Benchmark Results (State of the Art per Version)

| Benchmark | LLaVA-1.0 | LLaVA-1.5-7B | LLaVA-1.5-13B | LLaVA-NeXT-34B |
|-----------|-----------|--------------|----------------|----------------|
| VQAv2 | 76.5 | 78.5 | 80.0 | 83.7 |
| GQA | — | 62.0 | 63.3 | 67.1 |
| TextVQA | — | 58.2 | 61.3 | 81.6 |
| POPE | — | 85.9 | 85.9 | 87.7 |
| MME (Perc.) | — | 1510.7 | 1531.3 | 1631.4 |
| MMBench | — | 64.3 | 67.7 | 79.3 |
| SeedBench | — | 58.6 | 61.6 | 72.6 |
| ChartQA | — | — | — | 70.2 |
| DocVQA | — | — | — | 74.0 |
| ScienceQA | 90.1 | 91.2 | 92.7 | — |

### 7.2 Evaluation Categories (MME)

MME tests 14 perception + 4 cognition tasks:
- **Perception**: Existence, Count, Position, Color, Poster, Celebrity, Scene, Landmark, Artwork, OCR
- **Cognition**: Commonsense, Numerical Calc, Text Translation, Code Reasoning

### 7.3 Running Evaluations

```bash
# Clone evaluation toolkit
git clone https://github.com/haotian-liu/LLaVA
cd LLaVA

# Install
pip install -e ".[train]"

# VQAv2 evaluation
python -m llava.eval.model_vqa \
    --model-path liuhaotian/llava-v1.6-mistral-7b \
    --question-file ./playground/data/eval/vqav2/llava_vqav2_mscoco_test-dev2015.jsonl \
    --image-folder ./playground/data/eval/vqav2/test2015 \
    --answers-file ./playground/data/eval/vqav2/answers/llava-v1.6.jsonl
```

---

## 8. Production Setup

### 8.1 Installation

```bash
# Clone LLaVA
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA

# Python 3.10 recommended
conda create -n llava python=3.10 -y
conda activate llava

# Install with all extras
pip install -e ".[train]"
pip install flash-attn --no-build-isolation  # For FlashAttention-2

# For inference only (lighter install)
pip install "llava @ git+https://github.com/haotian-liu/LLaVA.git"
pip install transformers accelerate pillow requests
```

### 8.2 Quick Inference Test

```python
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, CONVERSATION_TEMPLATES
from llava.conversation import conv_templates
from PIL import Image
import torch
import copy

model_path = "liuhaotian/llava-v1.6-mistral-7b"
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path=model_path,
    model_base=None,
    model_name=get_model_name_from_path(model_path),
    device_map="auto",
    load_4bit=True   # Use 4-bit for memory efficiency
)

image = Image.open("your_image.jpg")
image_tensor = process_images([image], image_processor, model.config)

conv = conv_templates["mistral_instruct"].copy()
conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\nWhat is in this image?")
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()

input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
input_ids = input_ids.unsqueeze(0).to(model.device)

with torch.inference_mode():
    output_ids = model.generate(
        input_ids,
        images=image_tensor.to(dtype=torch.float16, device=model.device),
        image_sizes=[image.size],
        do_sample=False,
        temperature=0,
        max_new_tokens=512,
    )

response = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
print(response)
```

### 8.3 Using Transformers Pipeline (No LLaVA repo needed)

```python
# Works with HuggingFace transformers ≥4.38
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
import torch
from PIL import Image

model_id = "llava-hf/llava-v1.6-mistral-7b-hf"

processor = LlavaNextProcessor.from_pretrained(model_id)
model = LlavaNextForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    load_in_4bit=True,   # BitsAndBytes 4-bit
    device_map="auto"
)

image = Image.open("sample.jpg")
prompt = "[INST] <image>\nWhat is shown in this image? [/INST]"

inputs = processor(prompt, image, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=512)
print(processor.decode(output[0], skip_special_tokens=True))
```

---

## 9. Complex Use Case: Medical Image Analysis System

See `src/` directory for complete production-grade implementation.

### System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│              Medical Image Analysis Pipeline                        │
│                                                                     │
│  ┌──────────────┐   ┌──────────────┐   ┌───────────────────────┐  │
│  │  FastAPI     │──▶│  Queue/Cache │──▶│  LLaVA-NeXT-Med       │  │
│  │  REST API    │   │  Redis/Async │   │  (Mistral-7B base)    │  │
│  └──────────────┘   └──────────────┘   └───────────────────────┘  │
│         │                                          │                │
│         ▼                                          ▼                │
│  ┌──────────────┐                    ┌───────────────────────┐     │
│  │  Validation  │                    │  Structured Output    │     │
│  │  Auth/Rate   │                    │  Parser + Confidence  │     │
│  │  Limiting    │                    │  Scoring              │     │
│  └──────────────┘                    └───────────────────────┘     │
└─────────────────────────────────────────────────────────────────────┘
```

### Files
- `src/inference_engine.py` — Core LLaVA inference with batching
- `src/medical_analyzer.py` — Domain-specific medical analysis
- `src/api_server.py` — FastAPI production server
- `src/image_preprocessor.py` — Image preprocessing pipeline
- `configs/model_config.yaml` — Model configuration
- `tests/test_pipeline.py` — Unit and integration tests

---

## 10. Fine-Tuning LLaVA

### 10.1 LoRA Fine-Tuning (Recommended for <100K samples)

```bash
# Install training dependencies
pip install -e ".[train]"
pip install deepspeed

# Prepare data in LLaVA conversation format
# See: https://github.com/haotian-liu/LLaVA/blob/main/docs/Finetune_Custom_Data.md

# Launch LoRA fine-tuning (single GPU)
deepspeed llava/train/train_mem.py \
    --lora_enable True \
    --lora_r 128 \
    --lora_alpha 256 \
    --mm_projector_lr 2e-5 \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path liuhaotian/llava-v1.5-7b \
    --version v1 \
    --data_path ./data/custom_train.json \
    --image_folder ./data/images \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ./checkpoints/llava-v1.5-7b-lora-custom \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --save_steps 50000 \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --dataloader_num_workers 4 \
    --lazy_preprocess True
```

### 10.2 Data Format for Custom Fine-Tuning

```json
[
  {
    "id": "unique-sample-id-001",
    "image": "relative/path/to/image.jpg",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nAnalyze this chest X-ray and describe any findings."
      },
      {
        "from": "gpt",
        "value": "The chest X-ray demonstrates:\n\n1. **Lungs**: Clear bilateral lung fields without evidence of consolidation, effusion, or pneumothorax.\n2. **Heart**: Normal cardiac silhouette. Cardiothoracic ratio within normal limits at approximately 0.45.\n3. **Mediastinum**: Unremarkable mediastinal contour.\n4. **Bony structures**: No acute osseous abnormality.\n\nIMPRESSION: Normal chest X-ray."
      }
    ]
  }
]
```

### 10.3 PEFT / QLoRA for Low VRAM

```python
from transformers import BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType

# 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# LoRA config
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
```

### 10.4 Merge LoRA Weights After Training

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("liuhaotian/llava-v1.5-7b")

# Load and merge LoRA
model = PeftModel.from_pretrained(base_model, "./checkpoints/lora-adapter")
model = model.merge_and_unload()

# Save merged model
model.save_pretrained("./checkpoints/merged-model")
```

---

## 11. Deployment Patterns

### 11.1 Ollama (Easiest — Local)

```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Pull LLaVA model
ollama pull llava:13b
ollama pull llava:34b

# Run inference
ollama run llava:13b "Describe this image" --img /path/to/image.jpg

# API usage
curl http://localhost:11434/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llava:13b",
    "prompt": "What is in this image?",
    "images": ["<base64_encoded_image>"]
  }'
```

### 11.2 llama.cpp + GGUF (CPU / Edge)

```bash
# Install llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && make

# Download GGUF model
wget https://huggingface.co/mys/ggml_llava-v1.5-7b/resolve/main/ggml-model-q4_k.gguf
wget https://huggingface.co/mys/ggml_llava-v1.5-7b/resolve/main/mmproj-model-f16.gguf

# Run inference
./llava -m ggml-model-q4_k.gguf \
        --mmproj mmproj-model-f16.gguf \
        --image /path/to/image.jpg \
        -p "What is shown in this image?"
```

### 11.3 vLLM (High-Throughput Production)

```python
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

# LLaVA-NeXT supported in vLLM ≥0.4
llm = LLM(
    model="llava-hf/llava-v1.6-mistral-7b-hf",
    max_model_len=8192,
    dtype="bfloat16",
    gpu_memory_utilization=0.85
)

sampling_params = SamplingParams(temperature=0.2, max_tokens=512)
```

### 11.4 TensorRT-LLM (NVIDIA Optimized)

```bash
# Convert to TensorRT-LLM format
python examples/llava/convert_checkpoint.py \
    --model_dir liuhaotian/llava-v1.6-mistral-7b \
    --output_dir ./trt_checkpoints \
    --dtype float16

trtllm-build \
    --checkpoint_dir ./trt_checkpoints \
    --output_dir ./trt_engines \
    --gemm_plugin float16 \
    --max_batch_size 8
```

### 11.5 Docker Deployment

```dockerfile
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y python3.10 python3-pip git

# Install LLaVA
RUN pip install "llava @ git+https://github.com/haotian-liu/LLaVA.git"
RUN pip install fastapi uvicorn transformers accelerate bitsandbytes pillow

COPY src/ /app/src/
WORKDIR /app

EXPOSE 8000
CMD ["uvicorn", "src.api_server:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# Build and run
docker build -t llava-service .
docker run --gpus all -p 8000:8000 -e MODEL_ID=liuhaotian/llava-v1.6-mistral-7b llava-service
```

---

## 12. Resource Links

### Official Resources
| Resource | Link |
|----------|------|
| LLaVA Project Page | https://llava-vl.github.io/ |
| LLaVA GitHub | https://github.com/haotian-liu/LLaVA |
| LLaVA HuggingFace Org | https://huggingface.co/liuhaotian |
| LLaVA-NeXT Blog | https://llava-vl.github.io/blog/2024-01-30-llava-next/ |
| LLaVA Demo | https://llava.hliu.cc/ |

### Papers
| Paper | Link |
|-------|------|
| LLaVA v1 (Visual Instruction Tuning) | https://arxiv.org/abs/2304.08485 |
| LLaVA v1.5 (Improved Baselines) | https://arxiv.org/abs/2310.03744 |
| LLaVA-Med | https://arxiv.org/abs/2306.00890 |
| LLaVA-Plus | https://arxiv.org/abs/2311.05437 |
| LLaVA-Interactive | https://arxiv.org/abs/2311.00571 |
| LLaVA-HR | https://arxiv.org/abs/2403.03003 |
| ShareGPT4V | https://arxiv.org/abs/2311.12793 |
| Video-LLaVA | https://arxiv.org/abs/2311.10122 |

### HuggingFace Models (Quick Reference)
| Model | Link |
|-------|------|
| llava-v1.6-mistral-7b-hf | https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf |
| llava-v1.6-vicuna-13b-hf | https://huggingface.co/llava-hf/llava-v1.6-vicuna-13b-hf |
| llava-v1.6-34b-hf | https://huggingface.co/llava-hf/llava-v1.6-34b-hf |
| llava-v1.5-7b-hf | https://huggingface.co/llava-hf/llava-v1.5-7b-hf |
| llava-v1.5-13b-hf | https://huggingface.co/llava-hf/llava-v1.5-13b-hf |
| LLaVA-Med (Microsoft) | https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b |

### Tutorials & Notebooks
| Resource | Link |
|----------|------|
| HuggingFace LLaVA Tutorial | https://huggingface.co/blog/llava |
| LLaVA Fine-tuning Docs | https://github.com/haotian-liu/LLaVA/blob/main/docs/Finetune_Custom_Data.md |
| LLaVA with Transformers | https://huggingface.co/docs/transformers/model_doc/llava_next |
| LLaVA Colab Notebook | https://colab.research.google.com/github/haotian-liu/LLaVA/blob/main/playground/LLaVA_Llama_2_13B.ipynb |
| LMMS-Eval Leaderboard | https://github.com/EvolvingLMMs-Lab/lmms-eval |
| Ollama LLaVA | https://ollama.com/library/llava |
| LLaVA GGUF Models | https://huggingface.co/mys |
| Awesome-LMMs-Papers | https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models |

### Community Fine-tunes
| Model | Link |
|-------|------|
| BakLLaVA-1 (Mistral base) | https://huggingface.co/SkunkworksAI/BakLLaVA-1 |
| llava-v1.5-7b-lora (GGUF) | https://huggingface.co/TheBloke/llava-v1.5-7B-GGUF |
| llava-v1.5-13b-lora (GGUF) | https://huggingface.co/TheBloke/llava-v1.5-13B-GGUF |

---

## 13. Limitations & Ethics

### Model Limitations

| Limitation | Details |
|------------|---------|
| **Hallucination** | LLaVA can describe objects not present in images (POPE: ~85% accuracy means ~15% hallucination rate) |
| **Resolution** | Older versions struggle with small text and fine details |
| **Spatial Reasoning** | Counting and precise spatial relationships are error-prone |
| **No Video Natively** | Single-frame; Video-LLaVA needed for temporal understanding |
| **Context Length** | Limited by LLM context (typically 2K–4K tokens including visual) |
| **Language Bias** | Predominantly English; multilingual performance varies |
| **Temporal Knowledge** | Static training data; no web access |

### Ethical Considerations

- **Medical Use**: LLaVA-Med outputs are NOT clinical diagnoses. Always require physician review.
- **Bias**: Training on LAION/COCO inherits societal biases present in internet images.
- **Privacy**: Do not process images containing PII without appropriate consent and anonymization.
- **Deepfakes**: Not designed to detect, and can potentially describe manipulated images as real.
- **Surveillance**: Deployment in surveillance systems raises significant ethical concerns.
- **Accessibility**: Intended to assist, not replace, domain experts.

### Responsible Use Checklist
- [ ] Validate outputs before acting on them in high-stakes domains
- [ ] Add confidence scoring and uncertainty quantification
- [ ] Implement rate limiting and audit logging
- [ ] Test for demographic bias in your domain
- [ ] Do not use for legally binding decisions without human oversight
- [ ] Comply with GDPR/data protection laws when processing personal images

---

*Generated for educational and research purposes. Always cite original papers when using LLaVA in academic work.*

```bibtex
@misc{liu2023llava,
  title={Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Wu, Qingyang and Lee, Yong Jae},
  journal={NeurIPS},
  year={2023}
}

@misc{liu2023improvedllava,
  title={Improved Baselines with Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Li, Yuheng and Lee, Yong Jae},
  year={2023},
  eprint={2310.03744},
  archivePrefix={arXiv}
}
```

---

## 14. HuggingFace Transformers API — Complete Reference

> Source: Official HuggingFace Transformers Documentation  
> Covers: `llava`, `llava_next`, `llava_next_video`, `llava_onevision`

This section documents the complete HuggingFace Transformers API for all four officially supported LLaVA model families, including class signatures, parameters, forward method inputs/outputs, and working code examples.

---

### 14.1 LLaVA (v1.5 — `transformers.models.llava`)

> Released: 2023-04-17 | Added to Transformers: 2023-12-07  
> Supports: PyTorch ⚡ FlashAttention-2 ⚡ SDPA  
> HuggingFace Docs: https://huggingface.co/docs/transformers/model_doc/llava

#### Overview

<cite index="2-1">LLaVA is an open-source chatbot trained by fine-tuning LLaMA/Vicuna on GPT-generated multimodal instruction-following data. It is an auto-regressive language model, based on the transformer architecture — in other words, it is a multi-modal version of LLMs fine-tuned for chat and instructions.</cite>

<cite index="2-1">The abstract from the improved baselines paper states: "Large multimodal models (LMM) have recently shown encouraging progress with visual instruction tuning. In this note, we show that the fully-connected vision-language cross-modal connector in LLaVA is surprisingly powerful and data-efficient. With simple modifications to LLaVA, namely, using CLIP-ViT-L-336px with an MLP projection and adding academic-task-oriented VQA data with simple response formatting prompts, we establish stronger baselines that achieve state-of-the-art across 11 benchmarks. Our final 13B checkpoint uses merely 1.2M publicly available data, and finishes full training in ∼1 day on a single 8-A100 node."</cite>

#### Usage Tips

<cite index="2-1">Users are advised to use `padding_side="left"` when computing batched generation as it leads to more accurate results. Simply make sure to call `processor.tokenizer.padding_side = "left"` before generating.</cite>

<cite index="2-1">LLaVA models after release v4.46 will raise warnings about adding `processor.patch_size`, `processor.num_additional_image_tokens`, and `processor.vision_feature_select_strategy`. It is strongly recommended to add these attributes to the processor if you own the model checkpoint. Adding these attributes means that LLaVA will try to infer the number of image tokens required per image and expand the text with as many `<image>` placeholders as there will be tokens — usually around 500 tokens per image.</cite>

#### Prompt Templates

<cite index="2-1">Each checkpoint is trained with a specific prompt format, depending on the underlying large language model backbone. You must construct a conversation history — passing a plain string won't work. Each message should be a dictionary with `"role"` and `"content"` keys. The `"content"` should be a list of dictionaries for different modalities like `"text"` and `"image"`.</cite>

<cite index="2-1">The `llava-1.5` models require the following format: `"USER: <image>\n<prompt> ASSISTANT:"`. For multiple turns: `"USER: <image>\n<prompt1> ASSISTANT: <answer1></s>USER: <prompt2> ASSISTANT:"`</cite>

#### Key Classes

**`LlavaConfig`** — Configuration class. Key parameters:
- `vision_config` — Vision backbone config (CLIP)
- `text_config` — Language model config (Llama/Vicuna)
- `image_token_index` (default: 32000) — Placeholder token index for images
- `image_seq_length` (default: 576) — Sequence length of one image embedding
- `projector_hidden_act` (default: `"gelu"`) — MLP projector activation
- `vision_feature_select_strategy` — `"default"` (removes CLS) or `"full"` (keeps all)
- `vision_feature_layer` (default: -2) — Which CLIP layer to extract features from
- `multimodal_projector_bias` (default: True) — Whether to use bias in MLP projector

**`LlavaProcessor`** — Wraps `LlavaImageProcessor` + tokenizer. Parameters:
- `image_processor` — Required `LlavaImageProcessor` instance
- `tokenizer` — Required tokenizer instance
- `patch_size` — Patch size from the vision tower
- `vision_feature_select_strategy` — Should match model config
- `image_token` (default: `"<image>"`) — Special token for image location
- `num_additional_image_tokens` (default: 0) — Extra tokens like CLS (+1 if backbone has CLS)

**`LlavaForConditionalGeneration`** — Main generation class. Forward method accepts:
- `input_ids` — Token indices `(batch_size, sequence_length)`
- `pixel_values` — Image tensors `(batch_size, num_channels, image_size, image_size)`
- `attention_mask` — Padding mask
- `labels` — For training loss computation (masked at -100)
- `logits_to_keep` — Memory optimization: compute logits only for last N tokens

Returns `LlavaCausalLMOutputWithPast` with `loss`, `logits`, `past_key_values`, `hidden_states`, `attentions`, `image_hidden_states`.

#### Single Input Inference

```python
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

model = LlavaForConditionalGeneration.from_pretrained(
    "llava-hf/llava-1.5-7b-hf", device_map="auto"
)
processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": "https://www.ilankelman.org/stopsigns/australia.jpg"},
            {"type": "text", "text": "What is shown in this image?"},
        ],
    },
]

inputs = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device, torch.float16)

generate_ids = model.generate(**inputs, max_new_tokens=30)
processor.batch_decode(generate_ids, skip_special_tokens=True)
```

#### Batched Inference

```python
# Prepare a batch of two prompts
conversation_1 = [{"role": "user", "content": [
    {"type": "image", "url": "https://www.ilankelman.org/stopsigns/australia.jpg"},
    {"type": "text", "text": "What is shown in this image?"},
]}]

conversation_2 = [{"role": "user", "content": [
    {"type": "image", "url": "http://images.cocodataset.org/val2017/000000039769.jpg"},
    {"type": "text", "text": "What is shown in this image?"},
]}]

inputs = processor.apply_chat_template(
    [conversation_1, conversation_2],
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    padding=True,
    return_tensors="pt"
).to(model.device, torch.float16)

generate_ids = model.generate(**inputs, max_new_tokens=30)
processor.batch_decode(generate_ids, skip_special_tokens=True)
```

#### Flash Attention 2

```python
# pip install flash-attn --no-build-isolation
model = LlavaForConditionalGeneration.from_pretrained(
    "llava-hf/llava-1.5-7b-hf",
    attn_implementation="flash_attention_2",
    torch_dtype=torch.float16,
    device_map="auto"
)
```

#### Reproducing Original Implementation

```python
# Must set do_pad=True to match original logits exactly
from transformers import LlavaImageProcessor
image_processor = LlavaImageProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf", do_pad=True)
```

#### Available HF Checkpoints (LLaVA v1.5)

| Model | HuggingFace ID |
|-------|---------------|
| LLaVA-1.5-7B | `llava-hf/llava-1.5-7b-hf` |
| LLaVA-1.5-13B | `llava-hf/llava-1.5-13b-hf` |

---

### 14.2 LLaVA-NeXT (v1.6 — `transformers.models.llava_next`)

> Contributed to Transformers: 2024-03-20  
> Supports: ⚡ FlashAttention-2 ⚡ SDPA  
> HuggingFace Docs: https://huggingface.co/docs/transformers/model_doc/llava_next  
> HF Collection: https://huggingface.co/collections/llava-hf/llava-next-65f75c4afac77fd37dbbe6cf

#### Overview

<cite index="1-1">LLaVA-NeXT improves on LLaVA by increasing the input image resolution by 4x more pixels and supporting 3 aspect ratios (up to 672×672, 336×1344, 1344×336) to better grasp visual details. It is also trained on an improved visual instruction tuning dataset covering more scenarios and applications to improve OCR and common sense reasoning.</cite>

#### Usage Tips

<cite index="1-1">Set `padding_side="left"` during batched generation for more accurate results: `processor.tokenizer.padding_side = "left"`. LLaVA-NeXT uses different numbers of patches for images and pads the inputs inside the modeling code — the default setting is left-padding if the model is in `eval()` mode, otherwise it is right-padding.</cite>

<cite index="1-1">LLaVA models after v4.46 raise warnings about adding `processor.patch_size`, `processor.num_additional_image_tokens`, and `processor.vision_feature_select_strategy`. Adding these attributes means LLaVA will try to infer the number of image tokens required per image. There are usually ~500 tokens per image, so make sure the text is not truncated as this will cause a failure when merging the embeddings. The `num_additional_image_tokens` should be `1` if the vision backbone adds a CLS token or `0` if nothing extra is added.</cite>

#### `LlavaNextConfig` Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `vision_config` | — | Vision backbone config object/dict |
| `text_config` | — | LLM backbone config object/dict |
| `image_token_index` | 32000 | Placeholder token ID for images |
| `projector_hidden_act` | `"gelu"` | MLP projector activation |
| `vision_feature_select_strategy` | `"default"` | `"default"` removes CLS; `"full"` keeps all tokens |
| `vision_feature_layer` | -2 | Layer index(es) to extract visual features from |
| `multimodal_projector_bias` | True | Whether MLP uses bias |
| `image_grid_pinpoints` | `[[336,672],[672,336],[672,672],[1008,336],[336,1008]]` | AnyRes resolution grid |
| `image_seq_length` | 576 | Sequence length per image embedding |

#### `LlavaNextProcessor` Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image_processor` | required | `LlavaNextImageProcessor` instance |
| `tokenizer` | required | Tokenizer instance |
| `patch_size` | optional | Patch size from vision tower |
| `vision_feature_select_strategy` | optional | Must match model config |
| `image_token` | `"<image>"` | Special image placeholder token |
| `num_additional_image_tokens` | 0 | Extra tokens (e.g., CLS = 1) |

#### `LlavaNextForConditionalGeneration` Forward Parameters

| Parameter | Shape | Description |
|-----------|-------|-------------|
| `input_ids` | `(B, seq_len)` | Token indices |
| `pixel_values` | `(B, C, H, W)` | Image pixel tensors from `LlavaNextImageProcessor` |
| `image_sizes` | `(B, 2)` | Original image (height, width) for each sample |
| `attention_mask` | `(B, seq_len)` | Padding mask (1=attend, 0=ignore) |
| `position_ids` | `(B, seq_len)` | Position indices |
| `past_key_values` | `Cache` | KV cache for faster sequential decoding |
| `labels` | `(B, seq_len)` | Training targets (-100 = ignore) |
| `logits_to_keep` | int | Compute logits only for last N tokens (memory saving) |
| `vision_feature_layer` | int/list | Override config's layer selection |
| `vision_feature_select_strategy` | str | Override config's feature strategy |

Returns `LlavaNextCausalLMOutputWithPast`:
- `loss` — Cross-entropy loss (when labels provided)
- `logits` — `(B, seq_len, vocab_size)` pre-softmax scores
- `past_key_values` — KV cache for next decode step
- `hidden_states` — All layer hidden states (optional)
- `attentions` — Attention weights (optional)
- `image_hidden_states` — `(B*num_patches, num_images, seq_len, hidden_size)` visual embeddings after projection

#### Pipeline Usage (Simplest)

```python
from transformers import pipeline

pipe = pipeline(
    task="image-text-to-text",
    model="llava-hf/llava-v1.6-mistral-7b-hf",
    device=0,
)
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"},
            {"type": "text", "text": "Describe this image."},
        ]
    }
]
pipe(text=messages, max_new_tokens=20, return_full_text=False)
```

#### AutoModel Usage with 4-bit Quantization

```python
import requests
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4"
)

processor = AutoProcessor.from_pretrained("llava-hf/llava-v1.6-mistral-7b-hf")
model = AutoModelForImageTextToText.from_pretrained(
    "llava-hf/llava-v1.6-mistral-7b-hf",
    quantization_config=quant_config,
    device_map="auto"
)

url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/model_doc/llava_next_ocr.png"
image = Image.open(requests.get(url, stream=True).raw)

conversation = [{"role": "user", "content": [
    {"type": "image"},
    {"type": "text", "text": "What does this chart show?"},
]}]
prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
inputs = processor(image, prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=100)
print(processor.decode(output[0], skip_special_tokens=True))
```

#### Multi-Image Inference

```python
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

processor = LlavaNextProcessor.from_pretrained("llava-hf/llava-v1.6-mistral-7b-hf")
model = LlavaNextForConditionalGeneration.from_pretrained(
    "llava-hf/llava-v1.6-mistral-7b-hf", device_map="auto"
)

conversation = [
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": "Compare these two images and describe the differences."}
    ]}
]
prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
inputs = processor([image1, image2], prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=100)
```

#### `pack_image_features` Method

This method reshapes, unpads, and packs tile features for AnyRes images:
- `image_features` — list of tensors `(num_patches, image_length, embed_dim)` per image
- `image_sizes` — actual image dimensions `(num_images, 2)`
- `vision_feature_select_strategy` — feature selection strategy
- `image_newline` — newline embedding vector `(embed_dim,)`

#### Available HF Checkpoints (LLaVA-NeXT)

| Model | HuggingFace ID |
|-------|---------------|
| LLaVA-NeXT Mistral-7B | `llava-hf/llava-v1.6-mistral-7b-hf` |
| LLaVA-NeXT Vicuna-7B | `llava-hf/llava-v1.6-vicuna-7b-hf` |
| LLaVA-NeXT Vicuna-13B | `llava-hf/llava-v1.6-vicuna-13b-hf` |
| LLaVA-NeXT Yi-34B | `llava-hf/llava-v1.6-34b-hf` |

---

### 14.3 LLaVA-NeXT-Video (`transformers.models.llava_next_video`)

> Released: 2024-05-31 | Added to Transformers: 2024-06-26  
> Supports: PyTorch ⚡ FlashAttention-2 ⚡ SDPA  
> HuggingFace Docs: https://huggingface.co/docs/transformers/model_doc/llava_next_video

#### Overview

<cite index="3-1">The LLaVA-NeXT-Video model was proposed in "LLaVA-NeXT: A Strong Zero-shot Video Understanding Model." LLaVA-NeXT-Video improves upon LLaVA-NeXT by fine-tuning on a mix of video and image datasets, increasing the model's performance on videos.</cite>

<cite index="3-1">LLaVA-NeXT surprisingly has strong performance in understanding video content in zero-shot fashion with the AnyRes technique. The AnyRes technique naturally represents a high-resolution image into multiple images — this technique is naturally generalizable to represent videos because videos can be considered as a set of frames. The current version of LLaVA-NeXT-Video makes use of AnyRes and trains with supervised fine-tuning (SFT) on top of LLaVA-NeXT on video data to achieve better video understanding capabilities.</cite>

Key capabilities (from the blog):
- **Zero-shot video representation** via AnyRes: first model to demonstrate strong zero-shot modality transfer (image → video).
- **Length generalization**: linear scaling technique enables handling videos beyond the LLM max token limit.
- **DPO alignment**: LLaVA-Next-Video-DPO aligns model responses with AI feedback using direct preference optimization, showing significant performance boost.
- **Efficient deployment**: SGLang integration enables 5× faster video inference.

#### `LlavaNextVideoConfig` — Additional Parameters vs. LLaVA-NeXT

| Parameter | Default | Description |
|-----------|---------|-------------|
| `video_token_index` | 32000 | Placeholder token for video |
| `image_token_index` | 32001 | Placeholder token for image (note: swapped vs. image-only model) |
| `spatial_pool_mode` | `"average"` | Video pooling: `"average"`, `"max"`, or `"conv"` |
| `spatial_pool_stride` | 2 | Stride for spatial pooling of video features |
| `video_seq_length` | 288 | Sequence length of one video frame embedding (vs. 576 for image) |
| `image_seq_length` | 576 | Sequence length of one image embedding |

#### `LlavaNextVideoProcessor` Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `video_processor` | required | `LlavaNextVideoVideoProcessor` instance |
| `image_processor` | required | `LlavaNextImageProcessor` instance |
| `tokenizer` | required | Tokenizer |
| `video_token` | `"<video>"` | Special token for video location |
| `image_token` | `"<image>"` | Special token for image location |
| `num_additional_image_tokens` | 0 | Extra tokens from backbone |

#### `LlavaNextVideoForConditionalGeneration` — Additional Forward Parameters

| Parameter | Shape | Description |
|-----------|-------|-------------|
| `pixel_values` | `(B, C, H, W)` | Image pixel values |
| `pixel_values_videos` | `(B, num_frames, C, H, W)` | Video frame pixel values |
| `image_sizes` | `(B, 2)` | Original image sizes |

Output adds:
- `video_hidden_states` — `(B*num_frames, num_videos, seq_len, hidden_size)` video embeddings after projection

#### Chat Template Format

```python
from transformers import LlavaNextVideoProcessor

processor = LlavaNextVideoProcessor.from_pretrained("llava-hf/LLaVA-NeXT-Video-7B-hf")

conversation = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "A chat between a curious human and an AI assistant..."}],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What's shown in this image?"},
            {"type": "image"},
        ],
    },
    {"role": "assistant", "content": [{"type": "text", "text": "This image shows a red stop sign."}]},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Why is this video funny?"},
            {"type": "video"},
        ],
    },
]
text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
```

#### Single Media Mode Inference

```python
from huggingface_hub import hf_hub_download
from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor

model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    "llava-hf/LLaVA-NeXT-Video-7B-hf", device_map="auto"
)
processor = LlavaNextVideoProcessor.from_pretrained("llava-hf/LLaVA-NeXT-Video-7B-hf")

video_path = hf_hub_download(
    repo_id="raushan-testing-hf/videos-test",
    filename="sample_demo_1.mp4",
    repo_type="dataset"
)

conversation = [{"role": "user", "content": [
    {"type": "text", "text": "Why is this video funny?"},
    {"type": "video", "path": video_path},
]}]

# num_frames=8: uniformly sample 8 frames from the video
inputs = processor.apply_chat_template(
    conversation,
    num_frames=8,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device)

out = model.generate(**inputs, max_new_tokens=60)
processor.batch_decode(out, skip_special_tokens=True)
```

#### Mixed Media Mode (Image + Video)

```python
conversation = [
    {"role": "user", "content": [
        {"type": "text", "text": "How many cats are there in the image?"},
        {"type": "image", "url": "http://images.cocodataset.org/val2017/000000039769.jpg"},
    ]},
    {"role": "assistant", "content": [{"type": "text", "text": "There are two cats"}]},
    {"role": "user", "content": [
        {"type": "text", "text": "Why is this video funny?"},
        {"type": "video", "path": video_path},
    ]},
]
inputs = processor.apply_chat_template(
    conversation, num_frames=8, add_generation_prompt=True,
    tokenize=True, return_dict=True, padding=True, return_tensors="pt"
).to(model.device)
generate_ids = model.generate(**inputs, max_length=50)
```

#### 4-bit Quantization for Memory Efficiency

```python
from transformers import LlavaNextVideoForConditionalGeneration, BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    "llava-hf/LLaVA-NeXT-Video-7B-hf",
    quantization_config=quantization_config,
    device_map="auto"
)
```

#### Flash Attention 2

```python
model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    "llava-hf/LLaVA-NeXT-Video-7B-hf",
    attn_implementation="flash_attention_2",
    device_map="auto"
)
```

#### `get_video_features` Method

Obtains video last hidden states from the vision tower and applies multimodal projection:
- `pixel_values` — `(B, num_frames, C, H, W)` video tensors
- `vision_feature_layer` — Layer index for feature extraction
- `vision_feature_select_strategy` — `"default"` or `"full"`

#### Available HF Checkpoints (LLaVA-NeXT-Video)

| Model | HuggingFace ID |
|-------|---------------|
| LLaVA-NeXT-Video-7B | `llava-hf/LLaVA-NeXT-Video-7B-hf` |
| LLaVA-NeXT-Video-7B-DPO | `llava-hf/LLaVA-NeXT-Video-7B-DPO-hf` |
| LLaVA-NeXT-Video-34B | `llava-hf/LLaVA-NeXT-Video-34B-hf` |
| LLaVA-NeXT-Video-34B-DPO | `llava-hf/LLaVA-NeXT-Video-34B-DPO-hf` |

---

### 14.4 LLaVA-OneVision (`transformers.models.llava_onevision`)

> Released: 2024-08-06 | Added to Transformers: 2024-09-05  
> Supports: PyTorch ⚡ FlashAttention-2 ⚡ SDPA  
> Paper: https://huggingface.co/papers/2408.03326  
> HuggingFace Docs: https://huggingface.co/docs/transformers/model_doc/llava_onevision

#### Overview

<cite index="4-1">LLaVA-OneVision is a Vision-Language Model that can generate text conditioned on one or several images or videos. The model consists of a SigLIP vision encoder and a Qwen2 language backbone. The images are processed with the anyres-9 technique where the image is split into 9 patches to better process high resolution images and capture as much detail as possible. However, videos are pooled to a total sequence length of 196 tokens per frame for more memory-efficient computation. LLaVA-OneVision is available in three sizes: 0.5B, 7B and 72B.</cite>

<cite index="4-1">The paper abstract states: "We present LLaVA-OneVision, a family of open large multimodal models developed by consolidating our insights into data, models, and visual representations in the LLaVA-NeXT blog series. Our experimental results demonstrate that LLaVA-OneVision is the first single model that can simultaneously push the performance boundaries of open LMMs in three important computer vision scenarios: single-image, multi-image, and video scenarios. Importantly, the design of LLaVA-OneVision allows strong transfer learning across different modalities/scenarios, yielding new emerging capabilities."</cite>

#### Key Architectural Differences from LLaVA-NeXT

| Component | LLaVA-NeXT | LLaVA-OneVision |
|-----------|-----------|-----------------|
| Vision Encoder | CLIP ViT-L/14 | **SigLIP** |
| LLM Backbone | Vicuna / Mistral / Yi | **Qwen2** |
| Image Tiling | AnyRes (up to 6 tiles) | **anyres-9** (9 patches) |
| Video Tokens | N/A (image-only) | 196 tokens/frame |
| Model Sizes | 7B, 13B, 34B | **0.5B, 7B, 72B** |
| Multi-image | Limited | Strong (dedicated "-ov" checkpoints) |

#### `LlavaOnevisionConfig` Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `vision_config` | — | SigLIP vision backbone config |
| `text_config` | — | Qwen2 LLM config |
| `image_token_index` | 151646 | Image placeholder token |
| `video_token_index` | 151647 | Video placeholder token |
| `vision_feature_select_strategy` | `"full"` | Note: default is `"full"` (not `"default"` like other LLaVA variants) |
| `vision_feature_layer` | -1 | Last layer features (note: -1, not -2) |
| `vision_aspect_ratio` | `"anyres_max_9"` | Tiling strategy with up to 9 patches |
| `image_grid_pinpoints` | See config | Supported resolution grid |

#### `LlavaOnevisionProcessor` Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image_processor` | required | `LlavaOnevisionImageProcessor` |
| `tokenizer` | required | Qwen2-compatible tokenizer |
| `video_processor` | required | `LlavaOnevisionVideoProcessor` |
| `num_image_tokens` | optional | Tokens per image from vision tower |
| `vision_feature_select_strategy` | optional | Feature strategy |
| `image_token` | `"<image>"` | Image placeholder |
| `video_token` | `"<video>"` | Video placeholder |
| `vision_aspect_ratio` | `"anyres_max_9"` | Aspect ratio for image processing |

#### `LlavaOnevisionProcessor.__call__` Returns

`BatchFeature` with fields:
- `input_ids` — Token IDs
- `attention_mask` — Attention mask
- `pixel_values` — Image pixel tensors (when images provided)
- `pixel_values_videos` — Video frame tensors (when videos provided)
- `image_sizes` — Original image dimensions for unpadding

#### `LlavaOnevisionModel.forward` — Additional Parameters

| Parameter | Shape | Description |
|-----------|-------|-------------|
| `pixel_values_videos` | `(B, num_frames, C, H, W)` | Video pixel tensors |
| `image_sizes_videos` | `(B, frames, 2)` | Frame sizes in video |
| `vision_aspect_ratio` | str | Override aspect ratio (default: `"anyres_max_9"`) |
| `batch_num_images` | `LongTensor` | Number of images per sample in batch |

Output includes both `image_hidden_states` and `video_hidden_states`.

#### Single Image Inference

```python
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
import torch

processor = AutoProcessor.from_pretrained("llava-hf/llava-onevision-qwen2-7b-ov-hf")
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    dtype=torch.float16,
    device_map="auto"
)

url = "https://github.com/haotian-liu/LLaVA/blob/1a91fc274d7c35a9b50b3cb29c4247ae5837ce39/images/llava_v1_5_radar.jpg?raw=true"
conversation = [{"role": "user", "content": [
    {"type": "image", "url": url},
    {"type": "text", "text": "What is shown in this image?"},
]}]

inputs = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device, torch.float16)

output = model.generate(**inputs, max_new_tokens=100)
print(processor.decode(output[0], skip_special_tokens=True))
```

#### Multi-Image Inference (Batched — Use "-ov" suffix checkpoints)

```python
# For multi-image cases, use nested lists of images to avoid excessive memory from patchification
conversation_1 = [
    {"role": "user", "content": [
        {"type": "image", "url": "https://www.ilankelman.org/stopsigns/australia.jpg"},
        {"type": "text", "text": "What is shown in this image?"},
    ]},
    {"role": "assistant", "content": [{"type": "text", "text": "There is a red stop sign."}]},
    {"role": "user", "content": [
        {"type": "image", "url": "http://images.cocodataset.org/val2017/000000039769.jpg"},
        {"type": "text", "text": "What about this image? How many cats do you see?"},
    ]},
]
conversation_2 = [{"role": "user", "content": [
    {"type": "image", "url": "https://huggingface.co/microsoft/kosmos-2-patch14-224/resolve/main/snowman.jpg"},
    {"type": "text", "text": "What is shown in this image?"},
]}]

inputs = processor.apply_chat_template(
    [conversation_1, conversation_2],
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    padding=True,
    padding_side="left",
    return_tensors="pt",
).to(model.device, torch.float16)

generate_ids = model.generate(**inputs, max_new_tokens=30)
processor.batch_decode(generate_ids, skip_special_tokens=True)
```

#### Video Inference

```python
from huggingface_hub import hf_hub_download

video_path = hf_hub_download(
    repo_id="raushan-testing-hf/videos-test",
    filename="sample_demo_1.mp4",
    repo_type="dataset"
)
conversation = [{"role": "user", "content": [
    {"type": "video", "path": video_path},
    {"type": "text", "text": "Why is this video funny?"},
]}]

inputs = processor.apply_chat_template(
    conversation,
    num_frames=8,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device, torch.float16)

out = model.generate(**inputs, max_new_tokens=60)
processor.batch_decode(out, skip_special_tokens=True)
```

#### Quantization (4-bit / 8-bit)

```python
from transformers import LlavaOnevisionForConditionalGeneration, BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    quantization_config=quantization_config,
    device_map="auto"
)
```

#### Flash Attention 2

```python
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    dtype=torch.float16,
    use_flash_attention_2=True
).to(0)
```

#### `pack_image_features` Method

Handles the anyres-9 tiling by reshaping, unpadding, and packing tile features:
- `image_features` — list of `(num_patches, image_length, embed_dim)` tensors
- `image_sizes` — actual image dimensions `(num_images, 2)`
- `image_newline` — newline embedding `(embed_dim,)`
- `vision_aspect_ratio` — aspect ratio used (default: `"anyres_max_9"`)

#### Available HF Checkpoints (LLaVA-OneVision)

| Model | HuggingFace ID | Notes |
|-------|---------------|-------|
| OV-0.5B (SI) | `llava-hf/llava-onevision-qwen2-0.5b-si-hf` | Single-image |
| OV-0.5B (OV) | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` | Multi-image + video |
| OV-7B (SI) | `llava-hf/llava-onevision-qwen2-7b-si-hf` | Single-image |
| OV-7B (OV) | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | Multi-image + video |
| OV-72B (OV) | `llava-hf/llava-onevision-qwen2-72b-ov-hf` | Full capability |

> **Note**: Use `-si-hf` checkpoints for single-image tasks and `-ov-hf` checkpoints for multi-image or video tasks. The `-ov-hf` variants support cross-scenario transfer.

---

### 14.5 Side-by-Side API Comparison

| Aspect | LLaVA (v1.5) | LLaVA-NeXT | LLaVA-NeXT-Video | LLaVA-OneVision |
|--------|-------------|-----------|-----------------|-----------------|
| Config class | `LlavaConfig` | `LlavaNextConfig` | `LlavaNextVideoConfig` | `LlavaOnevisionConfig` |
| Model class | `LlavaForConditionalGeneration` | `LlavaNextForConditionalGeneration` | `LlavaNextVideoForConditionalGeneration` | `LlavaOnevisionForConditionalGeneration` |
| Processor class | `LlavaProcessor` | `LlavaNextProcessor` | `LlavaNextVideoProcessor` | `LlavaOnevisionProcessor` |
| Image processor | `LlavaImageProcessor` | `LlavaNextImageProcessor` | `LlavaNextImageProcessor` | `LlavaOnevisionImageProcessor` |
| Video processor | ❌ | ❌ | `LlavaNextVideoVideoProcessor` | `LlavaOnevisionVideoProcessor` |
| Vision backbone | CLIP ViT-L/14 | CLIP ViT-L/14 | CLIP ViT-L/14 | **SigLIP** |
| LLM backbone | Vicuna/LLaMA | Vicuna/Mistral/Yi/LLaMA-3 | Vicuna/Mistral | **Qwen2** |
| `vision_feature_layer` default | -2 | -2 | -2 | **-1** |
| `vision_feature_select_strategy` default | `"default"` | `"default"` | `"default"` | **`"full"`** |
| Max resolution | 336×336 | ~1344×1344 (AnyRes) | ~1344×1344 | ~anyres-9 tiling |
| Video support | ❌ | ❌ | ✅ | ✅ |
| Multi-image native | ❌ | Limited | Mixed | ✅ (strong) |
| `pixel_values_videos` param | ❌ | ❌ | ✅ | ✅ |
| `image_sizes` param | Optional | Required | Required | Required |
| `batch_num_images` param | ❌ | ❌ | ❌ | ✅ |
| `spatial_pool_*` params | ❌ | ❌ | ✅ | ❌ |
| `vision_aspect_ratio` param | ❌ | ❌ | ❌ | ✅ |
| FlashAttention-2 | ✅ | ✅ | ✅ | ✅ |
| SDPA | ✅ | ✅ | ✅ | ✅ |
| 4-bit bitsandbytes | ✅ | ✅ | ✅ | ✅ |

---

### 14.6 Common Patterns Across All Variants

#### Always use `apply_chat_template` (not raw strings)

```python
# CORRECT — works across all variants
inputs = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
)

# WRONG — raw string won't work reliably
prompt = "<image>\nWhat is this?"
```

#### Left-padding for batched generation

```python
# Required before batched generation for all LLaVA variants
processor.tokenizer.padding_side = "left"
```

#### Processor attribute setup (v4.46+ warning fix)

```python
processor.patch_size = model.config.vision_config.patch_size
processor.vision_feature_select_strategy = model.config.vision_feature_select_strategy
# Set to 1 if CLIP adds CLS token, 0 otherwise
processor.num_additional_image_tokens = 1  # or 0 depending on backbone
```

#### KV Cache for faster decoding

```python
# All variants support Cache-based KV caching
output = model.generate(
    **inputs,
    max_new_tokens=512,
    use_cache=True  # default True; reuses past_key_values
)
```

#### Memory-efficient logits

```python
# Only compute logits for last N tokens (saves GPU memory)
output = model.generate(
    **inputs,
    logits_to_keep=1  # Only last token needed for generation
)
```

