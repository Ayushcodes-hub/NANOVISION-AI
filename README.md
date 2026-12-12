# 🔬 NANOVISION-AI
## AI-Powered Semiconductor & PCB Defect Inspection Intelligence

<p align="center">
  <strong>SEEING DEFECTS. ENGINEERING PRECISION.</strong>
  <br/>
  An intelligent computer vision platform for PCB defect detection, localization, visual analysis, and semiconductor inspection research.
</p>

<p align="center">
  <a href="https://github.com/Ayushcodes-hub/NANOVISION-AI">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository"/>
  </a>
  <a href="https://github.com/Ayushcodes-hub/NANOVISION-AI/issues">
    <img src="https://img.shields.io/badge/Report-Issue-E05D44?style=for-the-badge&logo=github" alt="Report Issue"/>
  </a>
  <a href="https://github.com/Ayushcodes-hub/NANOVISION-AI/fork">
    <img src="https://img.shields.io/badge/Fork-Project-8957E5?style=for-the-badge&logo=github" alt="Fork Project"/>
  </a>
  <a href="https://github.com/Ayushcodes-hub/NANOVISION-AI">
    <img src="https://img.shields.io/badge/Explore-Source%20Code-0A7EA4?style=for-the-badge&logo=visualstudiocode" alt="Explore Source Code"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/DINOv2-Vision%20Transformer-2563EB?style=flat-square"/>
  <img src="https://img.shields.io/badge/DETR-Object%20Detection-7B61FF?style=flat-square"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?style=flat-square&logo=react&logoColor=black"/>
  <img src="https://img.shields.io/badge/Vite-Build%20Tool-646CFF?style=flat-square&logo=vite&logoColor=white"/>
  <img src="https://img.shields.io/badge/Groq-Vision%20AI-F55036?style=flat-square"/>
  <img src="https://img.shields.io/badge/Supabase-Database%20%26%20Storage-3FCF8E?style=flat-square&logo=supabase&logoColor=white"/>
</p>

---

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-technology-stack">Tech Stack</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-api-reference">API</a> •
  <a href="#-research-roadmap">Roadmap</a>
</p>

---

# 🌐 Overview

**NANOVISION-AI** is an AI-powered semiconductor and printed circuit board (PCB) inspection platform that explores the use of advanced deep learning and transformer-based computer vision for identifying manufacturing defects.

Electronic circuits contain extremely detailed structures, including copper traces, conductive pathways, drilled holes, solder connections, and semiconductor components. Small manufacturing imperfections can affect electrical continuity, component reliability, and overall product quality.

Conventional manual inspection can be time-consuming and difficult to standardize, especially when defects are visually small or distributed across large, high-resolution images.

NANOVISION-AI aims to improve this inspection workflow through:

- Transformer-based visual feature extraction.
- DETR-style object detection.
- High-resolution overlapping image tiling.
- Multi-class PCB defect identification.
- Bounding-box-based defect localization.
- Multimodal Groq Vision fallback analysis.
- Structured inspection records and processing diagnostics.
- An interactive web-based inspection interface.

The primary detector uses a DINOv2-based vision architecture with a custom DETR-style detection head. A separate Groq Vision integration provides image-level assessment when the primary detector returns no accepted detections or encounters an inference error.

The project is being developed as an extensible research and engineering platform, with future work focused on microscopic defects, component-level inspection, and visual anomaly detection.

<p align="center">
  <strong>From PCB image acquisition to AI-assisted defect intelligence.</strong>
</p>

---

# ✨ Features

## 🧠 Advanced Deep Learning

- DINOv2 ViT-Base/14 pretrained visual backbone.
- Custom DETR-style transformer decoder.
- Learned object queries.
- Classification and bounding-box regression.
- Strict model checkpoint loading.
- High-resolution tiled inference.
- Class-aware non-maximum suppression.

## 🔬 PCB Defect Intelligence

The primary model supports six configured PCB defect categories:

1. Missing Hole
2. Mouse Bite
3. Open Circuit
4. Short
5. Spur
6. Spurious Copper

## 👁️ Multimodal Vision Intelligence

- Groq-hosted multimodal image analysis.
- Original-image visual assessment.
- Conditional fallback execution.
- Structured AI-generated findings.
- Separate primary and fallback results.
- Explicit uncertainty handling.

## ⚡ Interactive Inspection Platform

- Image upload and validation.
- Inspection record creation.
- Processing status tracking.
- Inspection history.
- Detection and fallback result visualization.
- Backend health information.
- AI-powered project assistant.
- Responsive interface.

## 📊 Engineering and Research

- Raw detector diagnostics.
- Tile-level inference processing.
- Confidence threshold filtering.
- Bounding-box consolidation.
- Model architecture inspection.
- Checkpoint compatibility validation.
- Google Colab-compatible training workflow development.

---

# 🏗️ Architecture

## System Overview

```mermaid
flowchart TD
    A[User / PCB Image] --> B[React Frontend]
    B --> C[FastAPI Backend]
    C --> D[Image Validation]
    D --> E[Inspection Record]
    E --> F[Image Preparation]
    F --> G[Overlapping Image Tiles]
    G --> H[DINOv2 Backbone]
    H --> I[Feature Projection]
    I --> J[DETR Decoder]
    J --> K[Classification Head]
    J --> L[Bounding Box Head]
    K --> M[Detection Filtering]
    L --> M
    M --> N{Accepted Detections?}
    N -->|Yes| O[DINOv2 Results]
    N -->|No| P[Groq Vision Fallback]
    N -->|Inference Error| P
    P --> Q[Image-Level Assessment]
    O --> R[Persist Results]
    Q --> R
    R --> S[Inspection Dashboard]
```

## Application Layers

| Layer | Technologies | Responsibility |
|---|---|---|
| Presentation | React, JavaScript, CSS | User interface and interaction |
| UI Animation | Framer Motion | Transitions and animations |
| Icons | Lucide React | Interface iconography |
| Charts | Recharts | Data visualization components |
| Build System | Vite, npm | Frontend development and production builds |
| API | Python, FastAPI | Backend services |
| Model Inference | PyTorch | Deep learning execution |
| Vision Backbone | DINOv2 | Visual feature extraction |
| Detection | Custom DETR-style head | Object classification and localization |
| Multimodal AI | Groq | Secondary image assessment and assistant |
| Data | Supabase / PostgreSQL | Configured persistent data integration |
| Local Persistence | SQLite fallback | Local inspection persistence |
| Image Storage | Local storage / Supabase Storage | Inspection image storage |
| Version Control | Git, GitHub | Source control and collaboration |
| Training Environment | Google Colab | GPU-assisted model experimentation |

---

# 🧠 AI and Deep Learning Architecture

## 1. DINOv2 Vision Transformer

The primary visual backbone is **DINOv2 ViT-Base/14**, a pretrained vision transformer designed to generate rich visual representations.

DINOv2 processes image patches and extracts features that capture visual patterns and spatial structures.

The configured backbone:

| Parameter | Configuration |
|---|---:|
| Architecture | DINOv2 ViT-Base/14 |
| Feature dimension | 768 |
| Patch size | 14 × 14 |
| Input tile | 518 × 518 |
| Patch grid | 37 × 37 |
| Patch tokens | 1,369 |
| Backbone | Frozen in the current detector workflow |

The pretrained visual backbone provides a foundation for learning PCB-specific detection tasks.

## 2. Feature Projection

The backbone produces 768-dimensional feature representations.

A trainable projection layer transforms them into a 256-dimensional feature space.

```text
Input PCB Image
       |
       v
DINOv2 ViT-Base/14
       |
       v
768-D Visual Features
       |
       v
Linear Projection
       |
       v
256-D Detection Features
       |
       v
Spatial Positional Embeddings
```

Learned row and column positional embeddings provide spatial context to the detection architecture.

## 3. DETR-Style Object Detection

The projected features are processed by a transformer decoder using learned object queries.

| Component | Configuration |
|---|---:|
| Decoder layers | 6 |
| Attention heads | 8 |
| Feed-forward dimension | 1,024 |
| Object queries | 100 |
| Feature dimension | 256 |
| Classification outputs | 7 |
| Bounding-box head | 3-layer MLP |

The seven classification outputs consist of six defect categories and one no-object category.

### Classification Head

Predicts the defect category associated with each object query.

### Bounding-Box Regression Head

Predicts normalized bounding-box coordinates using a multilayer perceptron and sigmoid output.

### Detection Output

```text
Object Query
     |
     +----> Classification Head
     |          |
     |          +----> Defect Class
     |
     +----> Bounding Box Head
                |
                +----> Normalized Coordinates
```

## 4. Detection Filtering and Consolidation

Predictions are filtered using a confidence threshold.

The current inference configuration uses:

| Parameter | Value |
|---|---:|
| Confidence threshold | 0.25 |
| Class-aware NMS IoU | 0.50 |
| Object queries per tile | 100 |

Overlapping detections are consolidated to reduce repeated predictions.

---

# 🔬 PCB Defect Classification

The primary detector is configured for six PCB substrate defect categories.

| Defect Class | Description |
|---|---|
| `missing_hole` | Missing or incorrectly formed drilled hole |
| `mouse_bite` | Irregular PCB edge damage or material loss |
| `open_circuit` | Visible discontinuity in an intended conductive path |
| `short` | Visible unintended conductive connection |
| `spur` | Unwanted copper extension or protrusion |
| `spurious_copper` | Unwanted residual copper on a PCB |

These are the configured detection labels, not a claim that every electrical defect can be conclusively diagnosed from an image.

---

# 🔍 High-Resolution Image Inspection

Small PCB defects can occupy only a few pixels in a large image.

Resizing an entire board to a low resolution can remove the visual information required to identify small imperfections.

NANOVISION-AI therefore uses overlapping image tiling.

## Current Configuration

| Parameter | Value |
|---|---:|
| Tile size | 518 × 518 |
| Tile stride | 388 pixels |
| Overlap | 130 pixels |
| Batch size | 2 |
| Object queries per tile | 100 |

## Processing Workflow

1. Receive the original PCB image.
2. Validate its file format and size.
3. Prepare the image for model inference.
4. Divide the image into overlapping tiles.
5. Run the detector on each tile.
6. Generate classification scores and bounding boxes.
7. Filter predictions below the configured threshold.
8. Map tile-level coordinates to the original image.
9. Consolidate overlapping predictions.
10. Return the inspection results.

```mermaid
flowchart LR
    A[Original PCB Image] --> B[Image Tiling]
    B --> C[Tile 1]
    B --> D[Tile 2]
    B --> E[Tile 3]
    C --> F[DINOv2 + DETR]
    D --> F
    E --> F
    F --> G[Tile Predictions]
    G --> H[Coordinate Mapping]
    H --> I[Class-Aware NMS]
    I --> J[Final Detection Results]
```

**Research note:** High-resolution tiling helps preserve small visual structures. It does not guarantee microscopic defect detection. That capability requires suitable imaging conditions, representative high-resolution annotations, and independent evaluation.

---

# 🤖 Groq Vision Fallback

NANOVISION-AI integrates Groq-hosted multimodal vision analysis as a secondary inspection capability.

The primary DINOv2 detector remains the first-stage detection system.

## Conditional Fallback Logic

| Primary detector outcome | System behavior |
|---|---|
| Accepted detections found | Return DINOv2 results |
| No accepted detections | Invoke Groq Vision fallback |
| Inference exception | Attempt Groq Vision fallback |
| Groq request fails | Preserve fallback error information |

## Vision Processing

The fallback workflow:

1. Prepares the original uploaded image.
2. Converts the image into a multimodal-compatible representation.
3. Sends the image to the configured Groq vision model.
4. Requests a structured visual assessment.
5. Stores the assessment separately from DINOv2 detections.

### Configured model

```text
Provider: Groq
Default vision model: qwen/qwen3.8-27b
Configuration: GROQ_VISION_MODEL
```

The model name can be changed through environment configuration when a compatible vision model is available.

### Important distinction

Groq fallback findings are image-level AI assessments, not DETR bounding-box detections.

The fallback does not automatically create verified defect coordinates, replace the primary detector, or establish the physical cause of a suspected defect.

AI-generated assessments must be independently verified before consequential manufacturing decisions.

---

# 💻 Technology Stack

NANOVISION-AI combines modern frontend engineering, Python backend development, transformer-based computer vision, and multimodal AI.

## Frontend

| Technology | Purpose |
|---|---|
| React | Component-based user interface |
| JavaScript | Frontend application logic |
| Vite | Development server and build tooling |
| CSS3 | Styling, layout, and responsive design |
| Framer Motion | UI animations and transitions |
| Lucide React | Icons |
| Recharts | Data visualization |
| Fetch API | Frontend-backend communication |
| HTML5 | Application structure |

## Backend

| Technology | Purpose |
|---|---|
| Python | Backend and AI application language |
| FastAPI | REST API framework |
| Uvicorn | ASGI application server |
| Pydantic | Data validation and serialization |
| Pillow | Image loading and preprocessing |
| PyTorch | Model inference and tensor operations |
| Groq SDK | Hosted multimodal AI integration |
| SQLite | Local persistence fallback |
| Supabase | Configured hosted data and storage integration |
| PostgreSQL | Relational database infrastructure |

## Artificial Intelligence and Computer Vision

| Technology | Purpose |
|---|---|
| DINOv2 | Pretrained visual representation backbone |
| Vision Transformer | Patch-based visual feature extraction |
| DETR-style architecture | Transformer-based object detection |
| PyTorch | Neural network execution |
| Multilayer Perceptron | Feature projection and bounding-box regression |
| Attention Mechanism | Transformer feature interaction |
| Object Queries | Object-level prediction |
| Non-Maximum Suppression | Duplicate detection consolidation |
| Image Tiling | High-resolution inspection |
| Groq Vision | Multimodal image-level fallback |

## Database and Storage

- Supabase
- PostgreSQL
- SQLite local fallback
- Supabase Storage integration
- Local image storage
- Structured inspection records

## Development and Engineering Tools

| Tool | Purpose |
|---|---|
| Visual Studio Code | Development environment |
| Git | Version control |
| GitHub | Source-code hosting |
| PowerShell | Windows automation |
| Google Colab | GPU-assisted model training |
| Python virtual environments | Dependency isolation |
| npm | Frontend dependency management |
| Vite | Frontend bundling |
| Git LFS | Large model checkpoint versioning |

## Technology Documentation

- [Python](https://www.python.org/)
- [PyTorch](https://pytorch.org/)
- [DINOv2 Research](https://github.com/facebookresearch/dinov2)
- [DETR Research](https://github.com/facebookresearch/detr)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/)
- [Vite](https://vite.dev/)
- [Framer Motion](https://motion.dev/)
- [Lucide](https://lucide.dev/)
- [Recharts](https://recharts.org/)
- [Groq](https://groq.com/)
- [Supabase](https://supabase.com/)
- [PostgreSQL](https://www.postgresql.org/)
- [Google Colab](https://colab.research.google.com/)
- [Git LFS](https://git-lfs.com/)

---

# 📁 Repository Structure

```text
NANOVISION-AI/
│
├── backend/
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── inference.py
│   │
│   ├── models/
│   │   └── dinov2_pcb_detector_best.pth
│   │
│   ├── requirements.txt
│   ├── verify_model.py
│   ├── patch_backend.py
│   ├── patch_frontend.py
│   └── .env.example
│
├── frontend/
│   │
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── style.css
│   │
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
│
├── .gitignore
├── README.md
└── NANOVISION_PATCH_DIAGNOSTICS.txt
```

Additional local backups, diagnostic logs, and generated files may exist in the development workspace and are not necessarily part of the intended repository structure.

---

# ⚙️ Installation

## Prerequisites

Install the following:

- Python
- Node.js and npm
- Git
- Git LFS if versioning the large model checkpoint
- A compatible PyTorch environment
- Groq API credentials for the multimodal fallback and assistant
- Supabase credentials if using the hosted database or storage integration

## 1. Clone the Repository

```powershell
git clone https://github.com/Ayushcodes-hub/NANOVISION-AI.git

cd NANOVISION-AI
```

## 2. Backend Setup

Open PowerShell:

```powershell
cd backend
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

Return to the project root when necessary:

```powershell
cd ..
```

## 3. Configure Backend Environment

Create your backend environment file from the example:

```powershell
Copy-Item backend\.env.example backend\.env
```

Edit `backend/.env` and provide the credentials required by your enabled integrations.

Never commit the actual `.env` file.

## 4. Frontend Setup

Open another PowerShell terminal:

```powershell
cd frontend
```

Install frontend dependencies:

```powershell
npm install
```

Configure the API URL in the frontend environment if required by the application:

```env
VITE_API_URL=http://127.0.0.1:8000
```

## 5. Start the Backend

From the backend directory:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend:

```text
http://127.0.0.1:8000
```

## 6. Start the Frontend

From the frontend directory:

```powershell
npm run dev
```

Frontend:

```text
http://127.0.0.1:5173
```

## 7. Build the Frontend

```powershell
npm run build
```

---

# 🔑 Environment Configuration

The following variables describe the integrations used by the application. Check the current `.env.example` and source configuration for the exact required settings.

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Authentication for Groq AI requests |
| `GROQ_VISION_MODEL` | Configurable multimodal vision model |
| `VITE_API_URL` | Backend API base URL |
| `SUPABASE_URL` | Supabase project URL, if enabled |
| `SUPABASE_ANON_KEY` | Supabase public/anonymous key, if enabled |
| `SUPABASE_SERVICE_ROLE_KEY` | Server-side Supabase service key, if required |

Example:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_VISION_MODEL=qwen/qwen3.8-27b

VITE_API_URL=http://127.0.0.1:8000

SUPABASE_URL=your_supabase_url
SUPABASE_ANON_KEY=your_supabase_anon_key
```

Do not paste real credentials into documentation, screenshots, public repositories, or commit history.

The service-role key must remain server-side and must never be exposed through frontend environment variables.

---

# 🧪 Model Checkpoint

The primary detector checkpoint is:

```text
backend/models/dinov2_pcb_detector_best.pth
```

The checkpoint contains trained model parameters for the configured DINOv2-based PCB detector.

The inference implementation uses strict checkpoint loading to validate compatibility with the expected model architecture.

## Checkpoint Verification

From the backend directory:

```powershell
.\.venv\Scripts\python.exe verify_model.py
```

The checkpoint is large. If it is versioned through GitHub, use Git LFS rather than ordinary Git object storage.

```powershell
git lfs install
git lfs track "*.pth"

git add .gitattributes
git add backend/models/dinov2_pcb_detector_best.pth
```

The model checkpoint is not required to be duplicated in every source-code release if an alternative model distribution method is provided.

---

# 🔌 API Reference

The backend exposes versioned REST API endpoints under:

```text
/api/v1
```

The application includes the following inspection and service operations.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Backend and model health |
| POST | `/api/v1/inspections` | Upload and create an inspection |
| GET | `/api/v1/inspections` | Retrieve inspection records |
| GET | `/api/v1/inspections/{id}` | Retrieve a specific inspection |
| POST | `/api/v1/chat` | Send a question to the AI assistant |
| GET | `/api/v1/analytics/overview` | Retrieve inspection analytics |

### Health Check

```http
GET /api/v1/health
```

Used to inspect the availability and readiness of the application and configured services.

### Upload Inspection

```http
POST /api/v1/inspections
Content-Type: multipart/form-data
```

Form field:

```text
file: PCB image
```

Supported image formats in the inspection workflow:

- JPEG
- PNG
- WEBP

Maximum upload size in the current implementation: 15 MB.

### Retrieve Inspection

```http
GET /api/v1/inspections/{inspection_id}
```

Returns inspection metadata, processing status, detector results, and any separate Groq fallback assessment.

### AI Assistant

```http
POST /api/v1/chat
Content-Type: application/json
```

Example request:

```json
{
  "message": "Explain the DINOv2 and DETR architecture used in this project."
}
```

### Interactive API Documentation

When the backend is running, explore the available API documentation at:

- [FastAPI Swagger UI](http://127.0.0.1:8000/docs)
- [FastAPI ReDoc](http://127.0.0.1:8000/redoc)

---

# 🧬 Model Training and Research Roadmap

NANOVISION-AI is designed to evolve beyond the initial six-class PCB substrate detector.

The next research direction is a multi-level inspection architecture.

## Research Direction 1 — Microscopic Defect Detection

Future work aims to improve detection of small defects by using:

- Higher-resolution PCB imagery.
- Fine-grained image crops.
- More detailed bounding-box annotations.
- Board-level dataset splitting.
- Transfer learning from the existing DINOv2 checkpoint.
- Fine-tuning and evaluation on microscopic defect examples.

Potential research categories include:

- Fine trace discontinuities.
- Micro-spurs.
- Small conductive bridges.
- Fine copper irregularities.
- Tiny solder anomalies.
- Small component-package cracks.

These are proposed training targets, not additional classes already supported by the current checkpoint.

## Research Direction 2 — Component-Level Inspection

Potential future categories:

| Proposed Class | Research Objective |
|---|---|
| `ic_package_crack` | Detect visible IC package fractures |
| `ic_package_chip` | Identify chipped component packages |
| `missing_component` | Identify unpopulated component positions |
| `misaligned_component` | Identify visibly displaced components |
| `lifted_lead` | Identify visibly lifted component leads |
| `solder_bridge` | Identify visible solder connections between adjacent terminals |
| `burnt_component` | Identify visible thermal damage |

Some conditions, such as cold solder joints, cannot reliably be established from appearance alone. They may require electrical testing, additional imaging, or other inspection methods.

## Research Direction 3 — Visual Anomaly Detection

Object detection and anomaly detection solve different problems.

**Object detection**

Learns labelled categories and predicts their locations.

**Anomaly detection**

Learns the appearance of normal samples and identifies deviations from expected patterns.

A future anomaly-detection branch could investigate:

- Unusual copper patterns.
- Previously unseen visual irregularities.
- Abnormal component placement.
- Unexpected solder patterns.
- Similarity-based defect retrieval.

An anomaly score would indicate visual deviation, not automatically prove a manufacturing defect.

## Proposed Future Architecture

```mermaid
flowchart TD
    A[High-Resolution PCB Image] --> B[Image Preprocessing]
    B --> C[Multi-Scale Image Tiling]
    C --> D[PCB Substrate Detector]
    C --> E[Component-Level Detector]
    C --> F[Visual Anomaly Detection]
    D --> G[Detection Consolidation]
    E --> G
    F --> H[Anomaly Assessment]
    G --> I[Unified Inspection Report]
    H --> I
    I --> J[Human Verification]
```

## Training Strategy

1. Acquire a representative, properly licensed PCB defect dataset.
2. Verify image quality and annotation consistency.
3. Prepare high-resolution crops and annotations.
4. Split data by physical PCB or board identity to prevent leakage.
5. Load the existing DINOv2 checkpoint.
6. Adapt the classification head for new categories when necessary.
7. Fine-tune using labelled training data.
8. Evaluate on held-out boards.
9. Compare performance with the existing detector.
10. Deploy a new checkpoint only after validation.

The original checkpoint should remain preserved while experimental models are trained.

---

# 📊 Evaluation and Validation

A reliable inspection system must be evaluated using more than a few successful example images.

Recommended evaluation metrics include:

| Metric | Purpose |
|---|---|
| Precision | Measures the proportion of predicted defects that are correct |
| Recall | Measures the proportion of labelled defects detected |
| F1 Score | Balances precision and recall |
| mAP@0.50 | Measures detection performance at IoU 0.50 |
| mAP@0.50:0.95 | Evaluates localization performance over multiple IoU thresholds |
| Per-class AP | Measures performance for individual defect categories |
| Inference latency | Measures processing time |
| False-positive rate | Measures incorrect defect alerts |
| False-negative rate | Measures missed defects |

Future microscopic inspection should be evaluated separately from the six-class baseline.

No performance percentage is claimed here without a reproducible evaluation on an independent test set.

---

# 🛡️ Security and Responsible AI

NANOVISION-AI is intended to assist inspection workflows, not independently certify electronic components or manufacturing quality.

The project follows these engineering principles:

- API credentials must be stored in environment variables.
- Secrets must not be committed to GitHub.
- Uploaded files must undergo validation.
- AI-generated observations must be distinguished from detector predictions.
- Unknown visual patterns must not be forced into known defect classes.
- AI-generated confidence must not be treated as verified physical certainty.
- Electrical defects require suitable physical or electrical verification.
- Inspection records should preserve relevant processing information.
- Model failures must be handled without silently fabricating detections.

Groq Vision output is a secondary assessment. It is not ground truth, a substitute for laboratory inspection, or proof of a defect's physical cause.

---

# 🚧 Current Limitations

The current project has several important boundaries:

1. The primary detector supports six configured PCB substrate defect classes.
2. Microscopic and component-level categories require additional annotated training data.
3. High-resolution tiling increases computational workload.
4. CPU inference can be slower than GPU inference.
5. Groq fallback depends on an available compatible vision model and valid API credentials.
6. Vision fallback output is image-level assessment, not verified object localization.
7. AI-generated observations require independent inspection.
8. Background processing currently uses application-level background tasks rather than a durable distributed job queue.
9. Production deployment requires additional security, reliability, and monitoring validation.

These limitations are part of the development roadmap and should be considered when interpreting results.

---

# 🛣️ Future Scope

| Area | Planned Development |
|---|---|
| Microscopic inspection | Fine-grained, high-resolution defect detection |
| Component inspection | IC and electronic component defect identification |
| Anomaly detection | Identification of previously unseen visual patterns |
| Similarity intelligence | Retrieval of visually similar defect examples |
| Multi-scale vision | Detection across different image resolutions |
| GPU optimization | Faster inference and batch processing |
| Model evaluation | Larger independent PCB test datasets |
| Inspection analytics | More detailed defect trends and reporting |
| Data management | Stronger dataset and annotation management |
| Production infrastructure | Durable background jobs and monitoring |
| Human verification | Review workflows for uncertain AI findings |

---

# 🚀 Development and Verification

The project has undergone local development and validation of important application components.

Verified development milestones include:

- Successful strict loading of the DINOv2 detector checkpoint.
- Successful Python syntax validation.
- Successful frontend production build.
- Successful backend health endpoint response.
- Successful inspection API response.
- Successful execution of the conditional Groq fallback on a zero-detection test image.
- Successful retrieval of the completed fallback inspection record.

These checks establish that the tested paths work in the development environment. They do not establish production readiness or measured detection accuracy.

---

# 👨‍💻 Getting Involved

Contributions and research collaboration are welcome.

Potential areas of contribution:

- PCB defect datasets and annotations.
- Deep learning and transformer architectures.
- DINOv2 fine-tuning.
- Microscopic image processing.
- Object detection evaluation.
- Visual anomaly detection.
- Frontend and backend engineering.
- Inspection analytics and visualization.

### Contributing Workflow

```bash
git clone https://github.com/Ayushcodes-hub/NANOVISION-AI.git

cd NANOVISION-AI

git checkout -b feature/your-feature-name
```

Make your changes, validate them, and submit a pull request.

Please do not include API keys, private datasets, or confidential inspection images in public commits.

---

# 📜 License

A repository license should be added before the project is redistributed or reused by others.

Until a license is explicitly included in the repository, all rights remain with the respective copyright holder. Third-party frameworks, pretrained weights, and datasets retain their own licensing terms.

---

# 🌟 Acknowledgements

NANOVISION-AI builds on the research and engineering contributions of the open-source computer vision and deep learning ecosystem.

Special acknowledgement to:

- Meta AI Research — DINOv2.
- PyTorch — Deep learning framework.
- Facebook Research — DETR research architecture.
- FastAPI — Python API framework.
- React — Frontend framework.
- Vite — Frontend build tooling.
- Groq — Hosted AI inference infrastructure.
- Supabase — Database and storage infrastructure.
- The open-source PCB defect detection research community.

---

# 🔬 Project Identity

<p align="center">
  <strong>NANOVISION-AI</strong>
  <br/>
  <em>Intelligent Vision for Next-Generation Electronic Inspection.</em>
  <br/><br/>
  <a href="https://github.com/Ayushcodes-hub/NANOVISION-AI">
    <img src="https://img.shields.io/badge/EXPLORE%20NANOVISION--AI-181717?style=for-the-badge&logo=github&logoColor=white" alt="Explore NANOVISION-AI"/>
  </a>
  <a href="https://github.com/Ayushcodes-hub/NANOVISION-AI/issues">
    <img src="https://img.shields.io/badge/CONTRIBUTE%20TO%20RESEARCH-2563EB?style=for-the-badge&logo=github&logoColor=white" alt="Contribute"/>
  </a>
  <br/><br/>
  **NANOVISION-AI — Seeing defects. Engineering precision.**
</p>
