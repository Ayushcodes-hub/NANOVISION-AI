# NANOVISION-AI

Agentic-ready semiconductor and PCB defect inspection research platform.

## Current research detector

- DINOv2 ViT-Base/14 visual backbone
- Custom DETR-style detection head
- 100 learned object queries
- Six PCB defect categories
- 518 × 518 high-resolution tiles
- Human review remains part of the inspection workflow

## Application

- React + Vite frontend
- FastAPI backend
- SQLite local development database
- Optional Supabase PostgreSQL and Storage
- Optional Groq project assistant
- No login or authentication

## Run backend

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Run frontend

```powershell
cd frontend
npm run dev
```

Open http://localhost:5173

API documentation: http://127.0.0.1:8000/docs

The web application currently creates inspection records. It does not produce defect predictions until the trained detector checkpoint is integrated into the backend inference service.
