import os
import uuid
import json
import base64
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter

from dotenv import load_dotenv
from app.inference import infer_image_bytes, model_status as detector_status
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

if not DATABASE_URL:
    DATABASE_URL = f"sqlite:///{(BASE_DIR / 'nanovision.db').as_posix()}"

engine_args = {"pool_pre_ping": True}
if DATABASE_URL.startswith("sqlite"):
    engine_args["connect_args"] = {"check_same_thread": False}

engine = create_engine(DATABASE_URL, **engine_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

class Inspection(Base):
    __tablename__ = "inspections"
    id = Column(String, primary_key=True, index=True)
    file_name = Column(String, nullable=False)
    storage_path = Column(String, nullable=False)
    content_type = Column(String, nullable=False)
    file_size = Column(Integer, nullable=False)
    status = Column(String, default="awaiting_model", nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    detections_json = Column(Text, default="[]")

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="NANOVISION-AI API",
    description="Semiconductor and PCB defect inspection platform API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "nanovision-inspections")
supabase_client = None

if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY:
    try:
        from supabase import create_client
        supabase_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    except Exception as exc:
        print("Supabase Storage initialization warning:", str(exc))

def database_status():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return "supabase_postgres" if DATABASE_URL.startswith("postgresql") else "sqlite_local"
    except Exception:
        return "unavailable"

def storage_status():
    return "supabase_storage" if supabase_client else "local_storage"

@app.get("/")
def root():
    return {
        "name": "NANOVISION-AI",
        "description": "Semiconductor and PCB visual intelligence platform",
        "docs": "/docs"
    }

@app.get("/api/v1/health")
def health():
    db = database_status()
    return {
        "api": "online",
        "model": detector_status()["status"],
        "database": db,
        "storage": storage_status(),
        "groq_vision": "configured" if os.getenv("GROQ_API_KEY", "").strip() else "not_configured",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

@app.get("/api/v1/model/status")
def model_status():
    return detector_status()


def update_inspection_state(inspection_id, status, payload):
    db = SessionLocal()
    try:
        saved = db.query(Inspection).filter(
            Inspection.id == inspection_id
        ).first()

        if saved:
            saved.status = status
            saved.detections_json = json.dumps(payload, ensure_ascii=False)
            db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def prepare_groq_image(content):
    """Create a bounded JPEG copy for vision input; preserve the original upload."""
    from PIL import Image, ImageOps

    image = Image.open(__import__("io").BytesIO(content))
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((2560, 2560))

    output = __import__("io").BytesIO()
    image.save(output, format="JPEG", quality=90, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(
        output.getvalue()
    ).decode("ascii")


def run_groq_vision(content):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Groq vision is not configured.")

    from groq import Groq

    image_data = prepare_groq_image(content)
    client = Groq(api_key=api_key)

    prompt = """
You are an independent visual analyst assisting a PCB manufacturing inspection system.

Inspect the attached actual PCB image carefully.

The primary trained detector checks these six PCB defect classes:
1. missing_hole
2. mouse_bite
3. open_circuit
4. short
5. spur
6. spurious_copper

Your task is to identify visible evidence, not to agree with another model.

Be direct and technically specific. If a defect is visibly supported, name the most likely defect and describe the actual visual evidence and approximate image region.

Do not invent pixel coordinates, bounding boxes, electrical measurements, or hidden manufacturing conditions.
Do not claim certainty from an ambiguous photograph.
Do not mistake normal PCB geometry, component pins, reflections, shadows, solder joints, or image compression for a defect.
If the image is not a PCB or does not provide enough evidence, say so.

Return valid JSON with these fields:
{
  "status": "defect_suspected | no_defect_visible | inconclusive | outside_scope",
  "defect_class": "missing_hole | mouse_bite | open_circuit | short | spur | spurious_copper | other | uncertain",
  "summary": "Direct finding in one or two sentences",
  "visual_evidence": "Specific visible evidence",
  "location": "Approximate region of the image, or unknown",
  "severity": "low | moderate | high | undetermined",
  "recommended_verification": "Practical verification step",
  "uncertainty": "What cannot be established from this image"
}

Do not provide a numeric confidence score.
Never invent a defect just to provide an answer.
"""

    completion = client.chat.completions.create(
        model=os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data}
                    }
                ]
            }
        ],
        temperature=0.2,
        max_completion_tokens=1200,
        response_format={"type": "json_object"}
    )

    raw = completion.choices[0].message.content or ""
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise RuntimeError("Groq returned an invalid structured response.")
        result = json.loads(raw[start:end + 1])

    allowed_status = {
        "defect_suspected", "no_defect_visible",
        "inconclusive", "outside_scope"
    }
    if result.get("status") not in allowed_status:
        result["status"] = "inconclusive"

    allowed_classes = set(
        ["missing_hole", "mouse_bite", "open_circuit",
         "short", "spur", "spurious_copper", "other", "uncertain"]
    )
    if result.get("defect_class") not in allowed_classes:
        result["defect_class"] = "uncertain"

    for field in (
        "summary", "visual_evidence", "location",
        "severity", "recommended_verification", "uncertainty"
    ):
        if not isinstance(result.get(field), str):
            result[field] = "Not established."

    return {
        "provider": "Groq",
        "model": os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
        "status": result["status"],
        "defect_class": result["defect_class"],
        "summary": result["summary"],
        "visual_evidence": result["visual_evidence"],
        "location": result["location"],
        "severity": result["severity"],
        "recommended_verification": result["recommended_verification"],
        "uncertainty": result["uncertainty"]
    }


def process_inspection(inspection_id, content):
    payload = {
        "processing_stage": "primary_detection",
        "detections": [],
        "analysis_source": "none"
    }

    model_error = None
    primary = None

    try:
        update_inspection_state(
            inspection_id, "processing", payload
        )

        try:
            primary = infer_image_bytes(content)
            payload.update(primary)
            payload["processing_stage"] = "primary_detection"

        except Exception as exc:
            model_error = type(exc).__name__
            payload["primary_model_error"] = model_error
            payload["primary_model_status"] = "failed"

        if primary is not None and primary.get("detection_count", 0) > 0:
            payload["analysis_source"] = "dinov2_detr"
            payload["primary_model_status"] = "detected"
            payload["groq_fallback"] = None
            payload["processing_stage"] = "completed"

            update_inspection_state(
                inspection_id, "completed", payload
            )
            return

        # No accepted detections or primary inference failure:
        # independently inspect the uploaded image with Groq Vision.
        payload["processing_stage"] = "groq_fallback"
        payload["fallback_reason"] = (
            "primary_model_error" if model_error
            else "no_accepted_detections"
        )

        update_inspection_state(
            inspection_id, "processing", payload
        )

        try:
            fallback = run_groq_vision(content)
            payload["groq_fallback"] = fallback
            payload["analysis_source"] = "groq_fallback"
            payload["processing_stage"] = "completed"
            payload["primary_model_status"] = (
                "failed" if model_error else "no_accepted_detections"
            )

            update_inspection_state(
                inspection_id, "completed", payload
            )

        except Exception as exc:
            print(
                "NANOVISION Groq fallback failed:",
                type(exc).__name__
            )
            payload["groq_fallback"] = None
            payload["fallback_error"] = type(exc).__name__
            payload["analysis_source"] = "none"
            payload["processing_stage"] = "completed"

            final_status = "inference_failed" if model_error else "completed"
            update_inspection_state(
                inspection_id, final_status, payload
            )

    except Exception as exc:
        print(
            "NANOVISION inspection workflow failed:",
            type(exc).__name__, str(exc)
        )
        payload["processing_stage"] = "failed"
        payload["workflow_error"] = type(exc).__name__

        try:
            update_inspection_state(
                inspection_id, "inference_failed", payload
            )
        except Exception as save_error:
            print("Could not persist inspection failure:", repr(save_error))


@app.post("/api/v1/inspections", status_code=202)
async def create_inspection(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    allowed = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, PNG, or WEBP image."
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 15 MB."
        )

    inspection_id = str(uuid.uuid4())
    safe_name = Path(file.filename or "pcb-image").name
    extension = Path(safe_name).suffix.lower() or ".img"
    object_name = f"{inspection_id}{extension}"
    local_path = UPLOAD_DIR / object_name
    local_path.write_bytes(content)
    storage_path = str(local_path.relative_to(BASE_DIR))

    if supabase_client:
        try:
            supabase_client.storage.from_(SUPABASE_BUCKET).upload(
                object_name,
                content,
                {
                    "content-type": file.content_type,
                    "upsert": "true"
                }
            )
            storage_path = f"{SUPABASE_BUCKET}/{object_name}"
        except Exception as exc:
            print(
                "Supabase upload failed; local copy retained:",
                str(exc)
            )

    record = Inspection(
        id=inspection_id,
        file_name=safe_name,
        storage_path=storage_path,
        content_type=file.content_type,
        file_size=len(content),
        status="processing",
        detections_json=json.dumps({
            "processing_stage": "queued",
            "detections": [],
            "analysis_source": "none"
        })
    )

    db = SessionLocal()
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        response_record = serialize_inspection(record)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Could not save inspection record."
        )
    finally:
        db.close()

    background_tasks.add_task(
        process_inspection,
        inspection_id,
        content
    )

    return response_record
def serialize_inspection(record):
    try:
        payload = json.loads(record.detections_json or "{}")
        if not isinstance(payload, dict):
            payload = {}
    except (ValueError, TypeError):
        payload = {}

    return {
        "id": record.id,
        "file_name": record.file_name,
        "storage_path": record.storage_path,
        "content_type": record.content_type,
        "file_size": record.file_size,
        "status": record.status,
        "created_at": (
            record.created_at.isoformat()
            if record.created_at else None
        ),
        "processing_stage": payload.get("processing_stage", "unknown"),
        "analysis_source": payload.get("analysis_source", "none"),
        "detections": payload.get("detections", []),
        "inference": payload if payload else None,
        "groq_fallback": payload.get("groq_fallback"),
        "fallback_error": payload.get("fallback_error")
    }
@app.get("/api/v1/inspections")
def list_inspections():
    db = SessionLocal()
    try:
        records = db.query(Inspection).order_by(Inspection.created_at.desc()).limit(100).all()
        return [serialize_inspection(item) for item in records]
    finally:
        db.close()

@app.get("/api/v1/inspections/{inspection_id}")
def get_inspection(inspection_id: str):
    db = SessionLocal()
    try:
        record = db.query(Inspection).filter(Inspection.id == inspection_id).first()
        if not record:
            raise HTTPException(status_code=404, detail="Inspection not found.")
        return serialize_inspection(record)
    finally:
        db.close()

@app.get("/api/v1/analytics/overview")
def analytics_overview():
    db = SessionLocal()
    try:
        records = db.query(Inspection).all()
        counts = Counter()
        today = datetime.now(timezone.utc).date()
        for record in records:
            created = record.created_at
            if created:
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                counts[created.date().isoformat()] += 1

        activity = []
        for offset in range(6, -1, -1):
            day = today - timedelta(days=offset)
            activity.append({
                "day": day.strftime("%a"),
                "date": day.isoformat(),
                "inspections": counts.get(day.isoformat(), 0)
            })

        return {
            "total": len(records),
            "pending": sum(1 for item in records if item.status == "awaiting_model"),
            "activity": activity
        }
    finally:
        db.close()

class ChatRequest(BaseModel):
    message: str

@app.post("/api/v1/chat")
def project_chat(request: ChatRequest):
    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    if len(question) > 4000:
        raise HTTPException(status_code=413, detail="Message is too long.")

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="Groq is not configured. Add GROQ_API_KEY to backend/.env.")

    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Nano AI, the technical assistant for NANOVISION-AI. "
                        "Explain the project accurately and clearly. The current research "
                        "architecture is DINOv2 ViT-Base/14 with a custom DETR-style detector, "
                        "100 object queries, six PCB defect classes, and 518x518 image tiles. "
                        "The model is not yet integrated into the web backend, so never claim "
                        "that uploaded images have already been analyzed. The platform stores "
                        "inspection records and awaits model integration. Do not invent metrics."
                    )
                },
                {"role": "user", "content": question}
            ],
            temperature=0.3,
            max_completion_tokens=900
        )
        reply = completion.choices[0].message.content or "I could not produce a response."
        return {"reply": reply}
    except Exception as exc:
        print("Groq request failed:", str(exc))
        raise HTTPException(status_code=502, detail="The Groq assistant request failed. Check the API key, model name, and account limits.")

