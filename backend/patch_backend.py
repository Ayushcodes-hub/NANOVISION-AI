from pathlib import Path

path = Path(r"C:/Users/Admin/Downloads/NANOVISION-AI/backend/app/main.py")
source = path.read_text(encoding="utf-8-sig")

if "from app.inference import infer_image_bytes, model_status as detector_status" not in source:
    anchor = "from dotenv import load_dotenv"
    if anchor not in source:
        raise SystemExit("Cannot locate backend import anchor.")
    source = source.replace(
        anchor,
        anchor + "\nfrom app.inference import infer_image_bytes, model_status as detector_status",
        1
    )

source = source.replace(
    '"model": "not_integrated",',
    '"model": detector_status()["status"],',
    1
)

start = source.index('@app.get("/api/v1/model/status")')
end = source.index('@app.post("/api/v1/inspections")', start)

source = source[:start] + '''@app.get("/api/v1/model/status")
def model_status():
    return detector_status()


''' + source[end:]

source = source.replace(
    'status="awaiting_model",\n        detections_json="[]"',
    'status="processing",\n        detections_json="[]"',
    1
)

old = '''    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not save inspection record.")
    finally:
        db.close()

    return serialize_inspection(record)'''

new = '''    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not save inspection record.")
    finally:
        db.close()

    try:
        result = infer_image_bytes(content)
        db = SessionLocal()
        try:
            saved = db.query(Inspection).filter(Inspection.id == inspection_id).first()
            saved.detections_json = __import__("json").dumps(result)
            saved.status = "completed"
            db.commit()
            db.refresh(saved)
            return serialize_inspection(saved)
        finally:
            db.close()
    except Exception as exc:
        print("NANOVISION inference failed:", repr(exc))
        db = SessionLocal()
        try:
            saved = db.query(Inspection).filter(Inspection.id == inspection_id).first()
            if saved:
                saved.status = "inference_failed"
                db.commit()
        finally:
            db.close()
        raise HTTPException(
            status_code=503,
            detail="Image was stored, but model inference failed. Check backend logs and model status."
        )'''

if old not in source:
    raise SystemExit("Could not safely locate inspection database-save block. No backend patch written.")

source = source.replace(old, new, 1)

old_serializer = '''        "detections": []
    }'''

new_serializer = '''        "detections": (
            __import__("json").loads(record.detections_json or "{}")
            .get("detections", [])
            if record.detections_json else []
        ),
        "inference": (
            __import__("json").loads(record.detections_json or "{}")
            if record.detections_json and record.detections_json != "[]"
            else None
        )
    }'''

if old_serializer not in source:
    raise SystemExit("Could not safely locate inspection serializer.")

source = source.replace(old_serializer, new_serializer, 1)
path.write_text(source, encoding="utf-8")
print("Backend integration patch applied.")
