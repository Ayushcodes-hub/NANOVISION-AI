from pathlib import Path

path = Path(r"C:/Users/Admin/Downloads/NANOVISION-AI/frontend/src/App.jsx")
source = path.read_text(encoding="utf-8-sig")

source = source.replace(
    'setNotice("Inspection record created. The trained detection model is not connected yet.");',
    'setNotice(`Inspection completed: ${result.inference?.detection_count ?? result.detections?.length ?? 0} detections returned by the model.`);'
)

source = source.replace(
    'description="Upload a PCB image to create a persistent inspection record. Actual defect predictions will become available after model integration."',
    'description="Upload a PCB image for real inference using the trained DINOv2 and DETR detector."'
)

source = source.replace(
    '{uploading ? "Uploading..." : "Create inspection record"}',
    '{uploading ? "Inspecting..." : "Run PCB inspection"}'
)

source = source.replace(
    '{modelReady ? "Model available" : "Model integration pending"}',
    '{modelReady ? "Detector loaded" : "Model unavailable"}'
)

source = source.replace(
    '{modelReady ? "The backend reports that the detector is ready." : "The trained checkpoint must be loaded into the inference service before predictions can be made."}',
    '{modelReady ? "The backend has loaded the trained checkpoint." : (health?.model === "error" ? "Model initialization failed. Check backend logs." : "Waiting for model initialization.")}'
)

old = '''                      <small>{record.status}</small>
                    </div>'''

new = '''                      <small>{record.status}</small>
                      {record.detections?.length > 0 && (
                        <span className="record-detection-count">
                          {record.detections.length} detections
                        </span>
                      )}
                      {record.detections?.length > 0 && (
                        <details className="record-detection-details">
                          <summary>View results</summary>
                          {record.detections.map((d, i) => (
                            <div key={i}>
                              <strong>{d.class_name.replaceAll("_", " ")}</strong>
                              <span>{(d.confidence * 100).toFixed(1)}% confidence</span>
                              <span>Box: {d.box.map(v => Math.round(v)).join(", ")}</span>
                            </div>
                          ))}
                        </details>
                      )}
                    </div>'''

if old not in source:
    raise SystemExit("Could not locate frontend inspection record display.")

source = source.replace(old, new, 1)
path.write_text(source, encoding="utf-8")
print("Frontend results display patch applied.")
