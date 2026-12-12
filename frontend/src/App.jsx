import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion, useScroll, useSpring } from "framer-motion";
import { Activity, ArrowDown, ArrowRight, ArrowUpRight, Bot, Cpu, Database, ScanSearch, ShieldCheck, Upload, Menu, X, MessageCircle, Send, Layers3, Microscope, CircuitBoard, RefreshCw, FileImage, Zap, Code2, ExternalLink, CheckCircle2, Clock3, Image as ImageIcon, Sun, Moon } from "lucide-react";
import {
  ResponsiveContainer, AreaChart, Area, XAxis, YAxis, Tooltip, CartesianGrid
} from "recharts";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const defects = [
  ["Missing hole", "Missing or incorrectly formed drilled holes.", "01"],
  ["Mouse bite", "Irregular edge damage and material loss.", "02"],
  ["Open circuit", "Discontinuity in an intended electrical path.", "03"],
  ["Short", "Unintended electrical connection between paths.", "04"],
  ["Spur", "Unwanted copper extension or protrusion.", "05"],
  ["Spurious copper", "Unwanted residual copper on the PCB.", "06"]
];

const stages = [
  ["01", "Image acquisition", "A high-resolution PCB image enters the inspection pipeline."],
  ["02", "High-resolution tiling", "Large images are divided into overlapping 518 × 518 patches."],
  ["03", "Visual representation", "DINOv2 extracts visual features from each image patch."],
  ["04", "Object detection", "A DETR-style detection head predicts defect classes and bounding boxes."],
  ["05", "Result consolidation", "Tile predictions can be mapped back to the original image and merged."],
  ["06", "Human inspection", "Results are presented for review rather than automatically declaring a board defective."]
];

const reveal = {
  hidden: { opacity: 0, y: 38 },
  visible: { opacity: 1, y: 0, transition: { duration: .75, ease: [.2, .7, .2, 1] } }
};

function SectionTitle({ eyebrow, title, description }) {
  return (
    <motion.div className="section-title" variants={reveal}
      initial="hidden" whileInView="visible" viewport={{ once: true, amount: .2 }}>
      <span className="eyebrow">{eyebrow}</span>
      <h2>{title}</h2>
      {description && <p>{description}</p>}
    </motion.div>
  );
}

function App() {
  const { scrollYProgress } = useScroll();
  const progress = useSpring(scrollYProgress, { stiffness: 100, damping: 30 });
  const [health, setHealth] = useState(null);
  const [records, setRecords] = useState([]);
  const [analytics, setAnalytics] = useState({ activity: [], total: 0, pending: 0 });
  const [loading, setLoading] = useState(true);
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [activeInspection, setActiveInspection] = useState(null);

  const [notice, setNotice] = useState("");
  const [chat, setChat] = useState([]);
  const [chatOpen, setChatOpen] = useState(false);
  const [chatBusy, setChatBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [mobileMenu, setMobileMenu] = useState(false);
  const [active, setActive] = useState("home");
  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem("nanovision-theme");
      if (saved === "light" || saved === "dark") return saved;
    } catch {}
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("nanovision-theme", theme); } catch {}
  }, [theme]);

  const refresh = useCallback(async () => {
    try {
      const [h, r, a] = await Promise.all([
        fetch(`${API}/api/v1/health`),
        fetch(`${API}/api/v1/inspections`),
        fetch(`${API}/api/v1/analytics/overview`)
      ]);
      if (h.ok) setHealth(await h.json());
      if (r.ok) setRecords(await r.json());
      if (a.ok) setAnalytics(await a.json());
    } catch {
      setHealth({ api: "offline", model: "not_integrated", database: "unavailable", storage: "unavailable" });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 10000);
    return () => clearInterval(timer);
  }, [refresh]);

  useEffect(() => {
    const sections = document.querySelectorAll("main section[id]");
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) setActive(entry.target.id);
      });
    }, { rootMargin: "-35% 0px -55% 0px" });
    sections.forEach(section => observer.observe(section));
    return () => observer.disconnect();
  }, []);

async function uploadImage(event) {
    event.preventDefault();
    if (!file || uploading) return;

    setUploading(true);
    setNotice("");
    setActiveInspection(null);

    try {
      const body = new FormData();
      body.append("file", file);

      const response = await fetch(`${API}/api/v1/inspections`, {
        method: "POST",
        body
      });

      const queued = await response.json();
      if (!response.ok) {
        throw new Error(queued.detail || "Inspection upload failed.");
      }

      setActiveInspection(queued);
      setNotice("Image received. Inspection pipeline started.");
      setFile(null);
      event.target.reset();

      let finished = false;

      // Poll the existing inspection endpoint for real backend stages.
      for (let attempt = 0; attempt < 600; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 1200));

        const statusResponse = await fetch(
          `${API}/api/v1/inspections/${queued.id}`
        );

        if (!statusResponse.ok) {
          throw new Error("Could not retrieve inspection progress.");
        }

        const current = await statusResponse.json();
        setActiveInspection(current);

        if (current.status === "completed") {
          const inference = current.inference || {};
          const source = current.analysis_source;

          if (source === "dinov2_detr") {
            setNotice(
              `Primary detector completed: ${current.detections?.length || 0} defect detections.`
            );
          } else if (source === "groq_fallback") {
            setNotice("Primary detector returned no accepted detections. Groq visual analysis completed.");
          } else {
            setNotice("Inspection completed, but neither analysis produced a usable finding.");
          }

          finished = true;
          break;
        }

        if (current.status === "inference_failed") {
          throw new Error(
            "Both primary detection and fallback analysis were unavailable."
          );
        }
      }

      if (!finished) {
        throw new Error("Inspection is taking longer than expected. Check the inspection record.");
      }

      await refresh();

    } catch (error) {
      setNotice(`${error.message}. Check backend logs and Groq configuration.`);
    } finally {
      setUploading(false);
    }
  }
  async function sendChat(event) {
    event.preventDefault();
    if (!message.trim() || chatBusy) return;
    const question = message.trim();
    setChat(old => [...old, { role: "user", content: question }]);
    setMessage("");
    setChatBusy(true);
    try {
      const response = await fetch(`${API}/api/v1/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: question })
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Assistant unavailable");
      setChat(old => [...old, { role: "assistant", content: result.reply }]);
    } catch (error) {
      setChat(old => [...old, {
        role: "assistant",
        content: `${error.message}`
      }]);
    } finally {
      setChatBusy(false);
    }
  }

  const modelReady = health?.model === "ready";
  const inspectionInference = activeInspection?.inference || null;
  const usingGroqFallback = activeInspection?.analysis_source === "groq_fallback";
  const groqFinding = inspectionInference?.groq_fallback || null;
  const inspectionStage = activeInspection?.processing_stage || "queued";
  const inspectionFinished = ["completed", "inference_failed"].includes(activeInspection?.status);

  const nav = [
    ["home", "Home"], ["about", "About"], ["technology", "Technology"],
    ["inspection", "Inspection"], ["intelligence", "Live data"], ["research", "Research"]
  ];

  return (
    <div className={`site-shell ${theme === "dark" ? "theme-dark" : ""}`}>
      <motion.div className="scroll-progress" style={{ scaleX: progress }} />
      <div className="topline">
        <span>NANOVISION-AI / SEMICONDUCTOR INTELLIGENCE</span>
        <span>RESEARCH PLATFORM · 2026</span>
      </div>

      <header className="navbar">
        <a className="brand" href="#home" onClick={() => setMobileMenu(false)}>
          <span className="brand-mark"><CircuitBoard size={21} /></span>
          <span>NANOVISION<span className="brand-light">.AI</span></span>
        </a>
        <nav className={mobileMenu ? "nav-links open" : "nav-links"}>
          {nav.map(([id, label]) => (
            <a key={id} className={active === id ? "active" : ""}
              href={`#${id}`} onClick={() => setMobileMenu(false)}>{label}</a>
          ))}
          <a className="nav-cta" href="#inspection" onClick={() => setMobileMenu(false)}>
            Open inspection <ArrowUpRight size={15} />
          </a>
        </nav>
        <button
          type="button"
          className="theme-toggle"
          onClick={() => setTheme(t => (t === "light" ? "dark" : "light"))}
          aria-label={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}
        >
          {theme === "light" ? <Moon size={17} /> : <Sun size={17} />}
          <span>{theme === "light" ? "Dark mode" : "Light mode"}</span>
        </button>
        <button className="mobile-toggle" onClick={() => setMobileMenu(!mobileMenu)} aria-label="Toggle navigation">
          {mobileMenu ? <X /> : <Menu />}
        </button>
      </header>

      <main>
        <section id="home" className="hero">
          <div className="hero-copy">
            <motion.div initial={{ opacity: 0, y: 22 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .8 }}>
              <span className="eyebrow"><span className="live-dot" /> ADVANCED COMPUTER VISION / PCB INSPECTION</span>
              <h1>Seeing defects.<br /><span>Engineering</span><br />precision.</h1>
              <p className="hero-description">
                An intelligent semiconductor inspection platform designed to detect,
                localize, and understand printed circuit board defects through advanced deep learning.
              </p>
              <div className="hero-actions">
                <a href="#inspection" className="button-dark">Explore inspection <ArrowUpRight size={17} /></a>
                <a href="#technology" className="text-link">Explore the technology <ArrowDown size={16} /></a>
              </div>
            </motion.div>
            <div className="hero-foot">
              <span>01 — INTELLIGENT INSPECTION</span>
              <span>HIGH-RESOLUTION PCB ANALYSIS</span>
            </div>
          </div>
          <motion.div className="hero-image"
            initial={{ clipPath: "inset(50% 0 50% 0)" }}
            animate={{ clipPath: "inset(0% 0 0% 0)" }}
            transition={{ duration: 1.2, ease: [.76, 0, .24, 1] }}>
            <img src="https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=2000&q=90" alt="Macro electronic circuit board" />
            <div className="image-overlay" />
            <div className="hero-image-label"><span>FIG 01.</span> ELECTRONIC SYSTEMS / VISUAL INTELLIGENCE</div>
            <div className="hero-image-stamp"><Cpu size={22} /><span>VISION<br />SYSTEMS</span></div>
          </motion.div>
          <div className="hero-bottom"><span>SCROLL TO EXPLORE</span><span className="scroll-line" /></div>
        </section>

        <section id="about" className="intro section-pad">
          <div className="intro-aside"><span className="eyebrow">01 / THE PROJECT</span><span className="vertical-note">NANOVISION-AI — PROJECT OVERVIEW</span></div>
          <motion.div variants={reveal} initial="hidden" whileInView="visible" viewport={{ once: true }}>
            <h2>Making microscopic defects <em>visible.</em></h2>
            <div className="intro-body">
              <p>
                NANOVISION-AI is an AI-powered PCB defect inspection platform.
                It applies high-resolution computer vision to identify and localize
                manufacturing defects that can affect circuit reliability and performance.
              </p>
              <p>
                The current research implementation combines a pretrained visual
                representation model with a trainable object-detection architecture.
                The platform is designed to connect that model to a persistent,
                reviewable inspection workflow.
              </p>
            </div>
            <a href="#technology" className="underlined-link">Discover the architecture <ArrowUpRight size={16} /></a>
          </motion.div>
        </section>

        <section className="image-break">
          <img src="https://images.unsplash.com/photo-1581091226825-a6a2a5aee158?auto=format&fit=crop&w=2000&q=85" alt="Engineer working with advanced electronics" />
          <div className="image-break-caption"><span>ENGINEERING MEETS INTELLIGENCE</span><span>HIGH-RESOLUTION VISUAL ANALYSIS</span></div>
        </section>

        <section id="technology" className="technology section-pad">
          <SectionTitle eyebrow="02 / THE TECHNOLOGY"
            title={<>A modern vision architecture.<br /><em>Built for detail.</em></>}
            description="The current research implementation combines pretrained visual representations with a trainable object-detection head." />
          <div className="architecture-grid">
            <div className="architecture-visual">
              <div className="architecture-top"><span>MODEL PIPELINE</span><span>01 — 05</span></div>
              <div className="architecture-flow">
                {[
                  ["INPUT", "518 × 518 RGB IMAGE", <ImageIcon />],
                  ["BACKBONE", "DINOv2 ViT-Base / 14", <Cpu />],
                  ["FEATURES", "1,370 TOKENS × 768", <Layers3 />],
                  ["DETECTION", "100 OBJECT QUERIES", <ScanSearch />],
                  ["OUTPUT", "6 DEFECT CLASSES + BOXES", <ShieldCheck />]
                ].map((item, i) => (
                  <motion.div className="flow-node" key={item[0]} variants={reveal}
                    initial="hidden" whileInView="visible" viewport={{ once: true }}>
                    <span className="flow-number">0{i + 1}</span>
                    <div><small>{item[0]}</small><strong>{item[1]}</strong></div>
                    <span className="flow-icon">{item[2]}</span>
                  </motion.div>
                ))}
              </div>
              <p className="architecture-footnote">Conceptual representation of the implemented model pipeline.</p>
            </div>
            <div className="architecture-details">
              <article><span className="eyebrow">01 / BACKBONE</span><h3>DINOv2 Base</h3><p>Pretrained self-supervised visual features from a DINOv2 Vision Transformer. The backbone weights are frozen while the trainable detection components learn the PCB defect task.</p></article>
              <article><span className="eyebrow">02 / DETECTION HEAD</span><h3>DETR-style decoder</h3><p>Learned object queries predict defect categories and normalized bounding boxes using a transformer decoder and matching-based training.</p></article>
              <article><span className="eyebrow">03 / HIGH RESOLUTION</span><h3>518 × 518 patches</h3><p>Overlapping tiles preserve local visual detail. Predictions can be mapped back to the original image and consolidated.</p></article>
              <article><span className="eyebrow">04 / RESPONSIBLE OUTPUT</span><h3>Human review</h3><p>Detections are decision-support signals. The platform does not automatically certify or reject a manufactured board.</p></article>
            </div>
          </div>
        </section>

        <section className="defects section-pad">
          <SectionTitle eyebrow="03 / DEFECT TAXONOMY"
            title={<>Six defect classes.<br /><em>One inspection workflow.</em></>}
            description="The research dataset contains six PCB defect categories used by the current detector." />
          <div className="defect-grid">
            {defects.map(([name, desc, num], i) => (
              <motion.article key={name} className="defect-card" variants={reveal}
                initial="hidden" whileInView="visible" viewport={{ once: true }}>
                <div className="defect-card-top"><span>CLASS {num}</span><ArrowUpRight size={17} /></div>
                <div className={`defect-art defect-art-${i}`}><div className="defect-crosshair" /><span>{num}</span></div>
                <h3>{name}</h3><p>{desc}</p>
              </motion.article>
            ))}
          </div>
        </section>

        <section id="inspection" className="inspection-section section-pad">
          <SectionTitle eyebrow="04 / INSPECTION STUDIO"
            title={<>From image to<br /><em>inspection record.</em></>}
            description="Upload a PCB image for real inference using the trained DINOv2 and DETR detector." />
          <div className="inspection-layout">
            <form className="upload-panel" onSubmit={uploadImage}>
              <div className="panel-heading">
                <div><span className="eyebrow">NEW INSPECTION</span><h3>Upload PCB image</h3></div>
                <Upload size={23} />
              </div>
              <label className="dropzone">
                <input type="file" accept="image/png,image/jpeg,image/webp" onChange={e => setFile(e.target.files?.[0] || null)} />
                <div className="upload-symbol"><Upload size={25} /></div>
                <strong>{file ? file.name : "Drop an image here"}</strong>
                <span>or click to browse · JPG, PNG, WEBP · max 15 MB</span>
              </label>
              <button className="button-dark full-button" disabled={!file || uploading}>
                {uploading ? "Inspecting..." : "Run PCB inspection"} <ArrowUpRight size={16} />
              </button>
              {notice && <p className="notice">{notice}</p>}
              <p className="fine-print">Images are stored by the backend. No defect predictions are fabricated while the model is unavailable.</p>
            </form>
            <div className="inspection-status">
              <div className="panel-heading">
                <div><span className="eyebrow">SYSTEM READINESS</span><h3>Live system status</h3></div>
                <RefreshCw size={20} />
              </div>
              <div className="status-row"><span>API service</span><strong className={health?.api === "online" ? "status-good" : "status-warn"}><i />{health?.api || "Connecting"}</strong></div>
              <div className="status-row"><span>Detection model</span><strong className={modelReady ? "status-good" : "status-warn"}><i />{modelReady ? "Ready" : "Not integrated"}</strong></div>
              <div className="status-row"><span>Database</span><strong><i />{health?.database || "Checking"}</strong></div>
              <div className="status-row"><span>Image storage</span><strong><i />{health?.storage || "Checking"}</strong></div>
              <div className="model-callout">
                <Cpu size={22} />
                <div><strong>{modelReady ? "Detector loaded" : "Model unavailable"}</strong>
                  <p>{modelReady ? "The backend has loaded the trained checkpoint." : (health?.model === "error" ? "Model initialization failed. Check backend logs." : "Waiting for model initialization.")}</p>
                </div>
              </div>
            </div>

          </div>

          {activeInspection && (
            <motion.div
              className="inspection-results"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
            >
              <div className="inspection-results-heading">
                <div>
                  <span className="eyebrow">INSPECTION PIPELINE / {activeInspection.id.slice(0, 8)}</span>
                  <h3>
                    {activeInspection.status === "processing"
                      ? "Analysing your PCB."
                      : "Inspection report."}
                  </h3>
                </div>
                <span className={`inspection-state ${inspectionFinished ? "finished" : "running"}`}>
                  <i /> {activeInspection.status.replaceAll("_", " ")}
                </span>
              </div>

              <div className={`inspection-progress ${inspectionFinished ? "is-finished" : ""}`}>
                <div className="inspection-progress-track">
                  <motion.div
                    className="inspection-progress-fill"
                    animate={{
                      width: inspectionFinished ? "100%" :
                        inspectionStage === "groq_fallback" ? "78%" :
                        inspectionStage === "primary_detection" ? "42%" : "12%"
                    }}
                    transition={{ duration: 0.7 }}
                  />
                </div>

                <div className="inspection-stage-grid">
                  <div className={`inspection-stage ${inspectionStage !== "queued" ? "stage-active" : ""}`}>
                    <span>01</span><strong>Image received</strong>
                    <small>Upload and validation</small>
                  </div>
                  <div className={`inspection-stage ${["primary_detection", "groq_fallback", "completed"].includes(inspectionStage) ? "stage-active" : ""}`}>
                    <span>02</span><strong>DINOv2 detector</strong>
                    <small>Primary defect analysis</small>
                  </div>
                  <div className={`inspection-stage ${["groq_fallback", "completed"].includes(inspectionStage) && usingGroqFallback ? "stage-active" : ""}`}>
                    <span>03</span><strong>Groq vision</strong>
                    <small>Independent fallback analysis</small>
                  </div>
                  <div className={`inspection-stage ${inspectionFinished ? "stage-active" : ""}`}>
                    <span>04</span><strong>Inspection report</strong>
                    <small>Results and evidence</small>
                  </div>
                </div>
              </div>

              {!inspectionFinished && (
                <div className="inspection-live-message">
                  <span className="inspection-scan-dot" />
                  <span>
                    {inspectionStage === "groq_fallback"
                      ? "No accepted primary detections. Groq is examining the uploaded image."
                      : inspectionStage === "primary_detection"
                        ? "DINOv2 is analysing image tiles and evaluating defect queries."
                        : "Preparing the inspection pipeline."}
                  </span>
                  <span className="inspection-live-loader" />
                </div>
              )}

              {inspectionFinished && (
                <div className="inspection-report">
                  {usingGroqFallback && groqFinding && (
                    <article className="result-card result-groq">
                      <div className="result-card-heading">
                        <div>
                          <span className="eyebrow">SECONDARY VISUAL ANALYSIS</span>
                          <h4>Groq AI assessment</h4>
                        </div>
                        <span className="result-source">GROQ VISION</span>
                      </div>

                      <div className="result-finding">
                        {groqFinding.status === "defect_suspected"
                          ? groqFinding.defect_class.replaceAll("_", " ")
                          : groqFinding.status.replaceAll("_", " ")}
                      </div>

                      <p className="result-summary">{groqFinding.summary}</p>

                      <div className="result-detail-grid">
                        <div><span>Visual evidence</span><p>{groqFinding.visual_evidence}</p></div>
                        <div><span>Approximate location</span><p>{groqFinding.location}</p></div>
                        <div><span>Severity estimate</span><p>{groqFinding.severity}</p></div>
                        <div><span>Verification</span><p>{groqFinding.recommended_verification}</p></div>
                      </div>

                      <div className="result-uncertainty">
                        <strong>Limitations and uncertainty</strong>
                        <p>{groqFinding.uncertainty}</p>
                      </div>

                      <p className="result-disclaimer">
                        Independent generative visual assessment. This is not a trained detector
                        prediction, calibrated probability, confirmed electrical diagnosis, or
                        verified bounding-box localization.
                      </p>
                    </article>
                  )}

                  {activeInspection.analysis_source === "dinov2_detr" && (
                    <article className="result-card result-primary">
                      <div className="result-card-heading">
                        <div>
                          <span className="eyebrow">PRIMARY MODEL OUTPUT</span>
                          <h4>DINOv2 + DETR detections</h4>
                        </div>
                        <span className="result-source">TRAINED DETECTOR</span>
                      </div>
                      <div className="result-finding">
                        {activeInspection.detections.length} defect detection(s)
                      </div>
                      <div className="result-detection-list">
                        {activeInspection.detections.map((d, index) => (
                          <div className="result-detection-row" key={index}>
                            <strong>{d.class_name.replaceAll("_", " ")}</strong>
                            <span>{(d.confidence * 100).toFixed(2)}% softmax score</span>
                            <small>Box: {d.box.map(v => Math.round(v)).join(", ")}</small>
                          </div>
                        ))}
                      </div>
                      <p className="result-disclaimer">
                        Detection scores are model outputs, not calibrated probabilities.
                        The primary detector's original predictions are shown without Groq substitution.
                      </p>
                    </article>
                  )}

                  {!usingGroqFallback && activeInspection.analysis_source !== "dinov2_detr" && (
                    <article className="result-card result-neutral">
                      <span className="eyebrow">NO VERIFIED FINDING</span>
                      <h4>Inspection inconclusive</h4>
                      <p>
                        {inspectionInference?.fallback_error
                          ? "Groq visual analysis could not be completed. No defect has been fabricated."
                          : "Neither analysis produced an accepted defect finding. This does not establish that the PCB is defect-free."}
                      </p>
                    </article>
                  )}
                </div>
              )}
            </motion.div>
          )}
        </section>

        <section id="intelligence" className="intelligence section-pad">
          <SectionTitle eyebrow="05 / PROJECT INTELLIGENCE"
            title={<>The project, in <em>real time.</em></>}
            description="Live information from the backend, database, and inspection records. Values refresh automatically." />
          <div className="metrics-grid">
            {[
              [String(analytics.total ?? records.length).padStart(2, "0"), "Inspection records", "Database-backed"],
              [String(analytics.pending ?? 0).padStart(2, "0"), "Awaiting model", "Pending inference"],
              [modelReady ? "ONLINE" : "PENDING", "Model availability", "Backend-reported"],
              [health?.database || "CHECKING", "Database", "Connection status"]
            ].map(([value, label, sub]) => (
              <div className="metric" key={label}><span className="metric-label">{label}</span><strong>{value}</strong><span className="metric-sub">{sub}</span></div>
            ))}
          </div>
          <div className="analytics-grid">
            <div className="chart-panel">
              <div className="panel-heading"><div><span className="eyebrow">INSPECTION ACTIVITY</span><h3>Activity overview</h3></div><Activity /></div>
              <div className="chart">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={analytics.activity || []}>
                    <defs><linearGradient id="fill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#c3f36b" stopOpacity={.5} />
                      <stop offset="100%" stopColor="#c3f36b" stopOpacity={0} />
                    </linearGradient></defs>
                    <CartesianGrid stroke="#deded8" vertical={false} />
                    <XAxis dataKey="day" tickLine={false} axisLine={false} />
                    <YAxis allowDecimals={false} tickLine={false} axisLine={false} />
                    <Tooltip />
                    <Area type="monotone" dataKey="inspections" stroke="#222" strokeWidth={2} fill="url(#fill)" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <p className="fine-print">Based on actual inspection records returned by the API.</p>
            </div>
            <div className="records-panel">
              <div className="panel-heading"><div><span className="eyebrow">DATABASE</span><h3>Recent inspections</h3></div><Database /></div>
              {loading ? <p className="empty-state">Loading records...</p> :
                records.length === 0 ? <p className="empty-state">No inspection records yet. Upload a PCB image to begin.</p> :
                  records.slice(0, 7).map(record => (
                    <div className="record-row" key={record.id}>
                      <FileImage size={17} />
                      <div><strong>{record.file_name}</strong><span>{new Date(record.created_at).toLocaleString()}</span></div>
                      <small>{record.status}</small>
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
                    </div>
                  ))}
              <button className="refresh-button" onClick={refresh}><RefreshCw size={14} /> Refresh records</button>
            </div>
          </div>
        </section>

        <section className="workflow section-pad">
          <SectionTitle eyebrow="06 / HOW IT WORKS"
            title={<>A transparent path from<br /><em>pixels to insight.</em></>} />
          <div className="workflow-list">
            {stages.map(([number, title, description]) => (
              <motion.div className="workflow-row" key={number} variants={reveal}
                initial="hidden" whileInView="visible" viewport={{ once: true }}>
                <span>{number}</span><h3>{title}</h3><p>{description}</p><ArrowUpRight size={18} />
              </motion.div>
            ))}
          </div>
        </section>

        <section id="research" className="research-section">
          <div className="research-image">
            <img src="https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=1800&q=85" alt="Macro view of electronics" />
          </div>
          <div className="research-copy">
            <span className="eyebrow">07 / RESEARCH & DEVELOPMENT</span>
            <h2>Built on research.<br /><em>Designed for application.</em></h2>
            <p>
              The project uses a PCB defect dataset and a DINOv2-based DETR-style detector.
              The research workflow includes board-level data splitting, high-resolution
              tile generation, model fine-tuning, and a final evaluation process.
            </p>
            <div className="research-facts">
              <div><strong>06</strong><span>DEFECT CLASSES</span></div>
              <div><strong>518</strong><span>PATCH SIZE</span></div>
              <div><strong>100</strong><span>OBJECT QUERIES</span></div>
            </div>
            <a href="#inspection" className="button-light">Explore inspection studio <ArrowUpRight size={16} /></a>
          </div>
        </section>

        <section className="closing section-pad">
          <span className="eyebrow">NANOVISION-AI / THE NEXT STEP</span>
          <h2>Precision starts<br />with <em>what we see.</em></h2>
          <a href="#home" className="underlined-link">Back to the beginning <ArrowUpRight size={16} /></a>
        </section>
      </main>

      <footer>
        <a className="brand" href="#home"><span className="brand-mark"><CircuitBoard size={20} /></span>NANOVISION<span className="brand-light">.AI</span></a>
        <span>SEMICONDUCTOR INTELLIGENCE PLATFORM</span>
        <span>© 2026 NANOVISION-AI</span>
      </footer>

      <button className="chat-launcher" onClick={() => setChatOpen(true)} aria-label="Open AI assistant">
        <MessageCircle size={21} /><span>Ask Nano AI</span>
      </button>

      <AnimatePresence>
        {chatOpen && (
          <motion.div className="chat-window" initial={{ opacity: 0, y: 25, scale: .96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 20 }}>
            <div className="chat-header">
              <div><Bot /><span><strong>Nano AI Assistant</strong><small>PROJECT KNOWLEDGE ASSISTANT</small></span></div>
              <button onClick={() => setChatOpen(false)} aria-label="Close assistant"><X /></button>
            </div>
            <div className="chat-messages">
              {chat.length === 0 && (
                <div className="chat-welcome">
                  <Bot size={30} /><h3>Explore NANOVISION-AI.</h3>
                  <p>Ask about the model architecture, dataset, defect classes, or inspection workflow.</p>
                  <div className="suggestions">
                    {["Explain DINOv2", "What defects can it detect?", "How does inspection work?"].map(q =>
                      <button key={q} onClick={() => setMessage(q)}>{q}</button>)}
                  </div>
                </div>
              )}
              {chat.map((item, index) => <div key={index} className={`chat-bubble ${item.role}`}>{item.content}</div>)}
              {chatBusy && <div className="chat-bubble assistant">Thinking...</div>}
            </div>
            <form className="chat-form" onSubmit={sendChat}>
              <input value={message} onChange={e => setMessage(e.target.value)} placeholder="Ask about the project..." />
              <button disabled={chatBusy || !message.trim()} aria-label="Send message"><Send size={17} /></button>
            </form>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default App;
