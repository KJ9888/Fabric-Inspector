import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Box,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  Eye,
  FileImage,
  Filter,
  Grid,
  History,
  Layers,
  Maximize2,
  Play,
  RefreshCw,
  Scan,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  Thermometer,
  Trash2,
  Upload,
  Wifi,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

const DEFAULT_API_URL =
  typeof window !== "undefined" && window.location.hostname
    ? `http://${window.location.hostname}:8000`
    : "http://10.131.81.57:8000";

export default function FabricInspectorApp() {
  // Navigation & Connection
  const [activeTab, setActiveTab] = useState("studio"); // studio | models | benchmarks | history
  const [apiBaseUrl, setApiBaseUrl] = useState(DEFAULT_API_URL);
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [benchmarks, setBenchmarks] = useState(null);
  const [historyData, setHistoryData] = useState({ stats: null, items: [] });
  const [telemetry, setTelemetry] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);

  // Image & File State
  const [selectedFile, setSelectedFile] = useState(null);
  const [imageElement, setImageElement] = useState(null);
  const [imageDims, setImageDims] = useState({ width: 0, height: 0 });
  const [activeSampleName, setActiveSampleName] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  // Inference Mode & Parameters
  const [inspectionMode, setInspectionMode] = useState("all"); // all | detect | segment | classify
  const [detConf, setDetConf] = useState(0.25);
  const [detIou, setDetIou] = useState(0.45);
  const [detTta, setDetTta] = useState(false);

  const [segModelChoice, setSegModelChoice] = useState("all"); // all | yolo11m_seg_opt | yolo11m_seg_patches | yolo11m_seg_prev
  const [segOptConf, setSegOptConf] = useState(0.10);
  const [segOptPatch, setSegOptPatch] = useState(256);
  const [segPatchesConf, setSegPatchesConf] = useState(0.05);
  const [segPatchesPatch, setSegPatchesPatch] = useState(640);
  const [segPrevConf, setSegPrevConf] = useState(0.10);
  const [segPrevPatch, setSegPrevPatch] = useState(256);

  // Canvas Overlay Visibility Toggles
  const [showDetBoxes, setShowDetBoxes] = useState(true);
  const [showSegOpt, setShowSegOpt] = useState(true);
  const [showSegPatches, setShowSegPatches] = useState(true);
  const [showSegPrev, setShowSegPrev] = useState(true);
  const [showSliceGrid, setShowSliceGrid] = useState(false);
  const [showGradCam, setShowGradCam] = useState(false);
  const [canvasZoom, setCanvasZoom] = useState(1.0);

  // Results & Loading State
  const [isRunning, setIsRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [resultData, setResultData] = useState(null);
  const [activeDefectIndex, setActiveDefectIndex] = useState(0);
  const [uploadingPrevModel, setUploadingPrevModel] = useState(false);

  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);
  const modelUploadInputRef = useRef(null);

  const cleanBaseUrl = apiBaseUrl.replace(/\/+$/, "");

  // Fetch Backend Health, Samples, Benchmarks, History, and ESP32 Telemetry
  const fetchSystemData = useCallback(async () => {
    try {
      const [hRes, sRes, bRes, histRes, tRes] = await Promise.all([
        fetch(`${cleanBaseUrl}/health`),
        fetch(`${cleanBaseUrl}/samples`),
        fetch(`${cleanBaseUrl}/benchmarks`),
        fetch(`${cleanBaseUrl}/history?limit=40`),
        fetch(`${cleanBaseUrl}/telemetry?points=30`),
      ]);
      if (hRes.ok) {
        const hJson = await hRes.json();
        setHealth(hJson);
        setBackendOnline(true);
      } else {
        setBackendOnline(false);
      }
      if (sRes.ok) {
        const sJson = await sRes.json();
        setSamples(sJson.samples || []);
      }
      if (bRes.ok) {
        setBenchmarks(await bRes.json());
      }
      if (histRes.ok) {
        setHistoryData(await histRes.json());
      }
      if (tRes.ok) {
        setTelemetry(await tRes.json());
      }
    } catch {
      setBackendOnline(false);
    }
  }, [cleanBaseUrl]);

  useEffect(() => {
    fetchSystemData();
  }, [fetchSystemData]);

  // Poll ESP32 DHT22 /telemetry every 3 seconds (matches ESP32 delay(3000))
  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`${cleanBaseUrl}/telemetry?points=30`);
        if (res.ok) {
          setTelemetry(await res.json());
          setBackendOnline(true);
        }
      } catch {
        // ignore transient network poll errors
      }
    }, 3000);
    return () => clearInterval(timer);
  }, [cleanBaseUrl]);

  // Load Image into HTMLImageElement for Canvas Rendering
  const loadFileIntoCanvas = (file, sampleTitle = "") => {
    if (!file) return;
    setSelectedFile(file);
    setActiveSampleName(sampleTitle || file.name);
    setErrorMsg("");

    const reader = new FileReader();
    reader.onload = (ev) => {
      const img = new Image();
      img.onload = () => {
        setImageElement(img);
        setImageDims({ width: img.width, height: img.height });
        setCanvasZoom(1.0);
      };
      img.src = ev.target.result;
    };
    reader.readAsDataURL(file);
  };

  // Load 1-Click Verified Test Sample from Backend
  const loadSampleImage = async (sample) => {
    try {
      setErrorMsg("");
      const res = await fetch(`${cleanBaseUrl}${sample.url}`);
      if (!res.ok) throw new Error(`Could not load sample ${sample.filename}`);
      const blob = await res.blob();
      const file = new File([blob], sample.filename, {
        type: blob.type || "image/png",
      });
      setResultData(null);
      loadFileIntoCanvas(file, sample.filename);
    } catch (err) {
      setErrorMsg(err.message || "Failed to load sample image from backend.");
    }
  };

  // Draw Original Image + Multi-Model Vector Overlays on HTML5 Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageElement) return;

    const ctx = canvas.getContext("2d");
    const w = imageElement.width;
    const h = imageElement.height;
    canvas.width = w;
    canvas.height = h;

    // 1. Base Fabric Image — Always converted to pure Grayscale (matching OpenCV cv2.COLOR_BGR2GRAY)
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(imageElement, 0, 0, w, h);
    try {
      const imgData = ctx.getImageData(0, 0, w, h);
      const px = imgData.data;
      for (let i = 0; i < px.length; i += 4) {
        const gray = Math.round(0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2]);
        px[i] = gray;
        px[i + 1] = gray;
        px[i + 2] = gray;
      }
      ctx.putImageData(imgData, 0, 0);
    } catch {
      // fallback if cross-origin taint occurs
    }

    // 2. ResNet18 Grad-CAM Heatmap Overlay
    const camGrid =
      resultData?.classification?.resnet18?.activation_map_28x28 ||
      resultData?.resnet18?.activation_map_28x28;
    if (showGradCam && camGrid && camGrid.length > 0) {
      const rows = camGrid.length;
      const cols = camGrid[0].length;
      const cellW = w / cols;
      const cellH = h / rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = camGrid[r][c];
          if (val > 0.15) {
            const alpha = Math.min(0.55, val * 0.6);
            const hue = Math.round((1.0 - val) * 240); // Blue (low) -> Red (high)
            ctx.fillStyle = `hsla(${hue}, 95%, 50%, ${alpha})`;
            ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
          }
        }
      }
    }

    // 3. Optional 256×256 Sliding Window Slice Grid Visualization
    if (showSliceGrid) {
      const pSize = segOptPatch || 256;
      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = Math.max(1, Math.round(w / 1200));
      ctx.setLineDash([6, 6]);
      for (let x = pSize; x < w; x += pSize) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      for (let y = pSize; y < h; y += pSize) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
      ctx.restore();
    }

    if (!resultData) return;

    // Helper to draw a list of polygon segments with custom stroke/fill
    const drawPolygonList = (polygons, strokeColor, fillColor, labelPrefix = "") => {
      if (!polygons || polygons.length === 0) return;
      const strokeW = Math.max(2.5, Math.min(6, w / 650));
      polygons.forEach((poly, idx) => {
        const pts = Array.isArray(poly.polygon) ? poly.polygon : poly;
        if (!pts || pts.length < 3) return;
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i][0], pts[i][1]);
        }
        ctx.closePath();
        ctx.fillStyle = fillColor;
        ctx.fill();
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = strokeW;
        ctx.stroke();

        // High-visibility target halo around segmented defect so it stands out even on 4096×256 strips
        const xs = pts.map((p) => p[0]);
        const ys = pts.map((p) => p[1]);
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        const minY = Math.min(...ys);
        const maxY = Math.max(...ys);
        const pad = Math.max(14, Math.round(Math.max(w, h) / 140));
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = Math.max(2, strokeW * 0.85);
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(
          Math.max(2, minX - pad),
          Math.max(2, minY - pad),
          Math.min(w - 4, maxX - minX + pad * 2),
          Math.min(h - 4, maxY - minY + pad * 2)
        );
        ctx.setLineDash([]);

        // Label badge near first vertex or centroid
        const lx = poly.centroid ? poly.centroid[0] : (minX + maxX) / 2;
        const ly = poly.centroid ? poly.centroid[1] : minY;
        const confTxt =
          poly.confidence !== undefined
            ? ` ${(poly.confidence * 100).toFixed(0)}%`
            : "";
        const tag = `${labelPrefix || "Seg"} #${idx + 1}${confTxt}`;
        const fontSize = Math.max(12, Math.min(22, Math.round(h / 18)));
        ctx.font = `bold ${fontSize}px Inter, system-ui, sans-serif`;
        const textW = ctx.measureText(tag).width;
        const bx = Math.max(4, Math.min(w - textW - 14, lx - textW / 2));
        const by = Math.max(fontSize + 6, ly - 10);

        ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
        ctx.fillRect(bx - 5, by - fontSize, textW + 10, fontSize + 6);
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(bx - 5, by - fontSize, textW + 10, fontSize + 6);
        ctx.fillStyle = strokeColor;
        ctx.fillText(tag, bx, by - 2);
        ctx.restore();
      });
    };

    // 4. Render Segmentation Polygons by Model
    if (resultData.segmentation?.models) {
      const m = resultData.segmentation.models;
      if (showSegOpt && m.yolo11m_seg_opt?.segments) {
        drawPolygonList(
          m.yolo11m_seg_opt.segments,
          "#38bdf8",
          "rgba(56, 189, 248, 0.25)",
          "Seg-Opt"
        );
      }
      if (showSegPatches && m.yolo11m_seg_patches?.segments) {
        drawPolygonList(
          m.yolo11m_seg_patches.segments,
          "#10b981",
          "rgba(16, 185, 129, 0.25)",
          "Seg-Patch"
        );
      }
      if (showSegPrev && m.yolo11m_seg_prev?.segments) {
        drawPolygonList(
          m.yolo11m_seg_prev.segments,
          "#f43f5e",
          "rgba(244, 63, 94, 0.28)",
          "Seg-Sem"
        );
      }
    } else if (resultData.polygons || resultData.segments) {
      // Single /predict/segment response (100% compatible with Colab format)
      const list = resultData.segments || resultData.polygons || [];
      drawPolygonList(
        list,
        resultData.color || "#38bdf8",
        "rgba(56, 189, 248, 0.26)",
        "Defect"
      );
    }

    // 5. Render YOLO11m Object Detection Bounding Boxes
    const detections =
      resultData.detection?.predictions || resultData.predictions || [];
    if (showDetBoxes && detections.length > 0) {
      const boxStroke = Math.max(2.5, Math.min(5, w / 300));
      detections.forEach((pred) => {
        const [x1, y1, x2, y2] = pred.box;
        const color = pred.color || "#ef4444";
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = boxStroke;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        ctx.fillStyle = "rgba(239, 68, 68, 0.12)";
        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);

        const label = `${pred.class} (${(pred.confidence * 100).toFixed(0)}%)`;
        const fontSize = Math.max(12, Math.min(18, Math.round(w / 32)));
        ctx.font = `bold ${fontSize}px Inter, system-ui, sans-serif`;
        const tw = ctx.measureText(label).width;
        const ty = y1 > fontSize + 10 ? y1 - 6 : y1 + fontSize + 6;

        ctx.fillStyle = color;
        ctx.fillRect(x1, ty - fontSize, tw + 10, fontSize + 6);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, x1 + 5, ty - 2);
        ctx.restore();
      });
    }
  }, [
    imageElement,
    resultData,
    showDetBoxes,
    showSegOpt,
    showSegPatches,
    showSegPrev,
    showSliceGrid,
    showGradCam,
    segOptPatch,
  ]);

  // Execute Inspection against FastAPI Backend
  const runInspection = async (overrideMode = null) => {
    const modeToRun = overrideMode || inspectionMode;
    if (!selectedFile) {
      setErrorMsg("Please upload a fabric image or click one of the verified test samples above.");
      return;
    }

    setIsRunning(true);
    setErrorMsg("");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      let endpoint = `${cleanBaseUrl}/predict/all`;
      if (modeToRun === "detect") {
        endpoint = `${cleanBaseUrl}/predict/detect?conf=${detConf}&iou=${detIou}&tta=${detTta}`;
      } else if (modeToRun === "segment") {
        const pSize =
          segModelChoice === "yolo11m_seg_patches"
            ? segPatchesPatch
            : segModelChoice === "yolo11m_seg_prev"
            ? segPrevPatch
            : segOptPatch;
        const cVal =
          segModelChoice === "yolo11m_seg_patches"
            ? segPatchesConf
            : segModelChoice === "yolo11m_seg_prev"
            ? segPrevConf
            : segOptConf;
        endpoint = `${cleanBaseUrl}/predict/segment?model_key=${segModelChoice}&patch_size=${pSize}&conf=${cVal}`;
      } else if (modeToRun === "classify") {
        endpoint = `${cleanBaseUrl}/predict/classify?Classifier=both`;
      } else {
        formData.append("det_conf", String(detConf));
        formData.append("det_iou", String(detIou));
        formData.append("det_tta", String(detTta));
        formData.append("seg_opt_conf", String(segOptConf));
        formData.append("seg_opt_patch", String(segOptPatch));
        formData.append("seg_patches_conf", String(segPatchesConf));
        formData.append("seg_patches_patch", String(segPatchesPatch));
        formData.append("seg_prev_conf", String(segPrevConf));
        formData.append("seg_prev_patch", String(segPrevPatch));
      }

      const response = await fetch(endpoint, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errJson = await response.json().catch(() => ({}));
        throw new Error(errJson.detail || `HTTP ${response.status} from server`);
      }

      const data = await response.json();
      if (data.grayscale_image) {
        const gImg = new Image();
        gImg.onload = () => setImageElement(gImg);
        gImg.src = data.grayscale_image;
      }
      setActiveDefectIndex(0);
      setResultData({ ...data, _mode: modeToRun });
      fetchSystemData();
    } catch (err) {
      setErrorMsg(
        err.message ||
          "Could not reach FastAPI server. Make sure uvicorn main:app --port 8000 is running."
      );
    } finally {
      setIsRunning(false);
    }
  };

  // Upload / Hot-Swap Model #6 (.pt file)
  const handleUploadPrevSegModel = async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setUploadingPrevModel(true);
    setErrorMsg("");
    try {
      const fd = new FormData();
      fd.append("file", f);
      const res = await fetch(`${cleanBaseUrl}/models/upload-prev-seg`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      await fetchSystemData();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setUploadingPrevModel(false);
    }
  };

  // Export Current Annotated Canvas as PNG
  const downloadCanvasImage = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = `inspected_${activeSampleName || "fabric"}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  // Extract normalized display fields from resultData regardless of single-mode or unified mode
  const detResults = resultData?.detection || (resultData?.predictions ? resultData : null);
  const segResults =
    resultData?.segmentation ||
    (resultData?.polygons
      ? {
          total_segments: resultData.detected_segments,
          polygons: resultData.polygons,
          segments: resultData.segments || [],
          models: resultData.model_runs
            ? Object.fromEntries(resultData.model_runs.map((r) => [r.model, r]))
            : { [resultData.model || "yolo11m_seg_opt"]: resultData },
        }
      : null);
  const clsResults =
    resultData?.classification ||
    (resultData?.consensus
      ? {
          consensus_class: resultData.consensus.predicted_class,
          consensus_defect_prob: resultData.consensus.defect_probability,
          classifiers_agree: resultData.consensus.models_agree,
          resnet18: resultData.resnet18,
          rf_texture: resultData.rf_texture,
        }
      : null);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Header */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-30">
        <div className="max-w-[1600px] mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-sky-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-sky-500/20">
              <Scan className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-bold tracking-tight text-white">
                  FabricVision 6-Model Inspection Studio
                </h1>
                <span className="text-xs px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-400 border border-sky-500/30 font-medium">
                  v2.0 Multi-Model API
                </span>
              </div>
              <p className="text-xs text-slate-400">
                YOLO11m Detection • 3× Sliced Segmentation (Opt 256px, Patches 640px, Semantic 256px) • ResNet18 • GLCM+LBP RF
              </p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex items-center gap-1 bg-slate-950/90 p-1 rounded-xl border border-slate-800">
            {[
              { id: "studio", label: "Inspection Studio", icon: Scan },
              { id: "models", label: `6-Model Hub (${health?.active_models_count || 0}/6)`, icon: Cpu },
              { id: "benchmarks", label: "Colab Benchmarks", icon: BarChart3 },
              { id: "history", label: "Inspection Logs", icon: History },
            ].map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id)}
                  className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                    active
                      ? "bg-sky-600 text-white shadow-sm"
                      : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {t.label}
                </button>
              );
            })}
          </nav>

          {/* Backend Status, ESP32 Telemetry & URL Bar */}
          <div className="flex flex-wrap items-center gap-2">
            {/* ESP32 DHT22 Live Telemetry Badge */}
            <div
              className={`flex items-center gap-2 px-2.5 py-1 rounded-full text-xs font-medium border ${
                telemetry?.online
                  ? "bg-cyan-500/10 text-cyan-300 border-cyan-500/30"
                  : telemetry?.latest
                  ? "bg-amber-500/10 text-amber-300 border-amber-500/30"
                  : "bg-slate-800/80 text-slate-400 border-slate-700"
              }`}
              title="ESP32 DHT22 Telemetry (POST http://10.118.41.57:8000/telemetry)"
            >
              <Thermometer className="w-3.5 h-3.5 text-cyan-400" />
              {telemetry?.latest ? (
                <span>
                  ESP32 DHT22:{" "}
                  <strong className="text-white">
                    {telemetry.latest.temperature}°C
                  </strong>{" "}
                  |{" "}
                  <strong className="text-white">
                    {telemetry.latest.humidity}% RH
                  </strong>{" "}
                  ({telemetry.online ? "LIVE" : `${telemetry.seconds_since_last}s ago`})
                </span>
              ) : (
                <span>ESP32 DHT22: Waiting @ 10.118.41.57:8000/telemetry</span>
              )}
            </div>

            <div
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
                backendOnline
                  ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                  : "bg-rose-500/10 text-rose-400 border-rose-500/30"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  backendOnline ? "bg-emerald-400 animate-pulse" : "bg-rose-400"
                }`}
              />
              {backendOnline
                ? `FastAPI Online (${health?.active_models_count || 6}/6 Models)`
                : "FastAPI Offline"}
            </div>
            <input
              type="text"
              value={apiBaseUrl}
              onChange={(e) => setApiBaseUrl(e.target.value)}
              className="bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1 text-xs text-slate-300 w-44 focus:outline-none focus:border-sky-500"
              title="FastAPI Backend Base URL"
            />
            <button
              onClick={fetchSystemData}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
              title="Refresh connection & models"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="max-w-[1600px] w-full mx-auto px-4 py-5 flex-1">
        {errorMsg && (
          <div className="mb-4 p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
              <span>{errorMsg}</span>
            </div>
            <button
              onClick={() => setErrorMsg("")}
              className="text-xs text-rose-400 hover:text-rose-200 underline cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* ==================================================================== */}
        {/* TAB 1: LIVE INSPECTION STUDIO                                        */}
        {/* ==================================================================== */}
        {activeTab === "studio" && (
          <div className="space-y-4">
            {/* OpenCV Grayscale & Model Resizing Pipeline Info Bar + ESP32 Telemetry Strip */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
              <div className="lg:col-span-8 bg-slate-900/90 border border-slate-800 rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="px-2 py-0.5 rounded bg-sky-500/15 text-sky-400 border border-sky-500/30 font-bold">
                    OpenCV Grayscale Pipeline
                  </span>
                  <span className="text-slate-300">
                    Input Color → <code className="text-sky-300">cv2.COLOR_BGR2GRAY</code> → Auto-Resized per Model Dataset:
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-300">
                  <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800">
                    Detect: 416×416→224
                  </span>
                  <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800">
                    Seg: 256×256 / 512 / 640
                  </span>
                  <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800">
                    ResNet18 & RF: 224×224
                  </span>
                </div>
              </div>

              <div className="lg:col-span-4 bg-slate-900/90 border border-slate-800 rounded-xl px-4 py-2.5 flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <Wifi className={`w-4 h-4 ${telemetry?.online ? "text-emerald-400" : "text-slate-500"}`} />
                  <div>
                    <div className="font-semibold text-slate-200">
                      ESP32 + DHT22 Sensor Node
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {telemetry?.latest
                        ? `${telemetry.latest.device_id} • Dew Pt ${telemetry.environment?.dew_point_c ?? "--"}°C`
                        : "POST http://10.118.41.57:8000/telemetry"}
                    </div>
                  </div>
                </div>
                {telemetry?.latest ? (
                  <div className="text-right font-mono">
                    <div className="text-sm font-bold text-cyan-300">
                      {telemetry.latest.temperature}°C / {telemetry.latest.humidity}%
                    </div>
                    <div className="text-[10px] text-emerald-400">
                      {telemetry.environment?.level || "OPTIMAL"}
                    </div>
                  </div>
                ) : (
                  <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-400">
                    Standby
                  </span>
                )}
              </div>
            </div>
            {/* 1-Click Verified Colab Test Images Bar */}
            <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                <div className="flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-sky-400" />
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                    1-Click Verified Colab Test Dataset Samples
                  </span>
                </div>
                <span className="text-xs text-slate-400">
                  Click any sample below to load it into the canvas, then run single-model or 6-model inspection
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                {samples.map((s) => {
                  const isSelected = activeSampleName === s.filename;
                  return (
                    <button
                      key={s.filename}
                      onClick={() => loadSampleImage(s)}
                      className={`text-left p-2.5 rounded-xl border transition-all cursor-pointer ${
                        isSelected
                          ? "bg-sky-500/15 border-sky-500 text-white shadow-sm"
                          : "bg-slate-950/70 border-slate-800/90 hover:border-slate-700 text-slate-300"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1 mb-1">
                        <span className="text-xs font-bold text-sky-400 truncate">
                          {s.filename}
                        </span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">
                          {s.dimensions}
                        </span>
                      </div>
                      <p className="text-[11px] font-medium text-slate-200 truncate">
                        {s.title}
                      </p>
                      <p className="text-[10px] text-slate-400 truncate mt-0.5">
                        {s.expected}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Studio Grid: Left Controls (3 cols) + Center/Right Viewport & Results (9 cols) */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              {/* LEFT SIDEBAR: Upload, Execution Buttons & Model Hyperparameters */}
              <div className="lg:col-span-4 xl:col-span-3 space-y-4">
                {/* Image Upload Card */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                  <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-2">
                    <Upload className="w-3.5 h-3.5 text-sky-400" />
                    1. Load Grayscale Fabric Image
                  </h2>
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      const f = e.dataTransfer.files?.[0];
                      if (f) {
                        setResultData(null);
                        loadFileIntoCanvas(f);
                      }
                    }}
                    onClick={() => fileInputRef.current?.click()}
                    className={`border-2 border-dashed rounded-xl p-4 text-center cursor-pointer transition-all ${
                      isDragging
                        ? "border-sky-400 bg-sky-500/10"
                        : "border-slate-700 hover:border-sky-500/60 bg-slate-950/60"
                    }`}
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) {
                          setResultData(null);
                          loadFileIntoCanvas(f);
                        }
                      }}
                    />
                    <FileImage className="w-7 h-7 text-sky-400 mx-auto mb-1.5" />
                    <p className="text-xs font-semibold text-slate-200">
                      {selectedFile ? selectedFile.name : "Click or drag & drop fabric strip"}
                    </p>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      {imageDims.width > 0
                        ? `Loaded: ${imageDims.width} × ${imageDims.height} px ${
                            imageDims.width / Math.max(1, imageDims.height) >= 4
                              ? "(Elongated Strip)"
                              : "(Standard Patch)"
                          }`
                        : "Supports 4096×256 strips, 416×416 TILDA & patches"}
                    </p>
                  </div>

                  {/* Quick Action Buttons (Colab Endpoints + Unified 6-Model Pipeline) */}
                  <div className="mt-4 space-y-2">
                    <button
                      onClick={() => {
                        setInspectionMode("all");
                        runInspection("all");
                      }}
                      disabled={isRunning || !selectedFile}
                      className="w-full py-2.5 px-4 rounded-xl bg-gradient-to-r from-sky-500 to-indigo-600 hover:from-sky-400 hover:to-indigo-500 disabled:opacity-50 text-white font-bold text-xs shadow-lg shadow-sky-500/20 flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <Play className="w-4 h-4 fill-current" />
                      {isRunning && inspectionMode === "all"
                        ? "Running All 6 Models..."
                        : "Run Unified 6-Model Inspection"}
                    </button>

                    <div className="grid grid-cols-3 gap-1.5 pt-1">
                      <button
                        onClick={() => {
                          setInspectionMode("detect");
                          runInspection("detect");
                        }}
                        disabled={isRunning || !selectedFile}
                        className="py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-rose-300 border border-rose-500/30 text-[11px] font-semibold cursor-pointer"
                        title="POST /predict/detect (YOLO11m Detection)"
                      >
                        YOLO Detect
                      </button>
                      <button
                        onClick={() => {
                          setInspectionMode("segment");
                          runInspection("segment");
                        }}
                        disabled={isRunning || !selectedFile}
                        className="py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-sky-300 border border-sky-500/30 text-[11px] font-semibold cursor-pointer"
                        title="POST /predict/segment (Sliced Segmentation)"
                      >
                        Sliced Seg
                      </button>
                      <button
                        onClick={() => {
                          setInspectionMode("classify");
                          runInspection("classify");
                        }}
                        disabled={isRunning || !selectedFile}
                        className="py-2 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-emerald-300 border border-emerald-500/30 text-[11px] font-semibold cursor-pointer"
                        title="POST /predict/classify (ResNet18 + GLCM/LBP RF)"
                      >
                        Dual Classify
                      </button>
                    </div>
                  </div>
                </div>

                {/* Canvas Overlay Layer Toggles */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                  <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-2">
                    <Layers className="w-3.5 h-3.5 text-sky-400" />
                    2. Interactive Canvas Layers
                  </h2>
                  <div className="space-y-2 text-xs">
                    {[
                      {
                        label: "YOLO11m Bounding Boxes",
                        checked: showDetBoxes,
                        setter: setShowDetBoxes,
                        color: "bg-red-500",
                      },
                      {
                        label: "Seg #1: YOLO11m-seg Opt (256px)",
                        checked: showSegOpt,
                        setter: setShowSegOpt,
                        color: "bg-sky-400",
                      },
                      {
                        label: "Seg #2: YOLO11m-seg Patches (640px)",
                        checked: showSegPatches,
                        setter: setShowSegPatches,
                        color: "bg-emerald-400",
                      },
                      {
                        label: "Seg #3: YOLO26n-sem Semantic (Slot #6)",
                        checked: showSegPrev,
                        setter: setShowSegPrev,
                        color: "bg-rose-500",
                      },
                      {
                        label: "256×256 Sliding-Window Patch Grid",
                        checked: showSliceGrid,
                        setter: setShowSliceGrid,
                        color: "bg-slate-400",
                      },
                      {
                        label: "ResNet18 Grad-CAM Heatmap Overlay",
                        checked: showGradCam,
                        setter: setShowGradCam,
                        color: "bg-amber-400",
                      },
                    ].map((layer) => (
                      <label
                        key={layer.label}
                        className="flex items-center justify-between p-2 rounded-lg bg-slate-950/60 border border-slate-800/80 cursor-pointer hover:border-slate-700"
                      >
                        <span className="flex items-center gap-2 text-slate-200">
                          <span className={`w-2.5 h-2.5 rounded-sm ${layer.color}`} />
                          {layer.label}
                        </span>
                        <input
                          type="checkbox"
                          checked={layer.checked}
                          onChange={(e) => layer.setter(e.target.checked)}
                          className="accent-sky-500"
                        />
                      </label>
                    ))}
                  </div>
                </div>

                {/* Inference Hyperparameters Control Card */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-3">
                  <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2">
                    <Sliders className="w-3.5 h-3.5 text-sky-400" />
                    3. Model Hyperparameters
                  </h2>

                  {/* Detection Params */}
                  <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-bold text-rose-400">
                        YOLO11m Detection
                      </span>
                      <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={detTta}
                          onChange={(e) => setDetTta(e.target.checked)}
                          className="accent-rose-500"
                        />
                        Enable TTA
                      </label>
                    </div>
                    <div>
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>Confidence Threshold</span>
                        <span className="text-slate-200 font-mono">{detConf.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min="0.05"
                        max="0.90"
                        step="0.05"
                        value={detConf}
                        onChange={(e) => setDetConf(parseFloat(e.target.value))}
                        className="w-full accent-rose-500"
                      />
                    </div>
                  </div>

                  {/* Segmentation Params */}
                  <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-bold text-sky-400">
                        Sliced Segmentation
                      </span>
                      <select
                        value={segModelChoice}
                        onChange={(e) => setSegModelChoice(e.target.value)}
                        className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-[11px] text-slate-200"
                      >
                        <option value="all">All 3 Seg Models</option>
                        <option value="yolo11m_seg_opt">Seg-Opt (256px)</option>
                        <option value="yolo11m_seg_patches">Seg-Patches (640px)</option>
                        <option value="yolo11m_seg_prev">Seg-Semantic (#6)</option>
                      </select>
                    </div>
                    <div>
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>Seg-Opt Conf (256×256 slices)</span>
                        <span className="text-slate-200 font-mono">
                          {segOptConf.toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min="0.02"
                        max="0.60"
                        step="0.02"
                        value={segOptConf}
                        onChange={(e) => setSegOptConf(parseFloat(e.target.value))}
                        className="w-full accent-sky-500"
                      />
                    </div>
                    <div className="flex items-center justify-between text-[11px] text-slate-400">
                      <span>Sliding Window Patch Size</span>
                      <select
                        value={segOptPatch}
                        onChange={(e) => setSegOptPatch(parseInt(e.target.value, 10))}
                        className="bg-slate-900 border border-slate-700 rounded px-2 py-0.5 text-slate-200"
                      >
                        <option value={256}>256 × 256 px</option>
                        <option value={512}>512 × 512 px</option>
                        <option value={640}>640 × 640 px</option>
                      </select>
                    </div>
                  </div>
                </div>
              </div>

              {/* CENTER/RIGHT AREA: Interactive HTML5 Canvas Viewport + 6-Model Results */}
              <div className="lg:col-span-8 xl:col-span-9 space-y-4">
                {/* Interactive Canvas Viewport */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                    <div className="flex items-center gap-2.5">
                      <Eye className="w-4 h-4 text-sky-400" />
                      <h2 className="text-sm font-bold text-white">
                        Real-Time Fabric Strip & Patch Canvas Viewport
                      </h2>
                      {imageDims.width > 0 && (
                        <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                          {imageDims.width} × {imageDims.height} px
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5">
                      <button
                        onClick={() => setCanvasZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}
                        className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
                        title="Zoom Out"
                      >
                        <ZoomOut className="w-3.5 h-3.5" />
                      </button>
                      <span className="text-xs font-mono text-slate-300 px-2">
                        {Math.round(canvasZoom * 100)}%
                      </span>
                      <button
                        onClick={() => setCanvasZoom((z) => Math.min(3.0, +(z + 0.25).toFixed(2)))}
                        className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
                        title="Zoom In"
                      >
                        <ZoomIn className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => setCanvasZoom(1.0)}
                        className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 cursor-pointer"
                      >
                        Reset
                      </button>
                      {imageElement && (
                        <button
                          onClick={downloadCanvasImage}
                          className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-sky-600/20 hover:bg-sky-600/30 text-sky-300 border border-sky-500/30 text-xs font-medium cursor-pointer"
                        >
                          <Download className="w-3.5 h-3.5" />
                          Save PNG
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Full-Frame Unclipped Canvas + Dedicated Defect Focus Magnifier Grid */}
                  <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
                    {/* Left/Main Frame: 100% Covered Full Image (Zero Hidden Overflow) */}
                    <div
                      className={`${
                        (resultData?.defect_focus_crops || []).length > 0
                          ? "xl:col-span-7"
                          : "xl:col-span-12"
                      } bg-slate-950 border border-slate-800/90 rounded-xl p-3 overflow-auto flex flex-col justify-between`}
                    >
                      <div className="flex items-center justify-between text-[11px] text-slate-400 mb-2">
                        <span className="font-semibold text-slate-300">
                          Full Grayscale Frame (100% Covered — Zero Clipping)
                        </span>
                        {imageDims.width > 0 && (
                          <span className="font-mono text-sky-400">
                            Original: {imageDims.width}×{imageDims.height}px
                          </span>
                        )}
                      </div>

                      <div className="w-full min-h-[320px] flex items-center justify-center overflow-auto">
                        {!imageElement ? (
                          <div className="w-full py-16 text-center text-slate-500">
                            <Scan className="w-10 h-10 mx-auto mb-2 opacity-40" />
                            <p className="text-sm font-medium text-slate-400">
                              No fabric image loaded yet
                            </p>
                            <p className="text-xs text-slate-500 mt-1">
                              Click any of the 6 verified Colab test samples above or upload an image on the left
                            </p>
                          </div>
                        ) : (
                          (() => {
                            const maxW =
                              (resultData?.defect_focus_crops || []).length > 0
                                ? 620
                                : 1040;
                            const maxH = 400;
                            const fitScale = Math.min(
                              maxW / Math.max(1, imageDims.width),
                              maxH / Math.max(1, imageDims.height)
                            );
                            const dispW = Math.max(
                              120,
                              Math.round(imageDims.width * fitScale * canvasZoom)
                            );
                            const dispH = Math.max(
                              75,
                              Math.round(imageDims.height * fitScale * canvasZoom)
                            );
                            return (
                              <canvas
                                ref={canvasRef}
                                style={{
                                  width: `${dispW}px`,
                                  height: `${dispH}px`,
                                }}
                                className="rounded border border-slate-700/80 shadow-lg block"
                              />
                            );
                          })()
                        )}
                      </div>
                    </div>

                    {/* Right Frame: Dedicated Defect Focus Magnifier (Highest Priority) */}
                    {(resultData?.defect_focus_crops || []).length > 0 && (
                      <div className="xl:col-span-5 bg-slate-950 border-2 border-rose-500/40 rounded-xl p-3.5 flex flex-col justify-between shadow-lg shadow-rose-500/5">
                        <div>
                          <div className="flex items-center justify-between gap-2 mb-2.5">
                            <div className="flex items-center gap-2">
                              <span className="w-2.5 h-2.5 rounded-full bg-rose-500 animate-ping" />
                              <span className="text-xs font-bold uppercase tracking-wider text-rose-300">
                                Defect Focus Magnifier ({resultData.defect_focus_crops.length} Found)
                              </span>
                            </div>
                            <span className="text-[10px] px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30 font-semibold">
                              Auto-Locked on Defect
                            </span>
                          </div>

                          {/* Defect Selector Pills when multiple defects exist */}
                          <div className="flex flex-wrap gap-1.5 mb-3">
                            {resultData.defect_focus_crops.map((crop, idx) => {
                              const isAct = idx === activeDefectIndex;
                              return (
                                <button
                                  key={crop.id}
                                  onClick={() => setActiveDefectIndex(idx)}
                                  className={`px-2.5 py-1 rounded-lg text-[11px] font-bold transition-all cursor-pointer border ${
                                    isAct
                                      ? "bg-rose-600 text-white border-rose-400 shadow"
                                      : "bg-slate-900 text-slate-300 border-slate-800 hover:border-slate-700"
                                  }`}
                                >
                                  #{idx + 1} {crop.class.toUpperCase()} (
                                  {(crop.confidence * 100).toFixed(0)}%)
                                </button>
                              );
                            })}
                          </div>

                          {/* Zoomed-in Grayscale Defect Crop Display */}
                          {(() => {
                            const activeCrop =
                              resultData.defect_focus_crops[activeDefectIndex] ||
                              resultData.defect_focus_crops[0];
                            if (!activeCrop) return null;
                            return (
                              <div className="space-y-2.5">
                                <div className="bg-slate-900 border border-slate-800 rounded-xl p-2 flex items-center justify-center min-h-[250px]">
                                  <img
                                    src={activeCrop.crop_image}
                                    alt={activeCrop.class}
                                    className="max-h-[250px] w-auto object-contain rounded border border-slate-700"
                                  />
                                </div>
                                <div className="grid grid-cols-2 gap-2 text-[11px]">
                                  <div className="bg-slate-900/90 border border-slate-800 rounded-lg p-2">
                                    <div className="text-slate-400">Defect Class & Conf</div>
                                    <div className="font-bold text-white uppercase mt-0.5">
                                      {activeCrop.class} •{" "}
                                      <span className="text-rose-400">
                                        {(activeCrop.confidence * 100).toFixed(1)}%
                                      </span>
                                    </div>
                                  </div>
                                  <div className="bg-slate-900/90 border border-slate-800 rounded-lg p-2">
                                    <div className="text-slate-400">Exact Coordinates</div>
                                    <div className="font-mono text-sky-300 mt-0.5">
                                      [{activeCrop.box.join(", ")}]
                                    </div>
                                  </div>
                                </div>
                              </div>
                            );
                          })()}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Color Legend Footer */}
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                    <div className="flex flex-wrap items-center gap-4">
                      <span className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-sm bg-red-500 inline-block" />
                        YOLO11m Detection Boxes
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-sm bg-sky-400 inline-block" />
                        YOLO11m-seg Opt (256×256 Sliced)
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-sm bg-emerald-400 inline-block" />
                        YOLO11m-seg Patches (640×640)
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-sm bg-rose-500 inline-block" />
                        YOLO26n-sem Semantic (#6)
                      </span>
                    </div>
                    {resultData?.latency_ms && (
                      <span className="font-mono text-slate-400">
                        Total Inference Time: {resultData.latency_ms} ms
                      </span>
                    )}
                  </div>
                </div>

                {/* Unified Verdict Banner (when results are available) */}
                {resultData?.verdict && (
                  <div
                    className={`p-4 rounded-2xl border flex flex-wrap items-center justify-between gap-4 ${
                      resultData.verdict.is_defective
                        ? "bg-rose-500/10 border-rose-500/35"
                        : "bg-emerald-500/10 border-emerald-500/35"
                    }`}
                  >
                    <div className="flex items-center gap-3.5">
                      {resultData.verdict.is_defective ? (
                        <ShieldAlert className="w-8 h-8 text-rose-400 shrink-0" />
                      ) : (
                        <ShieldCheck className="w-8 h-8 text-emerald-400 shrink-0" />
                      )}
                      <div>
                        <div className="flex items-center gap-2">
                          <h3 className="text-base font-bold text-white">
                            {resultData.verdict.status}
                          </h3>
                          <span className="text-xs px-2 py-0.5 rounded-full bg-slate-900/80 text-slate-300 font-mono">
                            {resultData.inspection_uid}
                          </span>
                        </div>
                        <p className="text-xs text-slate-300 mt-0.5">
                          Active Models Executed: {resultData.verdict.active_models_used}/6 •
                          Classifier Consensus:{" "}
                          {(
                            resultData.verdict.classifier_consensus_defect_prob *
                            100
                          ).toFixed(1)}
                          % Defect Probability (
                          {resultData.verdict.classifiers_agree
                            ? "Unanimous Agreement"
                            : "Split Decision"}
                          )
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center gap-5 text-right">
                      <div>
                        <div className="text-[11px] text-slate-400">YOLO11m Boxes</div>
                        <div className="text-lg font-bold text-rose-400">
                          {resultData.verdict.total_detections}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-400">Segmented Contours</div>
                        <div className="text-lg font-bold text-sky-400">
                          {resultData.verdict.total_segments}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-400">Defect Confidence</div>
                        <div className="text-lg font-bold text-white">
                          {(
                            resultData.verdict.overall_defect_probability * 100
                          ).toFixed(1)}
                          %
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* 3-Column Multi-Model Breakdown Cards: Detection | Sliced Segmentation | Dual Classifiers */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {/* CARD 1: YOLO11m Object Detection */}
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between mb-2.5">
                        <span className="text-xs font-bold uppercase tracking-wider text-rose-400 flex items-center gap-1.5">
                          <Box className="w-3.5 h-3.5" />
                          Model 1: YOLO11m Detection
                        </span>
                        <span className="text-[11px] px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 font-mono">
                          {detResults ? `${detResults.count ?? detResults.predictions?.length ?? 0} Boxes` : "Ready"}
                        </span>
                      </div>

                      {!detResults ? (
                        <p className="text-xs text-slate-500 py-6 text-center">
                          Run inspection to localize TILDA classes (hole, objects, oil spot, thread error).
                        </p>
                      ) : (detResults.predictions || []).length === 0 ? (
                        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800 text-xs text-slate-400 text-center">
                          0 bounding boxes above conf={detConf}
                        </div>
                      ) : (
                        <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
                          {detResults.predictions.map((d, i) => (
                            <div
                              key={i}
                              className="p-2 rounded-lg bg-slate-950/80 border border-slate-800 flex items-center justify-between text-xs"
                            >
                              <div className="flex items-center gap-2">
                                <span
                                  className="w-2.5 h-2.5 rounded-full shrink-0"
                                  style={{ backgroundColor: d.color || "#ef4444" }}
                                />
                                <div>
                                  <div className="font-semibold text-slate-200 capitalize">
                                    {d.class}
                                  </div>
                                  <div className="text-[10px] text-slate-400 font-mono">
                                    [{d.box.map((n) => Math.round(n)).join(", ")}]
                                  </div>
                                </div>
                              </div>
                              <span className="font-mono font-bold text-rose-300">
                                {(d.confidence * 100).toFixed(1)}%
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                    <div className="mt-3 pt-2 border-t border-slate-800/80 flex justify-between text-[11px] text-slate-400">
                      <span>TILDA 4-Class Detector</span>
                      {detResults?.latency_ms && (
                        <span className="font-mono">{detResults.latency_ms} ms</span>
                      )}
                    </div>
                  </div>

                  {/* CARD 2: 3× Sliced Segmentation Models (Models 2, 3, 4) */}
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between mb-2.5">
                        <span className="text-xs font-bold uppercase tracking-wider text-sky-400 flex items-center gap-1.5">
                          <Grid className="w-3.5 h-3.5" />
                          Models 2–4: Sliced Seg
                        </span>
                        <span className="text-[11px] px-2 py-0.5 rounded bg-sky-500/15 text-sky-300 font-mono">
                          {segResults
                            ? `${segResults.total_segments ?? segResults.detected_segments ?? 0} Contours`
                            : "Ready"}
                        </span>
                      </div>

                      {!segResults ? (
                        <p className="text-xs text-slate-500 py-6 text-center">
                          Slices wide 4096×256 strips into non-overlapping patches and reconstructs global polygon boundaries.
                        </p>
                      ) : (
                        <div className="space-y-2">
                          {/* Per-segmentation-model summary */}
                          {segResults.models &&
                            Object.values(segResults.models).map((m) => (
                              <div
                                key={m.model}
                                className="p-2 rounded-lg bg-slate-950/70 border border-slate-800 flex items-center justify-between text-xs"
                              >
                                <div className="flex items-center gap-2 min-w-0">
                                  <span
                                    className="w-2.5 h-2.5 rounded-sm shrink-0"
                                    style={{ backgroundColor: m.color || "#38bdf8" }}
                                  />
                                  <div className="truncate">
                                    <div className="font-semibold text-slate-200 truncate">
                                      {m.model}
                                    </div>
                                    <div className="text-[10px] text-slate-400">
                                      {m.loaded
                                        ? `${m.total_patches_scanned} slices (${m.patch_size}px)`
                                        : "Standby"}
                                    </div>
                                  </div>
                                </div>
                                <span className="font-mono font-bold text-sky-300 shrink-0">
                                  {m.detected_segments} poly
                                </span>
                              </div>
                            ))}

                          {/* Individual reconstructed contours list */}
                          {(segResults.segments || []).length > 0 && (
                            <div className="space-y-1 max-h-32 overflow-y-auto pt-1">
                              {segResults.segments.map((seg, i) => (
                                <div
                                  key={i}
                                  className="px-2 py-1.5 rounded bg-slate-950 border border-slate-800/80 flex items-center justify-between text-[11px]"
                                >
                                  <span className="text-slate-300">
                                    #{i + 1} • {seg.vertices_count} pts • Area{" "}
                                    {seg.area_px} px²
                                  </span>
                                  <span className="font-mono text-sky-400">
                                    x={seg.patch_offset?.[0] ?? 0}
                                  </span>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                    <div className="mt-3 pt-2 border-t border-slate-800/80 flex justify-between text-[11px] text-slate-400">
                      <span>Opt (256) • Patches (640) • Sem (#6)</span>
                    </div>
                  </div>

                  {/* CARD 3: Models 5 & 6 — ResNet18 + GLCM/LBP Random Forest */}
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between mb-2.5">
                        <span className="text-xs font-bold uppercase tracking-wider text-emerald-400 flex items-center gap-1.5">
                          <Activity className="w-3.5 h-3.5" />
                          Models 5–6: Classifiers
                        </span>
                        {clsResults && (
                          <span
                            className={`text-[11px] px-2 py-0.5 rounded font-bold uppercase ${
                              clsResults.consensus_class === "defect"
                                ? "bg-rose-500/20 text-rose-300"
                                : "bg-emerald-500/20 text-emerald-300"
                            }`}
                          >
                            {clsResults.consensus_class}
                          </span>
                        )}
                      </div>

                      {!clsResults ? (
                        <p className="text-xs text-slate-500 py-6 text-center">
                          Combines Deep ResNet18 CNN + 98-feature GLCM/LBP Random Forest texture baseline.
                        </p>
                      ) : (
                        <div className="space-y-2.5">
                          {/* ResNet18 Row */}
                          {clsResults.resnet18 && (
                            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
                              <div className="flex items-center justify-between text-xs mb-1">
                                <span className="font-semibold text-slate-200">
                                  5. ResNet18 Deep CNN
                                </span>
                                <span
                                  className={`font-mono font-bold ${
                                    clsResults.resnet18.is_defective
                                      ? "text-rose-400"
                                      : "text-emerald-400"
                                  }`}
                                >
                                  {clsResults.resnet18.predicted_class} (
                                  {(clsResults.resnet18.confidence * 100).toFixed(1)}%)
                                </span>
                              </div>
                              <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-gradient-to-r from-emerald-500 to-rose-500"
                                  style={{
                                    width: `${Math.round(
                                      clsResults.resnet18.probabilities.defect * 100
                                    )}%`,
                                  }}
                                />
                              </div>
                            </div>
                          )}

                          {/* GLCM + LBP Random Forest Row */}
                          {clsResults.rf_texture && (
                            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
                              <div className="flex items-center justify-between text-xs mb-1">
                                <span className="font-semibold text-slate-200">
                                  6. GLCM+LBP Random Forest
                                </span>
                                <span
                                  className={`font-mono font-bold ${
                                    clsResults.rf_texture.is_defective
                                      ? "text-rose-400"
                                      : "text-emerald-400"
                                  }`}
                                >
                                  {clsResults.rf_texture.predicted_class} (
                                  {(clsResults.rf_texture.confidence * 100).toFixed(1)}%)
                                </span>
                              </div>
                              <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-gradient-to-r from-emerald-500 to-rose-500"
                                  style={{
                                    width: `${Math.round(
                                      clsResults.rf_texture.probabilities.defect * 100
                                    )}%`,
                                  }}
                                />
                              </div>

                              {/* GLCM 6 Texture Properties Mini-Grid */}
                              {clsResults.rf_texture.glcm_summary && (
                                <div className="grid grid-cols-3 gap-1 mt-2 pt-2 border-t border-slate-800/80 text-[10px]">
                                  {Object.entries(
                                    clsResults.rf_texture.glcm_summary
                                  ).map(([k, v]) => (
                                    <div
                                      key={k}
                                      className="bg-slate-900 px-1.5 py-1 rounded text-center"
                                    >
                                      <div className="text-slate-400 capitalize truncate">
                                        {k}
                                      </div>
                                      <div className="font-mono text-slate-200 font-semibold">
                                        {v}
                                      </div>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                    <div className="mt-3 pt-2 border-t border-slate-800/80 flex justify-between text-[11px] text-slate-400">
                      <span>98 Texture Feats + 512-D CNN</span>
                      <button
                        onClick={() => setShowGradCam((v) => !v)}
                        className="text-sky-400 hover:underline cursor-pointer"
                      >
                        {showGradCam ? "Hide Grad-CAM" : "Show Grad-CAM"}
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ==================================================================== */}
        {/* TAB 2: 6-MODEL HUB & PLUG-AND-PLAY REGISTRY                          */}
        {/* ==================================================================== */}
        {activeTab === "models" && (
          <div className="space-y-5">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-bold text-white">
                  6-Model Separation-of-Concerns Architecture Registry
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  All models are loaded from <code className="text-sky-400">models_v2/</code> and served via FastAPI REST endpoints.
                </p>
              </div>
              <div className="flex items-center gap-2.5">
                <input
                  ref={modelUploadInputRef}
                  type="file"
                  accept=".pt"
                  className="hidden"
                  onChange={handleUploadPrevSegModel}
                />
                <button
                  onClick={() => modelUploadInputRef.current?.click()}
                  disabled={uploadingPrevModel}
                  className="px-3.5 py-2 rounded-xl bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/30 text-xs font-semibold flex items-center gap-2 cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" />
                  {uploadingPrevModel
                    ? "Uploading Slot #6..."
                    : "Upload / Hot-Swap Slot #6 (.pt)"}
                </button>
                <button
                  onClick={async () => {
                    await fetch(`${cleanBaseUrl}/models/reload`, { method: "POST" });
                    fetchSystemData();
                  }}
                  className="px-3.5 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold flex items-center gap-2 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Reload All Models
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {(health?.catalog || []).map((m) => (
                <div
                  key={m.id}
                  className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-2">
                      <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                        Slot #{m.slot} • {m.category}
                      </span>
                      <span
                        className={`text-xs px-2.5 py-0.5 rounded-full font-semibold ${
                          m.loaded
                            ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                            : "bg-amber-500/15 text-amber-400 border border-amber-500/30"
                        }`}
                      >
                        {m.status}
                      </span>
                    </div>
                    <h3 className="text-sm font-bold text-white">{m.name}</h3>
                    <p className="text-xs text-slate-400 mt-1">{m.description}</p>
                  </div>

                  <div className="mt-4 pt-3 border-t border-slate-800/80 space-y-1.5 text-xs">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Weight File:</span>
                      <code className="text-sky-400 font-mono">{m.filename}</code>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Classes:</span>
                      <span className="text-slate-200 font-medium">
                        {(m.classes || []).join(", ")}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Colab Benchmark:</span>
                      <span className="text-emerald-400 font-semibold">
                        {m.metric_badge}
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ==================================================================== */}
        {/* TAB 3: COLAB TRAINING BENCHMARKS                                     */}
        {/* ==================================================================== */}
        {activeTab === "benchmarks" && benchmarks && (
          <div className="space-y-5">
            {/* Object Detection Benchmark Table */}
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5">
              <h2 className="text-sm font-bold text-white mb-1">
                A. Object Detection Performance on Held-Out TILDA Test Split
              </h2>
              <p className="text-xs text-slate-400 mb-4">
                150-epoch fine-tuned YOLO11m evaluated with standard inference and Test-Time Augmentation (TTA).
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800 uppercase text-[11px]">
                    <tr>
                      <th className="py-2 pr-4">Model Variant</th>
                      <th className="py-2 px-3">Precision</th>
                      <th className="py-2 px-3">Recall</th>
                      <th className="py-2 px-3">mAP@50</th>
                      <th className="py-2 px-3">mAP@50-95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {benchmarks.detection.map((d) => (
                      <tr key={d.model_id} className="text-slate-200">
                        <td className="py-2.5 pr-4 font-semibold">{d.variant}</td>
                        <td className="py-2.5 px-3 font-mono">
                          {(d.precision * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {(d.recall * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono text-emerald-400 font-bold">
                          {(d.map50 * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {(d.map50_95 * 100).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Binary Classification Comparison Table */}
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5">
              <h2 className="text-sm font-bold text-white mb-1">
                B. Binary Classification Comparison (ResNet18 vs. GLCM + LBP Random Forest)
              </h2>
              <p className="text-xs text-slate-400 mb-4">
                Evaluated on identical deterministic splits (Train: 196 | Val: 25 | Test: 26).
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800 uppercase text-[11px]">
                    <tr>
                      <th className="py-2 pr-4">Classifier</th>
                      <th className="py-2 px-3">Test Accuracy</th>
                      <th className="py-2 px-3">Macro Precision</th>
                      <th className="py-2 px-3">Macro Recall</th>
                      <th className="py-2 px-3">Macro F1</th>
                      <th className="py-2 px-3">Defect Precision</th>
                      <th className="py-2 px-3">Non-Defect Recall</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {benchmarks.classification.map((c) => (
                      <tr key={c.model_id} className="text-slate-200">
                        <td className="py-2.5 pr-4 font-semibold">{c.variant}</td>
                        <td className="py-2.5 px-3 font-mono text-emerald-400 font-bold">
                          {(c.accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {(c.macro_precision * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {(c.macro_recall * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {(c.macro_f1 * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {(c.defect_precision * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {(c.non_defect_recall * 100).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* ==================================================================== */}
        {/* TAB 4: SQLITE INSPECTION HISTORY                                     */}
        {/* ==================================================================== */}
        {activeTab === "history" && (
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-bold text-white">
                  SQLite Inspection History & Audit Log
                </h2>
                <p className="text-xs text-slate-400">
                  Every unified 6-model inspection is automatically logged to{" "}
                  <code className="text-sky-400">inspection_logs.db</code>.
                </p>
              </div>
              <button
                onClick={async () => {
                  await fetch(`${cleanBaseUrl}/history`, { method: "DELETE" });
                  fetchSystemData();
                }}
                className="px-3 py-1.5 rounded-xl bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/30 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear Logs
              </button>
            </div>

            {historyData.items.length === 0 ? (
              <p className="text-xs text-slate-500 py-10 text-center">
                No inspections recorded yet. Run a Unified 6-Model Inspection in the Studio tab!
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800 uppercase text-[11px]">
                    <tr>
                      <th className="py-2 pr-3">UID</th>
                      <th className="py-2 px-3">File</th>
                      <th className="py-2 px-3">Resolution</th>
                      <th className="py-2 px-3">Verdict</th>
                      <th className="py-2 px-3">ResNet18</th>
                      <th className="py-2 px-3">GLCM+LBP RF</th>
                      <th className="py-2 px-3">Boxes / Polygons</th>
                      <th className="py-2 px-3">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {historyData.items.map((item) => (
                      <tr key={item.id} className="text-slate-200">
                        <td className="py-2.5 pr-3 font-mono text-sky-400">
                          {item.inspection_uid}
                        </td>
                        <td className="py-2.5 px-3 font-medium">{item.filename}</td>
                        <td className="py-2.5 px-3 font-mono text-slate-400">
                          {item.image_width}×{item.image_height}
                        </td>
                        <td className="py-2.5 px-3">
                          <span
                            className={`px-2 py-0.5 rounded font-semibold ${
                              item.is_defective
                                ? "bg-rose-500/20 text-rose-300"
                                : "bg-emerald-500/20 text-emerald-300"
                            }`}
                          >
                            {item.verdict}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {item.resnet_pred} (
                          {((item.resnet_defect_prob || 0) * 100).toFixed(0)}%)
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {item.rf_pred} (
                          {((item.rf_defect_prob || 0) * 100).toFixed(0)}%)
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          {item.detection_count} boxes / {item.segment_count} poly
                        </td>
                        <td className="py-2.5 px-3 font-mono text-slate-400">
                          {item.latency_ms} ms
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
