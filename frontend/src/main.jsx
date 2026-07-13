import React from "react";
import { createRoot } from "react-dom/client";
import { Activity, Brain, Database, Gauge, Layers, Play, Upload } from "lucide-react";
import { api } from "./services/api";
import "./styles.css";

const LAYERS = 2;
const QUBIT_OPTIONS = [8, 10, 12, 16];
const QUBIT_COMPARISON_LAMBDA = 0.2;
const QUBIT_COMPARISON_BATCH_SIZE = 16;
const METRIC_OPTIONS = [
  { key: "accuracy", label: "Accuracy", color: "#1d7f83" },
  { key: "precision", label: "Precision", color: "#2f6fb3" },
  { key: "recall", label: "Recall", color: "#7653b7" },
  { key: "f1_score", label: "F1 score", color: "#c97a28" },
];
const LAMBDA_VALUES = Array.from({ length: 11 }, (_, index) => Number((index / 10).toFixed(1)));
const FLOW_STEPS = [
  "MRI image enters the backbone",
  "Backbone extracts compact features",
  "Features split into classical and quantum branches",
  "Classical and quantum heads predict in parallel",
  "Head outputs move into the ensemble",
  "Final prediction is produced",
];

function App() {
  const [activeTab, setActiveTab] = React.useState("single");

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">UDDAC2026</p>
          <h1>Hybrid Quantum-Classical ADRD MRI Detection</h1>
        </div>
        <div className="disclaimer">Research demo only. Not for clinical use.</div>
      </header>

      <nav className="tabs" aria-label="Demo tabs">
        <button className={activeTab === "single" ? "active" : ""} onClick={() => setActiveTab("single")}>
          <Brain size={18} /> Single MRI Prediction
        </button>
        <button className={activeTab === "batch" ? "active" : ""} onClick={() => setActiveTab("batch")}>
          <Database size={18} /> Batch Qubit Comparison
        </button>
      </nav>

      {activeTab === "single" ? <SinglePrediction /> : <BatchEvaluation />}
    </main>
  );
}

function SinglePrediction() {
  const [imageFile, setImageFile] = React.useState(null);
  const [previewUrl, setPreviewUrl] = React.useState("");
  const [qubits, setQubits] = React.useState(10);
  const [lambdaValue, setLambdaValue] = React.useState(0.5);
  const [demoMode, setDemoMode] = React.useState(true);
  const [predictionResponse, setPredictionResponse] = React.useState(null);
  const [displayedPrediction, setDisplayedPrediction] = React.useState(null);
  const [isRunning, setIsRunning] = React.useState(false);
  const [analysisComplete, setAnalysisComplete] = React.useState(false);
  const [status, setStatus] = React.useState("idle");
  const [activeStep, setActiveStep] = React.useState(-1);
  const [error, setError] = React.useState("");
  const inferenceRef = React.useRef(null);
  const runIdRef = React.useRef(0);

  React.useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith("blob:")) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  async function handleImageChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setImageFile(file);
    setDemoMode(false);
    setPredictionResponse(null);
    setDisplayedPrediction(null);
    setAnalysisComplete(false);
    setError("");
    if (previewUrl && previewUrl.startsWith("blob:")) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(file));
  }

  async function runPrediction() {
    if (isRunning) return;

    setError("");
    setPredictionResponse(null);
    setDisplayedPrediction(null);
    setAnalysisComplete(false);
    setActiveStep(-1);

    const file = imageFile || (demoMode ? createDemoImageFile() : null);
    if (!file) {
      setError("Upload an MRI image or enable Demo Mode before running prediction.");
      return;
    }

    if (!imageFile && demoMode) setPreviewUrl("");
    inferenceRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });

    try {
      const runId = runIdRef.current + 1;
      runIdRef.current = runId;
      let responseReceived = false;

      setIsRunning(true);
      setStatus("processing");

      const predictionPromise = api.predictSingle({
        image: file,
        numberOfQubits: qubits,
        numberOfLayers: LAYERS,
        lambdaValue,
      }).then((prediction) => {
        responseReceived = true;
        if (runIdRef.current === runId) {
          setPredictionResponse(prediction);
        }
        return prediction;
      });

      const animationPromise = runInferenceAnimation(runId, runIdRef, setActiveStep);
      await Promise.race([predictionPromise, animationPromise]);
      if (runIdRef.current !== runId) return;
      if (!responseReceived) {
        setStatus("waiting");
      }

      await animationPromise;
      const prediction = await predictionPromise;
      if (runIdRef.current !== runId) return;

      setDisplayedPrediction(prediction);
      setAnalysisComplete(true);
      setStatus("finished");
      setIsRunning(false);
    } catch (caught) {
      runIdRef.current += 1;
      setIsRunning(false);
      setAnalysisComplete(false);
      setStatus("idle");
      setActiveStep(-1);
      setError(caught.message || "Prediction failed.");
    }
  }

  const statusLabel = getSingleStatusLabel(status, analysisComplete);

  return (
    <section className="workspace-grid">
      <aside className="panel controls-panel">
        <h2>Input and Model Configuration</h2>
        <label className="upload-zone">
          <Upload size={22} />
          <span>Upload single MRI scan</span>
          <input type="file" accept="image/*" onChange={handleImageChange} />
        </label>

        <label className="toggle-row">
          <input type="checkbox" checked={demoMode} onChange={(event) => setDemoMode(event.target.checked)} />
          <span>Demo Mode sample MRI</span>
        </label>

        <ImagePreview previewUrl={previewUrl} demoMode={demoMode} />

        <QubitSelector value={qubits} onChange={setQubits} />
        <Slider
          label="Lambda"
          value={lambdaValue}
          min={0}
          max={1}
          step={0.1}
          onChange={(value) => setLambdaValue(Number(value))}
        />

        <ConfigSummary qubits={qubits} lambdaValue={lambdaValue} />
        <button className="primary-action" onClick={runPrediction} disabled={isRunning}>
          <Play size={18} /> {isRunning ? "Running..." : "Run Prediction"}
        </button>
        {error ? <p className="error-text">{error}</p> : null}
      </aside>

      <section className="diagram-column">
        <ArchitectureDiagram
          qubits={qubits}
          previewUrl={previewUrl}
          demoMode={demoMode}
          activeStep={activeStep}
          analysisComplete={analysisComplete}
        />

        <section className="panel inference-panel" ref={inferenceRef}>
          <div className="section-heading">
            <h2>Inference Visualization</h2>
            <span className={`status-chip ${status}`}>{statusLabel}</span>
          </div>
          <div className="progress-track" aria-hidden="true">
            <div
              className="progress-fill"
              style={{
                width:
                  activeStep >= 0
                    ? `${((activeStep + (analysisComplete ? 1 : 0)) / FLOW_STEPS.length) * 100}%`
                    : "0%",
              }}
            />
          </div>
          <div className="flow-steps">
            {FLOW_STEPS.map((step, index) => (
              <div
                key={step}
                className={`flow-step ${index === 2 || index === 3 ? "parallel" : ""} ${
                  index < activeStep || analysisComplete ? "complete" : ""
                } ${
                  index === activeStep && !analysisComplete ? "current" : ""
                }`}
              >
                <span>{index + 1}</span>
                <p>{step}</p>
              </div>
            ))}
          </div>
          {status === "waiting" ? <p className="waiting-note">Waiting for model response...</p> : null}
        </section>

        {predictionResponse && isRunning && !displayedPrediction ? (
          <p className="held-result-note">Prediction received. Revealing results after the inference flow completes.</p>
        ) : null}
        {displayedPrediction ? <ResultCards result={displayedPrediction} /> : null}
      </section>
    </section>
  );
}

function BatchEvaluation() {
  const [dementedFiles, setDementedFiles] = React.useState([]);
  const [nonDementedFiles, setNonDementedFiles] = React.useState([]);
  const [comparison, setComparison] = React.useState(null);
  const [selectedMetrics, setSelectedMetrics] = React.useState(METRIC_OPTIONS.map((metric) => metric.key));
  const [status, setStatus] = React.useState("idle");
  const [error, setError] = React.useState("");
  const totalImages = dementedFiles.length + nonDementedFiles.length;

  async function runBatch() {
    setError("");
    setComparison(null);
    if (!dementedFiles.length || !nonDementedFiles.length) {
      setError("Upload at least one image for each class before running qubit comparison.");
      return;
    }

    try {
      setStatus("loading");
      const response = await api.evaluateQubits({
        dementedImages: dementedFiles,
        nonDementedImages: nonDementedFiles,
        lambdaValue: QUBIT_COMPARISON_LAMBDA,
        numberOfLayers: LAYERS,
        batchSize: QUBIT_COMPARISON_BATCH_SIZE,
      });
      setComparison(response);
      setStatus("finished");
    } catch (caught) {
      setStatus("idle");
      setError(caught.message || "Qubit comparison failed.");
    }
  }

  function toggleMetric(metricKey) {
    setSelectedMetrics((current) => {
      if (current.includes(metricKey)) {
        return current.length === 1 ? current : current.filter((key) => key !== metricKey);
      }
      return [...current, metricKey];
    });
  }

  return (
    <section className="batch-layout">
      <aside className="panel controls-panel">
        <h2>Batch Inputs</h2>
        <BatchUpload label="Upload demented images" files={dementedFiles} onChange={setDementedFiles} />
        <BatchUpload label="Upload non-demented images" files={nonDementedFiles} onChange={setNonDementedFiles} />
        <div className="batch-counts">
          <span>Demented: <strong>{dementedFiles.length}</strong></span>
          <span>Non-demented: <strong>{nonDementedFiles.length}</strong></span>
          <span>Total: <strong>{totalImages}</strong></span>
        </div>
        <div className="fixed-config-card">
          <h2>Fixed Comparison Configuration</h2>
          <div className="summary-grid">
            <SummaryItem icon={<Activity size={17} />} label="Lambda" value={QUBIT_COMPARISON_LAMBDA.toFixed(1)} />
            <SummaryItem icon={<Layers size={17} />} label="Layers" value={LAYERS} />
            <SummaryItem icon={<Gauge size={17} />} label="Batch size" value={QUBIT_COMPARISON_BATCH_SIZE} />
            <SummaryItem icon={<Gauge size={17} />} label="Compared qubits" value="8, 10, 12, 16" />
          </div>
        </div>
        <MetricSelector selectedMetrics={selectedMetrics} onToggle={toggleMetric} />
        <button className="primary-action" onClick={runBatch} disabled={status === "loading"}>
          <Play size={18} /> {status === "loading" ? "Comparing..." : "Run Qubit Comparison"}
        </button>
        {error ? <p className="error-text">{error}</p> : null}
      </aside>

      <section className="batch-results">
        <QubitComparisonChart data={comparison?.results || []} selectedMetrics={selectedMetrics} />
        <article className="panel interpretation">
          <h2>Qubit Comparison Interpretation</h2>
          <p>
            Lambda is fixed at 0.2 to evaluate the hybrid regime. This view compares the effect of quantum-head size by running 8-, 10-, 12-, and 16-qubit models on the same uploaded batch.
          </p>
          {comparison ? <p className="chart-legend">Batch size used: {comparison.batch_size_used}</p> : null}
        </article>
      </section>
    </section>
  );
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

async function runInferenceAnimation(runId, runIdRef, setActiveStep) {
  for (let index = 0; index < FLOW_STEPS.length; index += 1) {
    if (runIdRef.current !== runId) return;
    setActiveStep(index);
    await sleep(560);
  }
}

function getSingleStatusLabel(status, analysisComplete) {
  if (analysisComplete) return "Finished analysis";
  if (status === "processing") return "Processing";
  if (status === "waiting") return "Waiting for model response...";
  return "Ready";
}

function ImagePreview({ previewUrl, demoMode }) {
  return (
    <div className="image-preview">
      {previewUrl ? (
        <img src={previewUrl} alt="Uploaded MRI preview" />
      ) : demoMode ? (
        <DemoMri />
      ) : (
        <div className="empty-preview">MRI preview</div>
      )}
    </div>
  );
}

function DemoMri() {
  return (
    <svg viewBox="0 0 220 220" role="img" aria-label="Demo MRI preview">
      <rect width="220" height="220" fill="#111827" />
      <ellipse cx="110" cy="108" rx="70" ry="86" fill="#d8dee9" opacity="0.92" />
      <ellipse cx="110" cy="108" rx="48" ry="62" fill="#6b7280" opacity="0.55" />
      <path d="M82 91c16-26 46-24 58 0 13 26-1 55-30 62-31-8-45-36-28-62Z" fill="#f9fafb" opacity="0.75" />
      <path d="M100 54c7 19 7 88 0 112M120 54c-7 19-7 88 0 112" stroke="#374151" strokeWidth="5" opacity="0.45" />
      <circle cx="87" cy="121" r="8" fill="#111827" opacity="0.45" />
      <circle cx="134" cy="121" r="8" fill="#111827" opacity="0.45" />
    </svg>
  );
}

function QubitSelector({ value, onChange }) {
  return (
    <div className="field-block">
      <label>Number of qubits</label>
      <div className="segmented">
        {QUBIT_OPTIONS.map((option) => (
          <button key={option} className={value === option ? "active" : ""} onClick={() => onChange(option)}>
            {option}
          </button>
        ))}
      </div>
    </div>
  );
}

function Slider({ label, value, min, max, step, onChange }) {
  return (
    <div className="field-block">
      <div className="slider-label">
        <label>{label}</label>
        <strong>{Number(value).toFixed(1)}</strong>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(event.target.value)} />
      <div className="range-endpoints">
        <span>{min.toFixed(1)}</span>
        <span>{max.toFixed(1)}</span>
      </div>
    </div>
  );
}

function ConfigSummary({ qubits, lambdaValue }) {
  return (
    <div className="summary-grid">
      <SummaryItem icon={<Gauge size={17} />} label="Qubits" value={qubits} />
      <SummaryItem icon={<Layers size={17} />} label="Layers" value="2" />
      <SummaryItem icon={<Activity size={17} />} label="Lambda" value={typeof lambdaValue === "number" ? lambdaValue.toFixed(1) : lambdaValue} />
      <SummaryItem icon={<Gauge size={17} />} label="Threshold" value="0.5" />
    </div>
  );
}

function SummaryItem({ icon, label, value }) {
  return (
    <div className="summary-item">
      {icon}
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ArchitectureDiagram({ qubits, previewUrl, demoMode, activeStep, analysisComplete }) {
  const nodes = [
    {
      id: "image",
      className: "node-image",
      label: "Uploaded MRI image",
      detail: previewUrl || demoMode ? "scan input" : "awaiting upload",
      icon: <Brain size={24} />,
    },
    {
      id: "backbone",
      className: "node-backbone",
      label: "Classical CNN backbone",
      detail: "ResNet-style extractor",
      icon: <Layers size={24} />,
    },
    {
      id: "features",
      className: "node-features",
      label: "12-dimensional feature vector",
      detail: "shared compact representation",
      icon: <Layers size={24} />,
    },
    {
      id: "classical",
      className: "node-classical",
      label: "Classical prediction head",
      detail: "dense output head",
      icon: <Layers size={24} />,
    },
    {
      id: "quantum",
      className: "node-quantum",
      label: `${qubits}-qubit VQC`,
      detail: "2 strongly entangling layers",
      icon: <Activity size={24} />,
    },
    {
      id: "ensemble",
      className: "node-ensemble",
      label: "Ensemble prediction",
      detail: "max(classical, quantum)",
      icon: <Layers size={24} />,
    },
    {
      id: "final",
      className: "node-final",
      label: "Final prediction",
      detail: "threshold at 0.5",
      icon: <Layers size={24} />,
    },
  ];

  const nodeState = (id) => getArchitectureNodeState(id, activeStep, analysisComplete);
  const connectorState = (id) => getArchitectureConnectorState(id, activeStep, analysisComplete);

  return (
    <section className="panel architecture-panel">
      <div className="section-heading">
        <h2>Live Model Architecture</h2>
        <span>{qubits}-qubit VQC selected</span>
      </div>
      <div className="architecture-flow">
        {nodes.map((node) => (
          <div
            key={node.id}
            className={`arch-block ${node.className} ${nodeState(node.id)}`}
          >
            {node.icon}
            <strong>{node.label}</strong>
            <span>{node.detail}</span>
            {(activeStep === 2 || activeStep === 3) && (node.id === "classical" || node.id === "quantum") ? (
              <em>{activeStep === 2 ? "branch input" : "predicting..."}</em>
            ) : null}
          </div>
        ))}
        <div className={`arch-connector connector-image-backbone ${connectorState("image-backbone")}`}>-&gt;</div>
        <div className={`arch-connector connector-backbone-features ${connectorState("backbone-features")}`}>-&gt;</div>
        <div className={`arch-connector connector-feature-classical branch ${connectorState("feature-classical")}`}>-&gt;</div>
        <div className={`arch-connector connector-feature-quantum branch ${connectorState("feature-quantum")}`}>-&gt;</div>
        <div className={`arch-connector connector-classical-ensemble branch ${connectorState("classical-ensemble")}`}>-&gt;</div>
        <div className={`arch-connector connector-quantum-ensemble branch ${connectorState("quantum-ensemble")}`}>-&gt;</div>
        <div className={`arch-connector connector-ensemble-final ${connectorState("ensemble-final")}`}>-&gt;</div>
      </div>
    </section>
  );
}

function getArchitectureNodeState(id, activeStep, analysisComplete) {
  if (analysisComplete) {
    return id === "final" ? "success complete" : "complete";
  }

  const activeByStep = {
    0: ["image", "backbone"],
    1: ["backbone", "features"],
    2: ["features", "classical", "quantum"],
    3: ["classical", "quantum"],
    4: ["classical", "quantum", "ensemble"],
    5: ["ensemble", "final"],
  };
  const completeByStep = {
    1: ["image"],
    2: ["image", "backbone"],
    3: ["image", "backbone", "features"],
    4: ["image", "backbone", "features", "classical", "quantum"],
    5: ["image", "backbone", "features", "classical", "quantum", "ensemble"],
  };

  if ((activeByStep[activeStep] || []).includes(id)) return "active";
  if ((completeByStep[activeStep] || []).includes(id)) return "complete";
  return "";
}

function getArchitectureConnectorState(id, activeStep, analysisComplete) {
  if (analysisComplete) return "lit";

  const activeByStep = {
    0: ["image-backbone"],
    1: ["backbone-features"],
    2: ["feature-classical", "feature-quantum"],
    4: ["classical-ensemble", "quantum-ensemble"],
    5: ["ensemble-final"],
  };
  const completeByStep = {
    1: ["image-backbone"],
    2: ["image-backbone", "backbone-features"],
    3: ["image-backbone", "backbone-features", "feature-classical", "feature-quantum"],
    4: ["image-backbone", "backbone-features", "feature-classical", "feature-quantum"],
    5: [
      "image-backbone",
      "backbone-features",
      "feature-classical",
      "feature-quantum",
      "classical-ensemble",
      "quantum-ensemble",
    ],
  };

  if ((activeByStep[activeStep] || []).includes(id)) return "lit active";
  if ((completeByStep[activeStep] || []).includes(id)) return "lit";
  return "";
}

function ResultCards({ result }) {
  const cards = [
    ["Classical Head Prediction", result.classical_probability],
    ["Quantum Head Prediction", result.quantum_probability],
    ["Ensemble Prediction", result.ensemble_probability],
    ["Final Diagnosis", result.ensemble_probability, result.final_label],
  ];

  return (
    <section className="results-section">
      <p className="threshold-note">Threshold: probability &gt;= 0.5 indicates demented.</p>
      <div className="result-grid">
        {cards.map(([title, probability, explicitLabel]) => {
          const label = explicitLabel || (probability >= result.threshold ? "Demented" : "Non-demented");
          return (
            <article className="result-card" key={title}>
              <span>{title}</span>
              <strong>{Number(probability).toFixed(3)}</strong>
              <p className={label === "Demented" ? "label-positive" : "label-negative"}>{label}</p>
            </article>
          );
        })}
      </div>
    </section>
  );
}

function BatchUpload({ label, files, onChange }) {
  return (
    <label className="upload-zone compact">
      <Upload size={20} />
      <span>{label}</span>
      <small>{files.length} image{files.length === 1 ? "" : "s"} selected</small>
      <input type="file" accept="image/*" multiple onChange={(event) => onChange(Array.from(event.target.files || []))} />
    </label>
  );
}

function MetricSelector({ selectedMetrics, onToggle }) {
  return (
    <div className="metric-selector">
      <label>Metrics</label>
      <div className="metric-checkboxes">
        {METRIC_OPTIONS.map((metric) => (
          <label key={metric.key} className="metric-checkbox">
            <input
              type="checkbox"
              checked={selectedMetrics.includes(metric.key)}
              onChange={() => onToggle(metric.key)}
            />
            <span style={{ "--metric-color": metric.color }}>{metric.label}</span>
          </label>
        ))}
      </div>
    </div>
  );
}

function QubitComparisonChart({ data, selectedMetrics }) {
  const width = 880;
  const height = 420;
  const pad = { top: 34, right: 28, bottom: 58, left: 52 };
  const metrics = METRIC_OPTIONS.filter((metric) => selectedMetrics.includes(metric.key));
  const chartData = data.length
    ? data
    : QUBIT_OPTIONS.map((number_of_qubits) => ({ number_of_qubits }));
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const groupWidth = plotWidth / chartData.length;
  const barGap = 6;
  const barWidth = Math.max(12, Math.min(34, (groupWidth - 24) / Math.max(metrics.length, 1) - barGap));

  return (
    <article className="panel chart-panel qubit-chart-panel">
      <div className="section-heading">
        <h2>Performance Across Qubit Counts</h2>
        <span className="status-chip finished">Lambda 0.2, layers 2</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Grouped metric bar chart across qubit counts">
        <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} className="axis" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} className="axis" />
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = height - pad.bottom - tick * plotHeight;
          return (
            <g key={tick}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} className="gridline" />
              <text x={14} y={y + 4}>{tick.toFixed(2)}</text>
            </g>
          );
        })}
        {chartData.map((item, groupIndex) => {
          const groupX = pad.left + groupIndex * groupWidth + groupWidth / 2;
          const firstBarX = groupX - ((barWidth + barGap) * metrics.length - barGap) / 2;
          return (
            <g key={item.number_of_qubits}>
              {metrics.map((metric, metricIndex) => {
                const value = Number(item[metric.key] || 0);
                const barHeight = value * plotHeight;
                const x = firstBarX + metricIndex * (barWidth + barGap);
                const y = height - pad.bottom - barHeight;
                return (
                  <g key={metric.key}>
                    <rect
                      className="metric-bar"
                      x={x}
                      y={y}
                      width={barWidth}
                      height={barHeight}
                      rx="4"
                      fill={metric.color}
                    >
                      <title>{`${item.number_of_qubits} qubits • ${metric.label}: ${value.toFixed(3)}`}</title>
                    </rect>
                  </g>
                );
              })}
              <text x={groupX - 8} y={height - 20}>{item.number_of_qubits}</text>
            </g>
          );
        })}
        <text x={width / 2 - 52} y={height - 2}>Number of qubits</text>
      </svg>
      <div className="chart-legend-row">
        {metrics.map((metric) => (
          <span key={metric.key}>
            <i style={{ background: metric.color }} />
            {metric.label}
          </span>
        ))}
      </div>
    </article>
  );
}

function MetricChart({ title, metricKey, data }) {
  const width = 520;
  const height = 280;
  const pad = 42;
  const values = data.length ? data : LAMBDA_VALUES.map((lambda) => ({ lambda, [metricKey]: 0 }));
  const points = values.map((item, index) => {
    const x = pad + (index / (values.length - 1 || 1)) * (width - pad * 1.5);
    const y = height - pad - item[metricKey] * (height - pad * 1.6);
    return { x, y, ...item };
  });
  const path = points.map((point, index) => `${index === 0 ? "M" : "L"} ${point.x} ${point.y}`).join(" ");

  return (
    <article className="panel chart-panel">
      <h2>{title}</h2>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title}>
        <line x1={pad} y1={height - pad} x2={width - pad / 2} y2={height - pad} className="axis" />
        <line x1={pad} y1={pad / 2} x2={pad} y2={height - pad} className="axis" />
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = height - pad - tick * (height - pad * 1.6);
          return (
            <g key={tick}>
              <line x1={pad} x2={width - pad / 2} y1={y} y2={y} className="gridline" />
              <text x={12} y={y + 4}>{tick.toFixed(2)}</text>
            </g>
          );
        })}
        {data.length ? <path d={path} className="metric-line" /> : null}
        {points.map((point) => (
          <g key={point.lambda}>
            {data.length ? <circle cx={point.x} cy={point.y} r="4" className="metric-dot" /> : null}
            <text x={point.x - 9} y={height - 16}>{point.lambda.toFixed(1)}</text>
          </g>
        ))}
        <text x={width / 2 - 30} y={height - 2}>Lambda</text>
      </svg>
      <p className="chart-legend">Metric value across lambda values 0.0 through 1.0</p>
    </article>
  );
}

function createDemoImageFile() {
  const svg = `
    <svg xmlns="http://www.w3.org/2000/svg" width="220" height="220" viewBox="0 0 220 220">
      <rect width="220" height="220" fill="#111827"/>
      <ellipse cx="110" cy="108" rx="70" ry="86" fill="#d8dee9"/>
      <ellipse cx="110" cy="108" rx="48" ry="62" fill="#6b7280" opacity="0.55"/>
      <path d="M82 91c16-26 46-24 58 0 13 26-1 55-30 62-31-8-45-36-28-62Z" fill="#f9fafb" opacity="0.75"/>
    </svg>`;
  return new File([svg], "demo-mri.svg", { type: "image/svg+xml" });
}

createRoot(document.getElementById("root")).render(<App />);
