import { useState, useCallback, useRef, useEffect } from "react";

// ─── JSZip CDN loaded via script tag ───────────────────────────────────────
// We'll use dynamic import approach for JSZip

const SCORE_THRESHOLD_DEFAULT = 70;

const PROVIDERS = {
  gemini: {
    label: "Google Gemini",
    models: ["gemini-2.0-flash-lite", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
    placeholder: "AIza...",
    color: "#4285F4",
  },
  openai: {
    label: "OpenAI",
    models: ["gpt-4.1", "gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
    placeholder: "sk-...",
    color: "#10a37f",
  },
  groq: {
    label: "Groq",
    models: ["llama-3.2-11b-vision-preview", "llama-3.2-90b-vision-preview", "llava-v1.5-7b-4096-preview"],
    placeholder: "gsk_...",
    color: "#f55036",
  },
};

const FILE_TYPES = {
  image: ["jpg", "jpeg", "png"],
  video: ["mp4", "mov"],
  vector: ["svg", "eps", "ai"],
};

function getFileType(filename) {
  const ext = filename.split(".").pop().toLowerCase();
  for (const [type, exts] of Object.entries(FILE_TYPES)) {
    if (exts.includes(ext)) return type;
  }
  return "unknown";
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1048576).toFixed(1) + " MB";
}

// ─── AI PROMPTS ─────────────────────────────────────────────────────────────
function buildPrompt(fileType, filename, fileSize) {
  const base = `You are a professional microstock quality evaluator with 15+ years of experience reviewing assets for platforms like Shutterstock, Adobe Stock, Getty Images, and Pond5. Analyze this ${fileType} file and return ONLY valid JSON.`;

  const imagePrompt = `${base}

File: "${filename}" (${formatBytes(fileSize)})

Evaluate this IMAGE for microstock suitability. Check:
1. Technical Quality: noise level, blur/focus, exposure (over/under), compression artifacts, resolution adequacy
2. Composition: rule of thirds, subject placement, balance, visual hierarchy
3. Commercial Value: market demand, versatility, isolated vs cluttered background
4. Legal/IP Risk: logos, trademarks, copyrighted content, recognizable faces without model release indicators
5. Keyword Potential: how many categories/concepts this could serve

Return ONLY this JSON (no markdown, no explanation):
{
  "score": <integer 0-100>,
  "decision": "<ACCEPTED|REJECTED>",
  "summary": "<one sentence verdict>",
  "issues": ["<specific issue 1>", "<specific issue 2>"],
  "strengths": ["<strength 1>", "<strength 2>"],
  "technical": {
    "noise": "<low|medium|high>",
    "focus": "<sharp|soft|blurry>",
    "exposure": "<correct|overexposed|underexposed>",
    "artifacts": "<none|minor|severe>",
    "resolution": "<adequate|borderline|insufficient>"
  },
  "commercial": {
    "usability": "<high|medium|low>",
    "ip_risk": "<none|low|medium|high>",
    "background": "<isolated|clean|cluttered>",
    "market_demand": "<high|medium|niche|low>"
  },
  "keywords": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>", "<keyword5>"]
}`;

  const videoPrompt = `${base}

File: "${filename}" (${formatBytes(fileSize)})

Evaluate this VIDEO for microstock suitability. Check:
1. Technical Quality: resolution, stability (shaky/smooth), lighting consistency, frame artifacts
2. Duration: suitability for stock (typically 5-60 seconds ideal)
3. Commercial Value: concept clarity, versatility, loop potential
4. Legal/IP Risk: logos, faces, locations, music

Return ONLY this JSON (no markdown, no explanation):
{
  "score": <integer 0-100>,
  "decision": "<ACCEPTED|REJECTED>",
  "summary": "<one sentence verdict>",
  "issues": ["<specific issue 1>", "<specific issue 2>"],
  "strengths": ["<strength 1>", "<strength 2>"],
  "technical": {
    "stability": "<stable|slightly_shaky|very_shaky>",
    "lighting": "<consistent|variable|poor>",
    "artifacts": "<none|minor|severe>",
    "resolution": "<4K|1080p|720p|below_720p>"
  },
  "commercial": {
    "usability": "<high|medium|low>",
    "ip_risk": "<none|low|medium|high>",
    "loop_potential": "<high|medium|low|none>",
    "duration_suitability": "<ideal|acceptable|too_short|too_long>"
  },
  "keywords": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>", "<keyword5>"]
}`;

  const vectorPrompt = `${base}

File: "${filename}" (${formatBytes(fileSize)})

Evaluate this VECTOR file for microstock suitability. Check:
1. Technical Quality: clean paths, no broken shapes, proper structure
2. Scalability: true vector scalability, no embedded rasters that would limit it
3. Commercial Value: concept clarity, versatility, style appeal
4. Legal/IP Risk: trademarked shapes, logos, copyrighted characters

Return ONLY this JSON (no markdown, no explanation):
{
  "score": <integer 0-100>,
  "decision": "<ACCEPTED|REJECTED>",
  "summary": "<one sentence verdict>",
  "issues": ["<specific issue 1>", "<specific issue 2>"],
  "strengths": ["<strength 1>", "<strength 2>"],
  "technical": {
    "path_quality": "<clean|minor_issues|broken>",
    "scalability": "<fully_scalable|mostly_scalable|limited>",
    "structure": "<well_organized|messy|broken>"
  },
  "commercial": {
    "usability": "<high|medium|low>",
    "ip_risk": "<none|low|medium|high>",
    "style": "<modern|classic|trendy|dated>",
    "versatility": "<high|medium|low>"
  },
  "keywords": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>", "<keyword5>"]
}`;

  const prompts = { image: imagePrompt, video: videoPrompt, vector: vectorPrompt };
  return prompts[fileType] || imagePrompt;
}

// ─── API CALLERS ─────────────────────────────────────────────────────────────
async function callGemini(apiKey, model, prompt, imageBase64, mimeType) {
  const parts = [{ text: prompt }];
  if (imageBase64 && mimeType) {
    parts.unshift({ inline_data: { mime_type: mimeType, data: imageBase64 } });
  }
  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${apiKey}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ contents: [{ parts }] }),
    }
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err?.error?.message || `Gemini API error ${res.status}`);
  }
  const data = await res.json();
  return data.candidates?.[0]?.content?.parts?.[0]?.text || "";
}

async function callOpenAI(apiKey, model, prompt, imageBase64, mimeType) {
  const messages = [{ role: "user", content: [] }];
  if (imageBase64 && mimeType && mimeType.startsWith("image/")) {
    messages[0].content.push({
      type: "image_url",
      image_url: { url: `data:${mimeType};base64,${imageBase64}`, detail: "auto" },
    });
  }
  messages[0].content.push({ type: "text", text: prompt });

  const res = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({ model, messages, max_tokens: 1000, temperature: 0.3 }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err?.error?.message || `OpenAI API error ${res.status}`);
  }
  const data = await res.json();
  return data.choices?.[0]?.message?.content || "";
}

async function callGroq(apiKey, model, prompt, imageBase64, mimeType) {
  const content = [];
  if (imageBase64 && mimeType && mimeType.startsWith("image/")) {
    content.push({ type: "image_url", image_url: { url: `data:${mimeType};base64,${imageBase64}` } });
  }
  content.push({ type: "text", text: prompt });

  const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({ model, messages: [{ role: "user", content }], max_tokens: 1000, temperature: 0.3 }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err?.error?.message || `Groq API error ${res.status}`);
  }
  const data = await res.json();
  return data.choices?.[0]?.message?.content || "";
}

async function analyzeFile(file, provider, model, apiKey) {
  const fileType = getFileType(file.name);
  const prompt = buildPrompt(fileType, file.name, file.size);

  let imageBase64 = null;
  let mimeType = null;

  if (fileType === "image" || fileType === "vector") {
    try {
      const mime = file.type || "image/jpeg";
      if (mime.startsWith("image/") || file.name.endsWith(".svg")) {
        mimeType = mime || "image/svg+xml";
        imageBase64 = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = (e) => resolve(e.target.result.split(",")[1]);
          reader.onerror = reject;
          reader.readAsDataURL(file);
        });
      }
    } catch (e) {
      // Proceed without image data
    }
  }

  let rawText = "";
  if (provider === "gemini") rawText = await callGemini(apiKey, model, prompt, imageBase64, mimeType);
  else if (provider === "openai") rawText = await callOpenAI(apiKey, model, prompt, imageBase64, mimeType);
  else if (provider === "groq") rawText = await callGroq(apiKey, model, prompt, imageBase64, mimeType);

  // Parse JSON from response
  const jsonMatch = rawText.match(/\{[\s\S]*\}/);
  if (!jsonMatch) throw new Error("AI returned invalid response format");

  const parsed = JSON.parse(jsonMatch[0]);
  return {
    ...parsed,
    fileType,
    provider,
    model,
    analyzedAt: new Date().toISOString(),
  };
}

// ─── SCORE BADGE ─────────────────────────────────────────────────────────────
function ScoreBadge({ score, size = "md" }) {
  const color =
    score >= 80 ? "#00d4a0" : score >= 70 ? "#f0c040" : score >= 50 ? "#ff8c42" : "#ff4060";
  const sizes = { sm: "text-xs px-2 py-0.5", md: "text-sm px-3 py-1", lg: "text-lg px-4 py-1.5" };
  return (
    <span
      className={`font-bold rounded-full font-mono ${sizes[size]}`}
      style={{ background: color + "22", color, border: `1px solid ${color}55` }}
    >
      {score}
    </span>
  );
}

// ─── FILE CARD ────────────────────────────────────────────────────────────────
function FileCard({ item, threshold, verbose }) {
  const [expanded, setExpanded] = useState(false);
  const fileType = getFileType(item.file.name);
  const isImage = fileType === "image";
  const previewUrl = isImage ? item.previewUrl : null;

  const statusColors = {
    pending: "#888",
    processing: "#4285F4",
    done: item.result?.decision === "ACCEPTED" ? "#00d4a0" : "#ff4060",
    error: "#ff8c42",
  };

  const statusLabels = {
    pending: "Pending",
    processing: "Analyzing…",
    done: item.result?.decision === "ACCEPTED" ? "ACCEPTED" : "REJECTED",
    error: "Error",
  };

  return (
    <div
      className="rounded-xl overflow-hidden transition-all duration-300"
      style={{
        background: "#1a1f2e",
        border: `1px solid ${item.status === "done"
          ? item.result?.decision === "ACCEPTED" ? "#00d4a033" : "#ff406033"
          : "#ffffff11"}`,
      }}
    >
      <div className="flex items-center gap-3 p-3">
        {/* Thumbnail */}
        <div
          className="w-14 h-14 rounded-lg flex-shrink-0 flex items-center justify-center overflow-hidden"
          style={{ background: "#0d1117" }}
        >
          {previewUrl ? (
            <img src={previewUrl} alt="" className="w-full h-full object-cover" />
          ) : (
            <span className="text-2xl">
              {fileType === "video" ? "🎬" : fileType === "vector" ? "🔷" : "📄"}
            </span>
          )}
        </div>

        {/* Info */}
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium text-white truncate" title={item.file.name}>
            {item.file.name}
          </p>
          <p className="text-xs" style={{ color: "#888" }}>
            {formatBytes(item.file.size)} · {fileType.toUpperCase()}
          </p>
          {item.status === "processing" && (
            <div className="mt-1 h-1 rounded-full overflow-hidden" style={{ background: "#ffffff11" }}>
              <div
                className="h-full rounded-full animate-pulse"
                style={{ width: "60%", background: "#4285F4" }}
              />
            </div>
          )}
        </div>

        {/* Status / Score */}
        <div className="flex items-center gap-2 flex-shrink-0">
          {item.status === "done" && item.result && (
            <ScoreBadge score={item.result.score} />
          )}
          <span
            className="text-xs font-semibold px-2 py-1 rounded-full"
            style={{
              background: statusColors[item.status] + "22",
              color: statusColors[item.status],
            }}
          >
            {statusLabels[item.status]}
          </span>
          {item.status === "done" && (
            <button
              onClick={() => setExpanded(!expanded)}
              className="text-xs px-2 py-1 rounded-lg transition-colors"
              style={{ background: "#ffffff11", color: "#888" }}
            >
              {expanded ? "▲" : "▼"}
            </button>
          )}
        </div>
      </div>

      {/* Error message */}
      {item.status === "error" && item.error && (
        <div className="px-3 pb-3">
          <p className="text-xs px-3 py-2 rounded-lg" style={{ background: "#ff406011", color: "#ff8080" }}>
            ⚠️ {item.error}
          </p>
        </div>
      )}

      {/* Expanded details */}
      {expanded && item.result && (
        <div className="px-3 pb-3 space-y-3 border-t" style={{ borderColor: "#ffffff0a" }}>
          <div className="pt-3">
            <p className="text-xs italic" style={{ color: "#aaa" }}>"{item.result.summary}"</p>
          </div>

          {/* Strengths & Issues */}
          <div className="grid grid-cols-2 gap-2">
            <div>
              <p className="text-xs font-semibold mb-1" style={{ color: "#00d4a0" }}>✓ Strengths</p>
              {(item.result.strengths || []).map((s, i) => (
                <p key={i} className="text-xs mb-0.5" style={{ color: "#aaa" }}>• {s}</p>
              ))}
            </div>
            <div>
              <p className="text-xs font-semibold mb-1" style={{ color: "#ff4060" }}>✗ Issues</p>
              {(item.result.issues || []).map((s, i) => (
                <p key={i} className="text-xs mb-0.5" style={{ color: "#aaa" }}>• {s}</p>
              ))}
            </div>
          </div>

          {/* Technical metrics */}
          {verbose && item.result.technical && (
            <div>
              <p className="text-xs font-semibold mb-1" style={{ color: "#888" }}>Technical Details</p>
              <div className="flex flex-wrap gap-1">
                {Object.entries(item.result.technical).map(([k, v]) => (
                  <span
                    key={k}
                    className="text-xs px-2 py-0.5 rounded-full"
                    style={{ background: "#ffffff0a", color: "#aaa" }}
                  >
                    {k}: <span style={{ color: "#ddd" }}>{v}</span>
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Keywords */}
          {item.result.keywords && (
            <div>
              <p className="text-xs font-semibold mb-1" style={{ color: "#888" }}>Keywords</p>
              <div className="flex flex-wrap gap-1">
                {item.result.keywords.map((kw, i) => (
                  <span
                    key={i}
                    className="text-xs px-2 py-0.5 rounded-full"
                    style={{ background: "#4285F422", color: "#7bb3ff" }}
                  >
                    {kw}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Download individual report */}
          <button
            onClick={() => downloadReport(item)}
            className="text-xs px-3 py-1.5 rounded-lg transition-colors"
            style={{ background: "#ffffff0a", color: "#aaa" }}
          >
            ↓ Download Report JSON
          </button>
        </div>
      )}
    </div>
  );
}

function downloadReport(item) {
  const report = {
    filename: item.file.name,
    fileSize: item.file.size,
    fileType: getFileType(item.file.name),
    analysis: item.result,
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `report_${item.file.name}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
export default function MicrostockEvaluator() {
  const [items, setItems] = useState([]);
  const [isDragging, setIsDragging] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [provider, setProvider] = useState("gemini");
  const [model, setModel] = useState(PROVIDERS.gemini.models[0]);
  const [customModel, setCustomModel] = useState("");
  const [apiKeys, setApiKeys] = useState({ gemini: "", openai: "", groq: "" });
  const [threshold, setThreshold] = useState(SCORE_THRESHOLD_DEFAULT);
  const [filter, setFilter] = useState("all"); // all | accepted | rejected | pending | error
  const [sortBy, setSortBy] = useState("order"); // order | score-desc | score-asc | name
  const [verbose, setVerbose] = useState(false);
  const [showKeyMgmt, setShowKeyMgmt] = useState(false);
  const [concurrency, setConcurrency] = useState(3);
  const [activeTab, setActiveTab] = useState("upload"); // upload | results
  const [jszip, setJszip] = useState(null);
  const fileInputRef = useRef();
  const processingRef = useRef(false);

  // Load JSZip
  useEffect(() => {
    const script = document.createElement("script");
    script.src = "https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js";
    script.onload = () => setJszip(window.JSZip);
    document.head.appendChild(script);
  }, []);

  const addFiles = useCallback((files) => {
    const newItems = Array.from(files)
      .slice(0, 500 - items.length)
      .filter((f) => {
        const ext = f.name.split(".").pop().toLowerCase();
        return [...FILE_TYPES.image, ...FILE_TYPES.video, ...FILE_TYPES.vector].includes(ext);
      })
      .map((file) => ({
        id: Math.random().toString(36).slice(2),
        file,
        status: "pending",
        result: null,
        error: null,
        previewUrl: file.type.startsWith("image/") ? URL.createObjectURL(file) : null,
      }));

    setItems((prev) => [...prev, ...newItems]);
    if (newItems.length > 0) setActiveTab("upload");
  }, [items.length]);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
    addFiles(e.dataTransfer.files);
  }, [addFiles]);

  const processQueue = async () => {
    const key = apiKeys[provider];
    if (!key.trim()) {
      alert(`Please enter your ${PROVIDERS[provider].label} API key first.`);
      setShowKeyMgmt(true);
      return;
    }

    const activeModel = customModel.trim() || model;
    processingRef.current = true;
    setProcessing(true);
    setActiveTab("results");

    const pendingIds = items.filter((i) => i.status === "pending").map((i) => i.id);
    const queue = [...pendingIds];

    const runWorker = async () => {
      while (queue.length > 0 && processingRef.current) {
        const id = queue.shift();
        const item = items.find((i) => i.id === id) ||
          (await new Promise((res) => {
            setItems((prev) => {
              const found = prev.find((i) => i.id === id);
              res(found);
              return prev;
            });
          }));

        setItems((prev) =>
          prev.map((i) => (i.id === id ? { ...i, status: "processing" } : i))
        );

        try {
          let fileRef;
          setItems((prev) => {
            fileRef = prev.find((i) => i.id === id)?.file;
            return prev;
          });

          // Small delay to let state settle
          await new Promise((r) => setTimeout(r, 50));

          const fileItem = await new Promise((res) =>
            setItems((prev) => {
              const f = prev.find((i) => i.id === id);
              res(f);
              return prev;
            })
          );

          const result = await analyzeFile(fileItem.file, provider, activeModel, key);

          // Apply threshold to decision
          const finalDecision = result.score >= threshold ? "ACCEPTED" : "REJECTED";

          setItems((prev) =>
            prev.map((i) =>
              i.id === id
                ? { ...i, status: "done", result: { ...result, decision: finalDecision } }
                : i
            )
          );
        } catch (err) {
          setItems((prev) =>
            prev.map((i) =>
              i.id === id ? { ...i, status: "error", error: err.message } : i
            )
          );
        }
      }
    };

    await Promise.all(Array(Math.min(concurrency, pendingIds.length)).fill(0).map(runWorker));
    processingRef.current = false;
    setProcessing(false);
  };

  const stopProcessing = () => {
    processingRef.current = false;
    setProcessing(false);
  };

  const retryFailed = () => {
    setItems((prev) => prev.map((i) => (i.status === "error" ? { ...i, status: "pending", error: null } : i)));
  };

  const clearAll = () => {
    items.forEach((i) => { if (i.previewUrl) URL.revokeObjectURL(i.previewUrl); });
    setItems([]);
    setActiveTab("upload");
  };

  const downloadZip = async (type) => {
    if (!jszip) { alert("JSZip is still loading, please wait…"); return; }
    const filtered = items.filter(
      (i) => i.status === "done" && i.result?.decision === (type === "accepted" ? "ACCEPTED" : "REJECTED")
    );
    if (filtered.length === 0) { alert("No files in this category."); return; }

    const zip = new jszip();
    for (const item of filtered) {
      zip.file(item.file.name, item.file);
      const report = { filename: item.file.name, fileSize: item.file.size, analysis: item.result };
      zip.file(`reports/${item.file.name}.json`, JSON.stringify(report, null, 2));
    }
    const blob = await zip.generateAsync({ type: "blob", compression: "DEFLATE" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${type}_assets.zip`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Stats
  const stats = {
    total: items.length,
    pending: items.filter((i) => i.status === "pending").length,
    processing: items.filter((i) => i.status === "processing").length,
    done: items.filter((i) => i.status === "done").length,
    accepted: items.filter((i) => i.status === "done" && i.result?.decision === "ACCEPTED").length,
    rejected: items.filter((i) => i.status === "done" && i.result?.decision === "REJECTED").length,
    errors: items.filter((i) => i.status === "error").length,
    avgScore:
      items.filter((i) => i.status === "done" && i.result?.score != null).length > 0
        ? Math.round(
            items
              .filter((i) => i.status === "done" && i.result?.score != null)
              .reduce((acc, i) => acc + i.result.score, 0) /
              items.filter((i) => i.status === "done" && i.result?.score != null).length
          )
        : null,
  };

  const progressPct = stats.total > 0 ? Math.round(((stats.done + stats.errors) / stats.total) * 100) : 0;

  // Filtered & sorted items
  const displayItems = items
    .filter((i) => {
      if (filter === "accepted") return i.status === "done" && i.result?.decision === "ACCEPTED";
      if (filter === "rejected") return i.status === "done" && i.result?.decision === "REJECTED";
      if (filter === "pending") return i.status === "pending" || i.status === "processing";
      if (filter === "error") return i.status === "error";
      return true;
    })
    .sort((a, b) => {
      if (sortBy === "score-desc") return (b.result?.score ?? -1) - (a.result?.score ?? -1);
      if (sortBy === "score-asc") return (a.result?.score ?? 101) - (b.result?.score ?? 101);
      if (sortBy === "name") return a.file.name.localeCompare(b.file.name);
      return 0; // order
    });

  const hasKey = apiKeys[provider]?.trim().length > 0;

  return (
    <div
      className="min-h-screen"
      style={{
        background: "#0a0d16",
        fontFamily: "'DM Sans', 'Segoe UI', sans-serif",
        color: "#e0e6f0",
      }}
    >
      {/* Google Font */}
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: #0a0d16; }
        ::-webkit-scrollbar-thumb { background: #ffffff22; border-radius: 4px; }
        @keyframes spin { to { transform: rotate(360deg); } }
        @keyframes pulse-glow {
          0%, 100% { box-shadow: 0 0 0 0 #4285F444; }
          50% { box-shadow: 0 0 20px 4px #4285F422; }
        }
        .processing-pulse { animation: pulse-glow 2s ease-in-out infinite; }
      `}</style>

      {/* Header */}
      <header
        className="sticky top-0 z-50 flex items-center justify-between px-6 py-4"
        style={{
          background: "#0a0d16ee",
          backdropFilter: "blur(12px)",
          borderBottom: "1px solid #ffffff11",
        }}
      >
        <div className="flex items-center gap-3">
          <div
            className="w-9 h-9 rounded-xl flex items-center justify-center text-lg"
            style={{ background: "linear-gradient(135deg, #4285F4, #00d4a0)" }}
          >
            ⚡
          </div>
          <div>
            <h1 className="font-bold text-lg leading-none" style={{ letterSpacing: "-0.03em" }}>
              StockSort AI
            </h1>
            <p className="text-xs" style={{ color: "#888" }}>Microstock Asset Evaluator</p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          {/* Verbose toggle */}
          <button
            onClick={() => setVerbose(!verbose)}
            className="text-xs px-3 py-1.5 rounded-lg transition-all"
            style={{
              background: verbose ? "#ffffff15" : "#ffffff08",
              color: verbose ? "#ddd" : "#666",
              border: "1px solid " + (verbose ? "#ffffff22" : "#ffffff0a"),
            }}
          >
            {verbose ? "Verbose ON" : "Verbose OFF"}
          </button>

          {/* API key management */}
          <button
            onClick={() => setShowKeyMgmt(!showKeyMgmt)}
            className="text-xs px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition-all"
            style={{
              background: hasKey ? "#00d4a011" : "#ff406011",
              color: hasKey ? "#00d4a0" : "#ff4060",
              border: `1px solid ${hasKey ? "#00d4a033" : "#ff406033"}`,
            }}
          >
            <span>{hasKey ? "🔑" : "⚠️"}</span>
            API Keys
          </button>
        </div>
      </header>

      {/* API Key Management Panel */}
      {showKeyMgmt && (
        <div
          className="mx-4 mt-4 p-5 rounded-2xl"
          style={{ background: "#141825", border: "1px solid #ffffff11" }}
        >
          <h3 className="font-semibold mb-4 text-sm" style={{ color: "#aaa" }}>
            🔐 API Key Management — Keys are stored in memory only
          </h3>
          <div className="grid gap-3">
            {Object.entries(PROVIDERS).map(([key, prov]) => (
              <div key={key} className="flex items-center gap-3">
                <div
                  className="text-xs font-semibold w-24 flex-shrink-0 px-2 py-1 rounded-lg text-center"
                  style={{ background: prov.color + "22", color: prov.color }}
                >
                  {prov.label}
                </div>
                <input
                  type="password"
                  value={apiKeys[key]}
                  onChange={(e) => setApiKeys((prev) => ({ ...prev, [key]: e.target.value }))}
                  placeholder={prov.placeholder}
                  className="flex-1 px-3 py-2 rounded-lg text-sm font-mono outline-none transition-all"
                  style={{
                    background: "#0a0d16",
                    border: `1px solid ${apiKeys[key] ? "#ffffff22" : "#ffffff0a"}`,
                    color: "#ddd",
                  }}
                />
                {apiKeys[key] && (
                  <span className="text-xs" style={{ color: "#00d4a0" }}>✓</span>
                )}
              </div>
            ))}
          </div>

          {/* Model Selection */}
          <div className="mt-4 pt-4" style={{ borderTop: "1px solid #ffffff0a" }}>
            <h3 className="font-semibold mb-3 text-sm" style={{ color: "#aaa" }}>Model Selection</h3>
            <div className="flex items-center gap-3 flex-wrap">
              {/* Provider tabs */}
              <div className="flex gap-1 p-1 rounded-lg" style={{ background: "#0a0d16" }}>
                {Object.entries(PROVIDERS).map(([key, prov]) => (
                  <button
                    key={key}
                    onClick={() => { setProvider(key); setModel(prov.models[0]); setCustomModel(""); }}
                    className="text-xs px-3 py-1.5 rounded-lg font-medium transition-all"
                    style={{
                      background: provider === key ? prov.color + "33" : "transparent",
                      color: provider === key ? prov.color : "#666",
                    }}
                  >
                    {prov.label}
                  </button>
                ))}
              </div>

              {/* Model picker */}
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="px-3 py-1.5 rounded-lg text-sm outline-none"
                style={{ background: "#0a0d16", border: "1px solid #ffffff15", color: "#ddd" }}
              >
                {PROVIDERS[provider].models.map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>

              {/* Custom model */}
              <input
                value={customModel}
                onChange={(e) => setCustomModel(e.target.value)}
                placeholder="Or type custom model…"
                className="px-3 py-1.5 rounded-lg text-sm outline-none flex-1 min-w-32"
                style={{ background: "#0a0d16", border: "1px solid #ffffff0a", color: "#ddd" }}
              />
            </div>
          </div>

          {/* Settings */}
          <div className="mt-4 pt-4 flex items-center gap-6 flex-wrap" style={{ borderTop: "1px solid #ffffff0a" }}>
            <div className="flex items-center gap-2">
              <label className="text-xs" style={{ color: "#888" }}>Score Threshold:</label>
              <input
                type="number"
                min="0"
                max="100"
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-16 px-2 py-1 rounded-lg text-sm text-center outline-none font-mono"
                style={{ background: "#0a0d16", border: "1px solid #ffffff15", color: "#ddd" }}
              />
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs" style={{ color: "#888" }}>Concurrency:</label>
              <input
                type="number"
                min="1"
                max="10"
                value={concurrency}
                onChange={(e) => setConcurrency(Number(e.target.value))}
                className="w-16 px-2 py-1 rounded-lg text-sm text-center outline-none font-mono"
                style={{ background: "#0a0d16", border: "1px solid #ffffff15", color: "#ddd" }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Stats Bar */}
      {stats.total > 0 && (
        <div
          className="mx-4 mt-4 p-4 rounded-2xl"
          style={{ background: "#141825", border: "1px solid #ffffff0a" }}
        >
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-4 flex-wrap">
              <span className="text-sm font-medium">{stats.total} files</span>
              {[
                { label: "Done", val: stats.done, color: "#888" },
                { label: "Accepted", val: stats.accepted, color: "#00d4a0" },
                { label: "Rejected", val: stats.rejected, color: "#ff4060" },
                { label: "Errors", val: stats.errors, color: "#ff8c42" },
              ].map(({ label, val, color }) => (
                <span key={label} className="text-sm">
                  <span style={{ color }}>{val}</span>{" "}
                  <span style={{ color: "#555" }}>{label}</span>
                </span>
              ))}
              {stats.avgScore != null && (
                <span className="text-sm">
                  <span style={{ color: "#4285F4" }}>Avg: {stats.avgScore}</span>
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              {stats.errors > 0 && !processing && (
                <button
                  onClick={retryFailed}
                  className="text-xs px-3 py-1.5 rounded-lg transition-all"
                  style={{ background: "#ff8c4222", color: "#ff8c42", border: "1px solid #ff8c4244" }}
                >
                  ↺ Retry {stats.errors} Failed
                </button>
              )}
              <button
                onClick={clearAll}
                disabled={processing}
                className="text-xs px-3 py-1.5 rounded-lg transition-all"
                style={{ background: "#ffffff08", color: "#666" }}
              >
                Clear All
              </button>
            </div>
          </div>

          {/* Progress bar */}
          <div className="h-2 rounded-full overflow-hidden" style={{ background: "#ffffff08" }}>
            <div
              className="h-full rounded-full transition-all duration-500"
              style={{
                width: `${progressPct}%`,
                background: `linear-gradient(90deg, #4285F4 0%, #00d4a0 ${100 * (stats.accepted / Math.max(stats.done, 1))}%, #ff4060 100%)`,
              }}
            />
          </div>
          <div className="flex justify-between mt-1">
            <span className="text-xs" style={{ color: "#555" }}>{progressPct}% complete</span>
            {processing && (
              <span className="text-xs" style={{ color: "#4285F4" }}>
                Processing {stats.processing} files…
              </span>
            )}
          </div>
        </div>
      )}

      {/* Tab Bar */}
      {stats.total > 0 && (
        <div className="flex gap-1 px-4 mt-4">
          {[
            { id: "upload", label: "Upload" },
            { id: "results", label: `Results (${stats.done + stats.errors})` },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className="px-4 py-2 rounded-t-xl text-sm font-medium transition-all"
              style={{
                background: activeTab === tab.id ? "#141825" : "transparent",
                color: activeTab === tab.id ? "#fff" : "#666",
                border: activeTab === tab.id ? "1px solid #ffffff11" : "1px solid transparent",
                borderBottom: "none",
              }}
            >
              {tab.label}
            </button>
          ))}
        </div>
      )}

      <main className="px-4 pb-8" style={{ marginTop: stats.total > 0 ? 0 : "1rem" }}>
        {/* Upload Panel */}
        {(activeTab === "upload" || stats.total === 0) && (
          <div
            className="rounded-2xl overflow-hidden"
            style={{
              background: "#141825",
              border: "1px solid #ffffff11",
              borderTopLeftRadius: stats.total > 0 ? 0 : undefined,
            }}
          >
            {/* Drop zone */}
            <div
              className="m-4 rounded-xl p-12 text-center cursor-pointer transition-all"
              style={{
                border: `2px dashed ${isDragging ? "#4285F4" : "#ffffff15"}`,
                background: isDragging ? "#4285F411" : "#0a0d1688",
              }}
              onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={onDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <div className="text-5xl mb-4">{isDragging ? "📂" : "🗂️"}</div>
              <h2 className="text-xl font-semibold mb-2">
                {isDragging ? "Drop files here" : "Drag & drop your media files"}
              </h2>
              <p className="text-sm mb-4" style={{ color: "#666" }}>
                or click to browse · up to 500 files at once
              </p>
              <div className="flex flex-wrap justify-center gap-2">
                {["JPG", "PNG", "MP4", "MOV", "SVG", "EPS", "AI"].map((ext) => (
                  <span
                    key={ext}
                    className="text-xs px-2 py-1 rounded-lg font-mono"
                    style={{ background: "#ffffff0a", color: "#888" }}
                  >
                    .{ext.toLowerCase()}
                  </span>
                ))}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".jpg,.jpeg,.png,.mp4,.mov,.svg,.eps,.ai"
                className="hidden"
                onChange={(e) => addFiles(e.target.files)}
              />
            </div>

            {/* Queued files list */}
            {items.filter((i) => i.status === "pending").length > 0 && (
              <div className="px-4 pb-4">
                <p className="text-sm font-medium mb-3" style={{ color: "#888" }}>
                  Queued: {items.filter((i) => i.status === "pending").length} files
                </p>
                <div
                  className="grid gap-2 overflow-y-auto"
                  style={{ maxHeight: "300px", gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))" }}
                >
                  {items
                    .filter((i) => i.status === "pending")
                    .slice(0, 50)
                    .map((item) => (
                      <div
                        key={item.id}
                        className="flex items-center gap-2 px-3 py-2 rounded-lg"
                        style={{ background: "#0a0d16" }}
                      >
                        <span className="text-lg">
                          {getFileType(item.file.name) === "image"
                            ? "🖼️"
                            : getFileType(item.file.name) === "video"
                            ? "🎬"
                            : "🔷"}
                        </span>
                        <div className="flex-1 min-w-0">
                          <p className="text-xs truncate text-white">{item.file.name}</p>
                          <p className="text-xs" style={{ color: "#555" }}>{formatBytes(item.file.size)}</p>
                        </div>
                        <button
                          onClick={() => setItems((prev) => prev.filter((i) => i.id !== item.id))}
                          className="text-xs px-1.5 py-0.5 rounded"
                          style={{ color: "#555" }}
                        >
                          ✕
                        </button>
                      </div>
                    ))}
                  {items.filter((i) => i.status === "pending").length > 50 && (
                    <div className="flex items-center justify-center px-3 py-2 rounded-lg"
                      style={{ background: "#0a0d16", color: "#555", fontSize: "12px" }}>
                      +{items.filter((i) => i.status === "pending").length - 50} more files…
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Action buttons */}
            {stats.total > 0 && (
              <div
                className="flex items-center gap-3 px-4 py-4"
                style={{ borderTop: "1px solid #ffffff0a" }}
              >
                {!processing ? (
                  <button
                    onClick={processQueue}
                    disabled={stats.pending === 0 && !stats.errors}
                    className="flex items-center gap-2 px-6 py-3 rounded-xl font-semibold text-sm transition-all processing-pulse"
                    style={{
                      background: "linear-gradient(135deg, #4285F4, #00d4a0)",
                      color: "#fff",
                      opacity: (stats.pending === 0 && !stats.errors) ? 0.5 : 1,
                      cursor: (stats.pending === 0 && !stats.errors) ? "not-allowed" : "pointer",
                    }}
                  >
                    ⚡ Analyze {stats.pending > 0 ? stats.pending : stats.errors} Files
                  </button>
                ) : (
                  <button
                    onClick={stopProcessing}
                    className="flex items-center gap-2 px-6 py-3 rounded-xl font-semibold text-sm"
                    style={{ background: "#ff406022", color: "#ff4060", border: "1px solid #ff406044" }}
                  >
                    ⏹ Stop Processing
                  </button>
                )}

                <span className="text-xs" style={{ color: "#555" }}>
                  Using: {PROVIDERS[provider].label} · {customModel || model}
                  {hasKey ? "" : " (no API key)"}
                </span>
              </div>
            )}
          </div>
        )}

        {/* Results Panel */}
        {activeTab === "results" && stats.total > 0 && (
          <div
            className="rounded-2xl overflow-hidden"
            style={{
              background: "#141825",
              border: "1px solid #ffffff11",
              borderTopLeftRadius: 0,
            }}
          >
            {/* Result controls */}
            <div
              className="flex items-center gap-3 p-4 flex-wrap"
              style={{ borderBottom: "1px solid #ffffff0a" }}
            >
              {/* Filter */}
              <div className="flex gap-1 p-1 rounded-lg" style={{ background: "#0a0d16" }}>
                {[
                  { id: "all", label: `All (${stats.total})` },
                  { id: "accepted", label: `✓ ${stats.accepted}`, color: "#00d4a0" },
                  { id: "rejected", label: `✗ ${stats.rejected}`, color: "#ff4060" },
                  { id: "pending", label: `⏳ ${stats.pending + stats.processing}` },
                  { id: "error", label: `⚠️ ${stats.errors}`, color: "#ff8c42" },
                ].map((f) => (
                  <button
                    key={f.id}
                    onClick={() => setFilter(f.id)}
                    className="text-xs px-3 py-1.5 rounded-lg font-medium transition-all"
                    style={{
                      background: filter === f.id ? "#ffffff15" : "transparent",
                      color: filter === f.id ? (f.color || "#fff") : "#555",
                    }}
                  >
                    {f.label}
                  </button>
                ))}
              </div>

              {/* Sort */}
              <select
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value)}
                className="px-3 py-1.5 rounded-lg text-xs outline-none"
                style={{ background: "#0a0d16", border: "1px solid #ffffff0a", color: "#888" }}
              >
                <option value="order">Sort: Upload Order</option>
                <option value="score-desc">Sort: Score ↓</option>
                <option value="score-asc">Sort: Score ↑</option>
                <option value="name">Sort: Name</option>
              </select>

              <div className="ml-auto flex gap-2">
                <button
                  onClick={() => downloadZip("accepted")}
                  disabled={stats.accepted === 0}
                  className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg font-medium transition-all"
                  style={{
                    background: stats.accepted > 0 ? "#00d4a022" : "#ffffff08",
                    color: stats.accepted > 0 ? "#00d4a0" : "#444",
                    border: `1px solid ${stats.accepted > 0 ? "#00d4a044" : "#ffffff0a"}`,
                  }}
                >
                  ↓ accepted_assets.zip
                </button>
                <button
                  onClick={() => downloadZip("rejected")}
                  disabled={stats.rejected === 0}
                  className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg font-medium transition-all"
                  style={{
                    background: stats.rejected > 0 ? "#ff406022" : "#ffffff08",
                    color: stats.rejected > 0 ? "#ff4060" : "#444",
                    border: `1px solid ${stats.rejected > 0 ? "#ff406044" : "#ffffff0a"}`,
                  }}
                >
                  ↓ rejected_assets.zip
                </button>
              </div>
            </div>

            {/* File grid */}
            <div
              className="p-4 overflow-y-auto"
              style={{ maxHeight: "calc(100vh - 380px)", minHeight: "300px" }}
            >
              {displayItems.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-16" style={{ color: "#555" }}>
                  <span className="text-4xl mb-3">🔍</span>
                  <p className="text-sm">No files in this category</p>
                </div>
              ) : (
                <div
                  className="grid gap-2"
                  style={{ gridTemplateColumns: "repeat(auto-fill, minmax(320px, 1fr))" }}
                >
                  {displayItems.map((item) => (
                    <FileCard key={item.id} item={item} threshold={threshold} verbose={verbose} />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Empty state */}
        {stats.total === 0 && (
          <div className="mt-8 text-center" style={{ color: "#555" }}>
            <div className="grid grid-cols-3 gap-4 max-w-lg mx-auto mt-8">
              {[
                { icon: "🖼️", title: "Images", desc: "JPG, PNG analyzed for quality, composition & IP risks" },
                { icon: "🎬", title: "Videos", desc: "MP4, MOV checked for stability, lighting & commercial value" },
                { icon: "🔷", title: "Vectors", desc: "SVG, EPS, AI evaluated for path quality & scalability" },
              ].map((card) => (
                <div
                  key={card.title}
                  className="p-4 rounded-xl text-center"
                  style={{ background: "#141825", border: "1px solid #ffffff08" }}
                >
                  <div className="text-3xl mb-2">{card.icon}</div>
                  <p className="text-sm font-semibold text-white mb-1">{card.title}</p>
                  <p className="text-xs" style={{ color: "#555" }}>{card.desc}</p>
                </div>
              ))}
            </div>

            <div
              className="mt-6 mx-auto max-w-lg p-4 rounded-xl text-left"
              style={{ background: "#141825", border: "1px solid #ffffff08" }}
            >
              <p className="text-xs font-semibold mb-2 text-white">Quick Start Guide</p>
              {[
                "1. Click API Keys above and enter your Gemini/OpenAI/Groq key",
                "2. Select your preferred AI model",
                "3. Drag & drop up to 500 media files",
                "4. Click ⚡ Analyze to start batch processing",
                "5. Download accepted/rejected ZIP archives",
              ].map((step) => (
                <p key={step} className="text-xs mb-1" style={{ color: "#666" }}>{step}</p>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
