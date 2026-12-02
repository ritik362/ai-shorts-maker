
import { useState, useRef, useEffect } from "react";
import "./App.css";

const BACKEND_URL =
  import.meta.env.VITE_API_URL || "https://ai-shorts-maker-4jfh.onrender.com";
const ALLOWED_TYPES = ["video/mp4", "video/quicktime", "video/webm"];
const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".webm"];
const MAX_CLIENT_FILE_BYTES = 500 * 1024 * 1024; // 500 MB hard browser safety limit

function formatFileSize(bytes) {
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

function sanitizeServerErrorMessage(rawMessage, fallbackMessage) {
  if (!rawMessage || typeof rawMessage !== "string") {
    return fallbackMessage;
  }
  const trimmed = rawMessage.trim();
  if (!trimmed || trimmed.includes("Traceback (most recent call last)")) {
    return fallbackMessage;
  }
  return trimmed.slice(0, 220);
}

function App() {
  const [videoUrl, setVideoUrl] = useState("");
  const [clipCount, setClipCount] = useState(10);
  const [status, setStatus] = useState("");

  // Upload states
  const [uploadedFile, setUploadedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [uploadError, setUploadError] = useState("");
  const [isDragOver, setIsDragOver] = useState(false);

  const fileInputRef = useRef(null);
  const pollTimerRef = useRef(null);
  const xhrRef = useRef(null);
  const isSubmittingRef = useRef(false);
  const activeRunIdRef = useRef(0);
  const previewUrlRef = useRef(null);

  // Permission & Pipeline states
  const [hasPermission, setHasPermission] = useState(false);
  const [stage, setStage] = useState("idle"); // idle | validating | uploading | downloading | analyzing | processing | completed | error
  const [progress, setProgress] = useState(0);
  const [currentClip, setCurrentClip] = useState(0);
  const [totalClips, setTotalClips] = useState(0);
  const [generatedClips, setGeneratedClips] = useState([]);
  const [activeTaskId, setActiveTaskId] = useState(null);
  const [videoErrors, setVideoErrors] = useState({});

  // Stop polling helper
  const stopPolling = () => {
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  // Clean up polling, active upload, and object URLs on unmount
  useEffect(() => {
    return () => {
      activeRunIdRef.current += 1;
      stopPolling();
      if (xhrRef.current) {
        xhrRef.current.abort();
        xhrRef.current = null;
      }
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
    };
  }, []);

  // ── File Validation & Processing ──────────────────────────────
  const processFile = (file) => {
    if (isLoading || isSubmittingRef.current) return;
    setUploadError("");

    if (!file) return;

    // BUG-FIX 1: some OS/browsers report MOV as "" or non-standard types,
    // so always fall back to extension check as primary gate.
    const ext = file.name.includes(".")
      ? "." + file.name.split(".").pop().toLowerCase()
      : "";
    const isValidType =
      ALLOWED_EXTENSIONS.includes(ext) &&
      (!file.type || ALLOWED_TYPES.includes(file.type));

    if (!isValidType) {
      setUploadError(
        `❌ Unsupported file "${file.name}". Please upload an MP4, MOV, or WebM video.`
      );
      return;
    }

    if (file.size <= 0) {
      setUploadError(`❌ Selected file "${file.name}" is empty.`);
      return;
    }

    if (file.size > MAX_CLIENT_FILE_BYTES) {
      setUploadError(
        `❌ File "${file.name}" (${formatFileSize(file.size)}) exceeds the 500 MB maximum limit.`
      );
      return;
    }

    const hadUrl = Boolean(videoUrl.trim());
    if (hadUrl) {
      setVideoUrl("");
    }

    // Revoke previous object URL BEFORE creating a new one to prevent memory leaks.
    const nextPreview = URL.createObjectURL(file);
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
    }
    previewUrlRef.current = nextPreview;
    setPreviewUrl(nextPreview);
    setUploadedFile(file);
    setStatus(
      hadUrl
        ? `Selected "${file.name}" for upload (cleared Video URL so only one input is active).`
        : ""
    );
  };

  const handleFileChange = (e) => {
    processFile(e.target.files[0]);
    // Reset input so the same file can be re-selected after removal
    e.target.value = "";
  };

  const handleRemoveFile = () => {
    if (isLoading || isSubmittingRef.current) return;
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setPreviewUrl(null);
    setUploadedFile(null);
    setUploadError("");
    setStatus("");
  };

  const handleVideoUrlChange = (e) => {
    const nextUrl = e.target.value;
    setVideoUrl(nextUrl);
    if (nextUrl.trim() && uploadedFile) {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
      setPreviewUrl(null);
      setUploadedFile(null);
      setUploadError("");
      setStatus("Switched to Video URL input (removed uploaded video so only one input is active).");
    }
  };

  // ── Drag & Drop ───────────────────────────────────────────────
  const handleDragOver = (e) => {
    e.preventDefault();
    if (!isLoading) {
      setIsDragOver(true);
    }
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    // BUG-FIX 4: only clear drag-over when leaving the zone itself,
    // not when moving over a child element inside the zone.
    if (!e.currentTarget.contains(e.relatedTarget)) {
      setIsDragOver(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (isLoading || isSubmittingRef.current) return;
    const file = e.dataTransfer.files[0];
    processFile(file);
  };

  // ── Generate — Unified Pipeline (YouTube URL OR Direct Upload) ──
  const [isLoading, setIsLoading] = useState(false);

  const uploadVideoWithProgress = (file, runId) => {
    return new Promise((resolve, reject) => {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("confirmed_permission", "true");

      const xhr = new XMLHttpRequest();
      xhrRef.current = xhr;
      xhr.open("POST", `${BACKEND_URL}/upload`);

      xhr.upload.onprogress = (event) => {
        if (runId !== activeRunIdRef.current) return;
        if (event.lengthComputable && event.total > 0) {
          const pct = Math.min(99, Math.round((event.loaded / event.total) * 100));
          setProgress(pct);
          setStatus(`Uploading video... (${pct}%)`);
        } else {
          setStatus("Uploading video...");
        }
      };

      xhr.upload.onload = () => {
        if (runId !== activeRunIdRef.current) return;
        setStage("validating");
        setProgress(100);
        setStatus("Validating video...");
      };

      xhr.onload = () => {
        if (xhrRef.current === xhr) {
          xhrRef.current = null;
        }
        let payload = {};
        try {
          payload = xhr.responseText ? JSON.parse(xhr.responseText) : {};
        } catch {
          payload = {};
        }

        if (xhr.status >= 200 && xhr.status < 300 && payload.status === "success" && payload.filename) {
          resolve(payload);
          return;
        }

        let fallbackErr = "Video upload failed.";
        if (xhr.status === 403) {
          fallbackErr = "Permission confirmation is required before uploading.";
        } else if (xhr.status === 413) {
          fallbackErr = "Uploaded video exceeds the server file size limit.";
        } else if (xhr.status === 422) {
          fallbackErr = "Uploaded file is invalid, corrupted, or shorter than 20 seconds.";
        } else if (xhr.status >= 500) {
          fallbackErr = "Server error while processing the uploaded video. Please try again.";
        }

        const msg = sanitizeServerErrorMessage(payload.detail || payload.reason, fallbackErr);
        reject(new Error(msg));
      };

      xhr.onerror = () => {
        if (xhrRef.current === xhr) {
          xhrRef.current = null;
        }
        reject(new Error("Cannot connect to backend during upload. Please ensure the backend server is reachable."));
      };

      xhr.onabort = () => {
        if (xhrRef.current === xhr) {
          xhrRef.current = null;
        }
        reject(new Error("Upload was cancelled."));
      };

      xhr.send(formData);
    });
  };

  const startPolling = (taskId, runId) => {
    stopPolling();
    setActiveTaskId(taskId);

    pollTimerRef.current = setInterval(async () => {
      if (runId !== activeRunIdRef.current) {
        stopPolling();
        return;
      }

      try {
        const res = await fetch(`${BACKEND_URL}/process-status/${taskId}`);
        if (!res.ok) {
          throw new Error(`Failed to fetch status (HTTP ${res.status})`);
        }
        const data = await res.json();
        if (runId !== activeRunIdRef.current) {
          stopPolling();
          return;
        }

        setProgress(data.progress || 0);
        setCurrentClip(data.current_clip || 0);
        setTotalClips(data.total_clips || 0);

        if (data.status === "completed") {
          stopPolling();
          isSubmittingRef.current = false;
          setIsLoading(false);
          setStage("completed");
          setGeneratedClips(data.clips || []);
          setStatus(`🎉 Completed! All ${data.clips.length} Shorts generated successfully.`);
        } else if (data.status === "failed") {
          stopPolling();
          isSubmittingRef.current = false;
          setIsLoading(false);
          setStage("error");
          setGeneratedClips(data.clips || []); // preserve any partial clips
          setStatus(
            `❌ Processing failed: ${sanitizeServerErrorMessage(data.error, "Unknown error")}`
          );
        } else if (data.status === "analyzing_highlights") {
          setStage("analyzing");
          setStatus("Detecting highlights...");
        } else if (data.status === "processing") {
          setStage("processing");
          setStatus(
            `Generating Shorts... (Clip ${data.current_clip} of ${data.total_clips}, ${data.progress}% complete)`
          );
        } else if (data.status === "queued") {
          setStage("processing");
          setStatus("Preparing AI processing... (queued for worker)");
        }
      } catch (err) {
        if (runId !== activeRunIdRef.current) {
          stopPolling();
          return;
        }
        stopPolling();
        isSubmittingRef.current = false;
        setIsLoading(false);
        setStage("error");
        setStatus(`❌ Error checking task status: ${err.message}`);
      }
    }, 2500);
  };

  const handleGenerate = async () => {
    if (isLoading || isSubmittingRef.current) {
      return;
    }

    const trimmedUrl = videoUrl.trim();
    const isUploadMode = Boolean(uploadedFile);

    if (!isUploadMode && !trimmedUrl) {
      setStatus("Please paste a YouTube link or upload a video file first.");
      return;
    }

    if (!hasPermission) {
      setStatus("⚠️ Please confirm that you own or have permission to process this video.");
      return;
    }

    // Lock synchronously to prevent duplicate submissions from rapid double-clicks
    isSubmittingRef.current = true;
    const runId = ++activeRunIdRef.current;

    // Reset pipeline state
    stopPolling();
    if (xhrRef.current) {
      xhrRef.current.abort();
      xhrRef.current = null;
    }
    setIsLoading(true);
    setProgress(0);
    setCurrentClip(0);
    setTotalClips(clipCount);
    setGeneratedClips([]);
    setActiveTaskId(null);
    setVideoErrors({});
    setUploadError("");

    try {
      let acquiredFilename = null;

      if (isUploadMode) {
        // ── Path A: Direct Video File Upload (POST /upload) ─────
        setStage("uploading");
        setStatus("Preparing upload...");
        const uploadData = await uploadVideoWithProgress(uploadedFile, runId);
        if (runId !== activeRunIdRef.current) return;
        acquiredFilename = uploadData.filename;
      } else {
        // ── Path B: YouTube URL Input (/validate-url -> /download)
        setStage("validating");
        setStatus("Validating video URL...");

        const valRes = await fetch(`${BACKEND_URL}/validate-url`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url: trimmedUrl }),
        });
        const valData = await valRes.json();
        if (runId !== activeRunIdRef.current) return;

        if (!valRes.ok || !valData.valid) {
          throw new Error(
            sanitizeServerErrorMessage(valData.reason || valData.detail, "Invalid video URL.")
          );
        }
        if (valData.platform !== "youtube") {
          throw new Error("Only YouTube video processing is supported currently.");
        }

        setStage("downloading");
        setStatus("Downloading video from YouTube... (this may take a few moments)");

        const dlRes = await fetch(`${BACKEND_URL}/download`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: valData.url,
            confirmed_permission: true,
          }),
        });
        const dlData = await dlRes.json();
        if (runId !== activeRunIdRef.current) return;

        if (!dlRes.ok || dlData.status !== "success") {
          throw new Error(
            sanitizeServerErrorMessage(dlData.reason || dlData.detail, "Download failed.")
          );
        }

        acquiredFilename = dlData.filename;
      }

      // ── Shared Stage 3: Inspect Video Info (/video-info) ────
      setStage("analyzing");
      setProgress(0);
      setStatus("Preparing AI processing...");

      const infoRes = await fetch(
        `${BACKEND_URL}/video-info/${encodeURIComponent(acquiredFilename)}`
      );
      const infoData = await infoRes.json();
      if (runId !== activeRunIdRef.current) return;

      if (!infoRes.ok || !infoData.is_supported) {
        throw new Error(
          sanitizeServerErrorMessage(
            infoData.message || infoData.detail,
            "Video is not supported for Shorts clipping."
          )
        );
      }

      // Clamp requested clip count to maximum non-overlapping clips
      let targetClipCount = clipCount;
      if (infoData.max_clip_count < clipCount) {
        targetClipCount = infoData.max_clip_count;
        setStatus(
          `Video duration is ${infoData.duration_formatted}. Automatically clamped to ${targetClipCount} non-overlapping clips.`
        );
      }
      setTotalClips(targetClipCount);

      // ── Shared Stage 4: Queue Background AI Processing ──────
      setStage("processing");
      setStatus("Detecting highlights...");

      const procRes = await fetch(`${BACKEND_URL}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: acquiredFilename,
          clip_count: targetClipCount,
          clip_duration: 25,
          detection_mode: "ai",
        }),
      });
      const procData = await procRes.json();
      if (runId !== activeRunIdRef.current) return;

      if (!procRes.ok) {
        throw new Error(
          sanitizeServerErrorMessage(procData.detail, "Failed to start background clipping job.")
        );
      }

      // ── Shared Stage 5: Poll Processing Status ──────────────
      startPolling(procData.task_id, runId);
    } catch (err) {
      if (runId !== activeRunIdRef.current) return;
      stopPolling();
      isSubmittingRef.current = false;
      setIsLoading(false);
      setStage("error");
      if (err instanceof TypeError && err.message.includes("fetch")) {
        setStatus("❌ Cannot connect to backend. Please ensure FastAPI is running on port 8000.");
      } else {
        setStatus(
          `❌ ${sanitizeServerErrorMessage(err.message, "An unexpected error occurred.")}`
        );
      }
    }
  };

  return (
    <div className="app">
      <header className="navbar">
        <div className="logo">Clip<span>AI</span></div>
        <div className="nav-label">AI VIDEO STUDIO</div>
      </header>

      <main className="container">
        <section className="hero">
          <div className="tag">✦ YOUR PERSONAL AI VIDEO EDITOR</div>
          <h1>
            Turn Long Videos Into
            <span> Viral Shorts.</span>
          </h1>
          <p>
            Paste your YouTube or Instagram video link, or upload a video file.
            Create short videos with automatic captions.
          </p>
        </section>

        <section className="generator">
          <h2>Start Creating Shorts</h2>
          <p className="subtext">
            Add your video link or upload a local file below.
          </p>

          {/* ── Video URL ── */}
          <label>VIDEO URL</label>
          <input
            type="url"
            placeholder="Paste YouTube or Instagram link..."
            value={videoUrl}
            onChange={handleVideoUrlChange}
            disabled={isLoading}
          />

          {/* ── Divider ── */}
          <div className="or-divider">
            <span>OR</span>
          </div>

          {/* ── Upload Area ── */}
          <label>UPLOAD VIDEO FILE</label>

          {!uploadedFile ? (
            <div
              className={`upload-zone ${isDragOver ? "drag-over" : ""}`}
              onClick={() => !isLoading && fileInputRef.current.click()}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => e.key === "Enter" && !isLoading && fileInputRef.current.click()}
              aria-label="Upload video file"
            >
              <div className="upload-icon">🎬</div>
              <p className="upload-title">Drag &amp; drop your video here</p>
              <p className="upload-sub">or click to browse files</p>
              <div className="upload-formats">MP4 &nbsp;·&nbsp; MOV &nbsp;·&nbsp; WebM</div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".mp4,.mov,.webm,video/mp4,video/quicktime,video/webm"
                onChange={handleFileChange}
                disabled={isLoading}
                style={{ display: "none" }}
              />
            </div>
          ) : (
            <div className="upload-preview">
              {/* Video Player */}
              <video
                className="video-preview"
                src={previewUrl}
                controls
                preload="metadata"
              />

              {/* File Info + Remove */}
              <div className="file-info">
                <div className="file-details">
                  <span className="file-icon">🎥</span>
                  <div>
                    <p className="file-name">{uploadedFile.name}</p>
                    <p className="file-size">{formatFileSize(uploadedFile.size)}</p>
                  </div>
                </div>
                <button className="remove-btn" onClick={handleRemoveFile} disabled={isLoading}>
                  ✕ Remove
                </button>
              </div>
            </div>
          )}

          {/* Upload Error */}
          {uploadError && (
            <div className="upload-error">{uploadError}</div>
          )}

          {/* ── Settings ── */}
          <div className="settings">
            <div>
              <label>NUMBER OF SHORTS</label>
              <select
                value={clipCount}
                onChange={(e) => setClipCount(Number(e.target.value))}
                disabled={isLoading}
              >
                <option value={3}>3 Shorts</option>
                <option value={5}>5 Shorts</option>
                <option value={8}>8 Shorts</option>
                <option value={10}>10 Shorts</option>
                <option value={15}>15 Shorts</option>
                <option value={20}>20 Shorts</option>
                <option value={30}>30 Shorts</option>
              </select>
            </div>

            <div>
              <label>CLIP DURATION</label>
              <select defaultValue="20-30" disabled={isLoading}>
                <option value="20-30">20–30 Seconds</option>
              </select>
            </div>
          </div>

          {/* ── Required Permission Checkbox ── */}
          <div className="permission-box">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={hasPermission}
                onChange={(e) => setHasPermission(e.target.checked)}
                disabled={isLoading}
              />
              <span>
                I confirm that I own this video or have permission to download and process it.
              </span>
            </label>
          </div>

          <button
            className={`generate-btn ${isLoading ? "loading" : ""}`}
            onClick={handleGenerate}
            disabled={isLoading || !hasPermission}
          >
            {stage === "uploading"
              ? `⏳ Uploading Video (${progress}%)...`
              : stage === "validating"
              ? "⏳ Validating Video..."
              : stage === "downloading"
              ? "⏳ Downloading Video..."
              : stage === "analyzing"
              ? "⏳ Detecting Highlights..."
              : stage === "processing"
              ? `⏳ Generating Shorts (${progress}%)...`
              : "✨ Generate Shorts"}
          </button>

          {/* ── Live Progress Tracking ── */}
          {isLoading && (
            <div className="progress-card">
              <div className="progress-header">
                <span className="progress-title">
                  {stage === "uploading"
                    ? "📤 Uploading Video..."
                    : stage === "validating"
                    ? "🛡️ Validating Video..."
                    : stage === "downloading"
                    ? "📥 Downloading Video from YouTube..."
                    : stage === "analyzing"
                    ? "🧠 Detecting Highlights & Preparing AI..."
                    : `🎬 Generating Shorts (${currentClip} of ${totalClips})`}
                </span>
                <span className="progress-percent">{progress}%</span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width:
                      stage === "uploading"
                        ? `${progress}%`
                        : stage === "validating"
                        ? "20%"
                        : stage === "downloading"
                        ? "15%"
                        : stage === "analyzing"
                        ? "30%"
                        : `${progress}%`,
                  }}
                />
              </div>
              {activeTaskId && (
                <div className="task-id-tag">Task ID: {activeTaskId}</div>
              )}
            </div>
          )}

          {status && (
            <div
              className={`status ${
                status.startsWith("✅") || status.startsWith("🎉")
                  ? "success"
                  : status.startsWith("❌") || status.startsWith("⚠️")
                  ? "error"
                  : ""
              }`}
            >
              {status}
            </div>
          )}
        </section>

        {/* ── Generated Shorts Showcase ── */}
        {generatedClips.length > 0 && (
          <section className="shorts-showcase">
            <div className="shorts-header">
              <h2>🎉 Your Shorts Are Ready!</h2>
              <p className="subtext">
                {generatedClips.length} vertical 9:16 clips created. Preview or download below.
              </p>
            </div>
            <div className="shorts-grid">
              {generatedClips.map((clip, idx) => {
                const encodedFilename = encodeURIComponent(clip.filename);
                const clipUrl = `${BACKEND_URL}/clips/${encodedFilename}`;
                const downloadUrl = `${BACKEND_URL}/clips/${encodedFilename}?download=true`;
                const hasError = videoErrors[clip.filename];

                return (
                  <div key={clip.filename || idx} className="short-card">
                    {hasError ? (
                      <div className="video-error-placeholder">
                        <span className="error-icon">⚠️</span>
                        <p className="error-title">Preview Unavailable</p>
                        <p className="error-desc">
                          Could not stream video preview inline. You can still download the clip below.
                        </p>
                      </div>
                    ) : (
                      <video
                        className="short-video"
                        src={clipUrl}
                        controls
                        playsInline
                        preload="metadata"
                        onError={() =>
                          setVideoErrors((prev) => ({ ...prev, [clip.filename]: true }))
                        }
                      />
                    )}
                    <div className="short-meta">
                      <p className="short-title">Short #{idx + 1}</p>
                      <p className="short-details">
                        {clip.duration}s · {formatFileSize(clip.file_size)}
                      </p>
                    </div>
                    <a
                      href={downloadUrl}
                      download={clip.filename}
                      className="download-clip-btn"
                    >
                      ⬇️ Download Short
                    </a>
                  </div>
                );
              })}
            </div>
          </section>
        )}

        <section className="features">
          <div className="feature-card">
            <span>✦</span>
            <h3>AI Highlights</h3>
            <p>Find interesting moments from long videos.</p>
          </div>

          <div className="feature-card">
            <span>▤</span>
            <h3>Auto Captions</h3>
            <p>Generate subtitles for your short videos.</p>
          </div>

          <div className="feature-card">
            <span>▶</span>
            <h3>Ready to Download</h3>
            <p>Export your clips in vertical MP4 format.</p>
          </div>
        </section>

        <footer>
          ClipAI Studio · Your videos, your creativity.
        </footer>
      </main>
    </div>
  );
}

export default App;
