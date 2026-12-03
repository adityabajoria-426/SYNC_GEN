import { useState } from "react";
import { ImageIcon, LoaderCircle, Sparkles, X } from "lucide-react";

const cifarClasses = [
  "airplane", "automobile", "bird", "cat", "deer",
  "dog", "frog", "horse", "ship", "truck",
];
const xrayClasses = ["NORMAL", "PNEUMONIA"];

type GeneratedImage = {
  mode: "cifar" | "xray";
  class_name: string;
  image_data_url: string;
  denoised?: boolean;
};

const apiBaseUrl = import.meta.env.DEV ? "http://127.0.0.1:8000" : "";

export function App() {
  const [mode, setMode] = useState<"cifar" | "xray">("cifar");
  const [selectedCifar, setSelectedCifar] = useState("truck");
  const [selectedXray, setSelectedXray] = useState("PNEUMONIA");
  const [denoise, setDenoise] = useState(true);
  const [image, setImage] = useState<GeneratedImage | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function generateCifar() {
    setLoading(true); setError("");
    try {
      const response = await fetch(`${apiBaseUrl}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ class_name: selectedCifar }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Generator failed.");
      setImage({ mode: "cifar", class_name: result.class_name, image_data_url: result.image_data_url });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to reach the API.");
    } finally { setLoading(false); }
  }

  async function generateXray() {
    setLoading(true); setError("");
    try {
      const response = await fetch(`${apiBaseUrl}/api/xray/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ class_name: selectedXray, denoise }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "X-ray generator failed.");
      setImage({
        mode: "xray",
        class_name: result.class_name,
        image_data_url: result.image_data_url,
        denoised: result.denoised,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to reach the API.");
    } finally { setLoading(false); }
  }

  const generate = mode === "cifar" ? generateCifar : generateXray;

  return (
    <main className="generator-page">
      <header className="generator-header">
        <div className="brand">
          <div className="brand-mark">SI</div>
          <span>Synthetic Image Lab</span>
        </div>
        <span className="model-pill">
          {mode === "cifar" ? "CVAE · CIFAR-10" : "CVAE + U-Net denoiser · Chest X-ray"}
        </span>
      </header>

      <section className="generator-stage" aria-labelledby="page-title">
        <div className="stage-copy">
          <p className="eyebrow">Class-conditioned image generation</p>
          <h1 id="page-title">
            {mode === "cifar" ? "Generate a synthetic image" : "Generate a synthetic chest X-ray"}
          </h1>
          <p>
            {mode === "cifar"
              ? "Pick a class. The model samples a new 32x32 image from its learned latent space."
              : "Pick a condition. The model samples a 128x128 X-ray; the denoiser optionally sharpens it. Research prototype, not for clinical use."}
          </p>

          <div className="mode-switch" role="tablist" aria-label="Model mode">
            <button
              role="tab"
              aria-selected={mode === "cifar"}
              className={mode === "cifar" ? "mode-tab active" : "mode-tab"}
              onClick={() => { setMode("cifar"); setImage(null); setError(""); }}
            >
              CIFAR-10
            </button>
            <button
              role="tab"
              aria-selected={mode === "xray"}
              className={mode === "xray" ? "mode-tab active" : "mode-tab"}
              onClick={() => { setMode("xray"); setImage(null); setError(""); }}
            >
              Chest X-ray
            </button>
          </div>
        </div>

        <div className="generator-control" aria-label="Image generation controls">
          <label htmlFor="class-select">
            {mode === "cifar" ? "Object class" : "Condition"}
          </label>
          <div className="control-row">
            {mode === "cifar" ? (
              <select
                id="class-select"
                value={selectedCifar}
                onChange={(e) => setSelectedCifar(e.target.value)}
                disabled={loading}
              >
                {cifarClasses.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            ) : (
              <select
                id="class-select"
                value={selectedXray}
                onChange={(e) => setSelectedXray(e.target.value)}
                disabled={loading}
              >
                {xrayClasses.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            )}
            <button className="generate-button" onClick={generate} disabled={loading}>
              {loading ? <LoaderCircle className="spin" size={19} /> : <Sparkles size={19} />}
              {loading ? "Generating" : "Generate"}
            </button>
          </div>
          {mode === "xray" && (
            <label className="denoise-toggle">
              <input
                type="checkbox"
                checked={denoise}
                onChange={(e) => setDenoise(e.target.checked)}
                disabled={loading}
              />
              Apply U-Net denoiser to the sample
            </label>
          )}
          {error && <p className="error-message" role="alert">{error}</p>}
        </div>
      </section>

      <section className="model-strip" aria-label="Model summary">
        {mode === "cifar" ? (
          <>
            <div><strong>Model</strong><span>Conditional VAE</span></div>
            <div><strong>Input</strong><span>32 x 32 RGB + class label</span></div>
            <div><strong>Latent</strong><span>128-D Gaussian</span></div>
          </>
        ) : (
          <>
            <div><strong>Generator</strong><span>Conditional VAE (128 x 128 grayscale)</span></div>
            <div><strong>Denoiser</strong><span>3-stage U-Net, self-supervised</span></div>
            <div><strong>Data</strong><span>Kaggle chest X-ray pneumonia</span></div>
          </>
        )}
      </section>

      {image && (
        <div className="modal-backdrop" role="presentation" onMouseDown={() => setImage(null)}>
          <section
            className="image-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="generated-title"
            onMouseDown={(e) => e.stopPropagation()}
          >
            <button className="close-button" onClick={() => setImage(null)} aria-label="Close generated image">
              <X size={20} />
            </button>
            <p className="eyebrow">Fresh sample</p>
            <h2 id="generated-title">
              Generated {image.class_name}
              {image.mode === "xray" && image.denoised ? " (denoised)" : ""}
            </h2>
            <div className="image-frame">
              <img src={image.image_data_url} alt={`Synthetic ${image.class_name} generated by the model`} />
            </div>
            <p className="modal-note">
              {image.mode === "cifar"
                ? "32 x 32 sample, enlarged for inspection."
                : "128 x 128 synthetic X-ray. Research prototype, not for clinical use."}
            </p>
            <button className="generate-again" onClick={generate} disabled={loading}>
              <ImageIcon size={18} /> Generate another
            </button>
          </section>
        </div>
      )}
    </main>
  );
}
