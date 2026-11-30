"""Web interface: pick a distribution, enter parameters, get a manim animation.

Run with:  uv run pythonproject-web   (then open http://127.0.0.1:5000)
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, render_template_string, request, send_from_directory
from manim import tempconfig

from pythonproject.distributions import DISTRIBUTIONS
from pythonproject.scenes import DistributionScene

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEDIA_DIR = PROJECT_ROOT / "media" / "web"
OUTPUT_DIR = MEDIA_DIR / "out"

app = Flask(__name__)

# manim's config is global state, so only one render may run at a time.
_render_lock = threading.Lock()


def render_scene(dist_key: str, params: dict[str, float], still: bool = False) -> str:
    """Render the scene (or reuse a cached render) and return the output filename.

    With ``still=True`` the animations are skipped and only the final frame is
    saved, as a PNG; otherwise the full animation is saved as an MP4.
    """
    digest = hashlib.sha1(
        json.dumps([dist_key, params], sort_keys=True).encode()
    ).hexdigest()[:12]
    filename = f"{dist_key}_{digest}.{'png' if still else 'mp4'}"
    target = OUTPUT_DIR / filename

    with _render_lock:
        if target.exists():
            return filename
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        config = {
            "quality": "medium_quality",
            "media_dir": str(MEDIA_DIR),
            "output_file": target.stem,
            "disable_caching": True,
            "progress_bar": "none",
            "verbosity": "WARNING",
        }
        if still:
            # Skips the animations and saves only the final frame as a PNG.
            config["save_last_frame"] = True
        with tempconfig(config):
            scene = DistributionScene(DISTRIBUTIONS[dist_key], params)
            scene.render()
            writer = scene.renderer.file_writer
            output = writer.image_file_path if still else writer.movie_file_path
            Path(output).replace(target)
    return filename


@app.get("/")
def index():
    dist_specs = {
        d.key: {
            "name": d.name,
            "params": [
                {
                    "name": p.name,
                    "label": p.label,
                    "default": p.default,
                }
                for p in d.parameters
            ],
        }
        for d in DISTRIBUTIONS.values()
    }
    return render_template_string(PAGE, dist_specs=dist_specs)


@app.post("/render")
def render():
    data = request.get_json(silent=True) or {}
    dist = DISTRIBUTIONS.get(data.get("distribution", ""))
    if dist is None:
        return jsonify(error="Unknown distribution."), 400
    try:
        params = dist.validate({k: str(v) for k, v in data.get("params", {}).items()})
    except ValueError as e:
        return jsonify(error=str(e)), 400
    still = bool(data.get("skip_animation"))
    try:
        filename = render_scene(dist.key, params, still=still)
    except Exception as e:  # surface manim/LaTeX failures to the page
        app.logger.exception("Render failed")
        return jsonify(error=f"Rendering failed: {e}"), 500
    return jsonify(url=f"/output/{filename}", kind="image" if still else "video")


@app.get("/output/<path:filename>")
def output(filename: str):
    if not (OUTPUT_DIR / filename).is_file():
        abort(404)
    return send_from_directory(OUTPUT_DIR, filename)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Distribution Visualizer</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem;
         background: #111; color: #eee; }
  h1 { font-weight: 600; }
  form { display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-end; margin-bottom: 1.5rem; }
  label { display: flex; flex-direction: column; gap: .3rem; font-size: .9rem; }
  select, input, button { font-size: 1rem; padding: .45rem .6rem; border-radius: 6px;
         border: 1px solid #555; background: #222; color: #eee; }
  button { background: #2f6fde; border-color: #2f6fde; cursor: pointer; }
  button:disabled { opacity: .6; cursor: wait; }
  #params { display: contents; }
  label.check { flex-direction: row; align-items: center; padding-bottom: .5rem; cursor: pointer; }
  label.check input { width: 1.1rem; height: 1.1rem; margin: 0; }
  #status { min-height: 1.5rem; margin-bottom: 1rem; }
  .error { color: #ff7b7b; }
  video, #image { width: 100%; border-radius: 8px; background: #000; }
</style>
</head>
<body>
<h1>Distribution Visualizer</h1>
<form id="form">
  <label>Distribution
    <select id="dist">
      {% for key, d in dist_specs.items() %}<option value="{{ key }}">{{ d.name }}</option>{% endfor %}
    </select>
  </label>
  <div id="params"></div>
  <label class="check"><input type="checkbox" id="skip"> Skip animation</label>
  <button id="go" type="submit">Render</button>
</form>
<div id="status"></div>
<video id="video" controls autoplay muted hidden></video>
<img id="image" alt="Plot of the probability density function" hidden>

<script>
const SPECS = {{ dist_specs | tojson }};
const distSel = document.getElementById("dist");
const paramsDiv = document.getElementById("params");
const statusEl = document.getElementById("status");
const video = document.getElementById("video");
const image = document.getElementById("image");
const skip = document.getElementById("skip");
const button = document.getElementById("go");

function buildParamFields() {
  paramsDiv.innerHTML = "";
  for (const p of SPECS[distSel.value].params) {
    const label = document.createElement("label");
    label.textContent = p.label;
    const input = document.createElement("input");
    input.type = "number";
    input.name = p.name;
    input.value = p.default;
    input.step = "any";
    input.required = true;
    label.appendChild(input);
    paramsDiv.appendChild(label);
  }
}
distSel.addEventListener("change", buildParamFields);
buildParamFields();

document.getElementById("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const params = {};
  for (const input of paramsDiv.querySelectorAll("input")) params[input.name] = input.value;
  button.disabled = true;
  statusEl.className = "";
  statusEl.textContent = "Rendering with manim… (this can take several seconds)";
  try {
    const res = await fetch("/render", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({distribution: distSel.value, params, skip_animation: skip.checked}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");
    if (data.kind === "image") {
      video.pause();
      video.hidden = true;
      image.src = data.url;
      image.hidden = false;
    } else {
      image.hidden = true;
      video.src = data.url;
      video.hidden = false;
    }
    statusEl.textContent = "";
  } catch (err) {
    statusEl.className = "error";
    statusEl.textContent = err.message;
  } finally {
    button.disabled = false;
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    app.run(debug=False, threaded=True)


if __name__ == "__main__":
    main()
