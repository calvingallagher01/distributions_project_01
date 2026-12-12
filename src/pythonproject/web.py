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

from pythonproject.compound import build_items, format_expression, parse_expression
from pythonproject.distributions import DISTRIBUTIONS
from pythonproject.scenes import CURVE_COLORS, DistributionScene

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEDIA_DIR = PROJECT_ROOT / "media" / "web"
OUTPUT_DIR = MEDIA_DIR / "out"

app = Flask(__name__)

# manim's config is global state, so only one render may run at a time.
_render_lock = threading.Lock()


def render_scene(entries: list[dict], still: bool = False) -> str:
    """Render the scene (or reuse a cached render) and return the output filename.

    ``entries`` are validated entries for ``compound.build_items``, plotted
    together on one set of axes.

    With ``still=True`` the animations are skipped and only the final frame is
    saved, as a PNG; otherwise the full animation is saved as an MP4.
    """
    digest = hashlib.sha1(json.dumps(entries, sort_keys=True).encode()).hexdigest()[:12]
    stem = "-".join(e.get("distribution", "compound") for e in entries)
    filename = f"{stem}_{digest}.{'png' if still else 'mp4'}"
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
            scene = DistributionScene(build_items(entries))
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
    return render_template_string(PAGE, dist_specs=dist_specs, max_dists=len(CURVE_COLORS))


@app.post("/render")
def render():
    data = request.get_json(silent=True) or {}
    requested = data.get("distributions")
    if not isinstance(requested, list) or not 1 <= len(requested) <= len(CURVE_COLORS):
        return jsonify(error=f"Choose between 1 and {len(CURVE_COLORS)} distributions."), 400
    entries = []
    for i, entry in enumerate(requested, start=1):
        entry = entry if isinstance(entry, dict) else {}
        prefix = f"Distribution {i}: " if len(requested) > 1 else ""
        if "compound" in entry:
            try:
                terms = parse_expression(str(entry["compound"]))
            except ValueError as e:
                return jsonify(error=f"{prefix}{e}"), 400
            entries.append({"compound": format_expression(terms)})
            continue
        dist = DISTRIBUTIONS.get(entry.get("distribution", ""))
        if dist is None:
            return jsonify(error=f"{prefix}Unknown distribution."), 400
        raw = entry.get("params")
        raw = raw if isinstance(raw, dict) else {}
        try:
            params = dist.validate({k: str(v) for k, v in raw.items()})
        except ValueError as e:
            return jsonify(error=f"{prefix}{e}"), 400
        entries.append({"distribution": dist.key, "params": params})
    if all("compound" in e for e in entries):
        return jsonify(error="Add an ordinary distribution for the compound one to use."), 400
    # Check the compound expressions (e.g. that Y exists) before rendering.
    for i, e in enumerate(entries, start=1):
        if "compound" in e:
            try:
                build_items([*(b for b in entries if "compound" not in b), e])
            except ValueError as err:
                return jsonify(error=f"Distribution {i}: {err}"), 400
    still = bool(data.get("skip_animation"))
    try:
        filename = render_scene(entries, still=still)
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
  form { margin-bottom: 1.5rem; }
  .row { display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-end; margin-bottom: 1rem; }
  .dist-row { padding-left: .8rem; border-left: 4px solid var(--color); }
  label { display: flex; flex-direction: column; gap: .3rem; font-size: .9rem; }
  select, input, button { font-size: 1rem; padding: .45rem .6rem; border-radius: 6px;
         border: 1px solid #555; background: #222; color: #eee; }
  button { cursor: pointer; }
  button.primary { background: #2f6fde; border-color: #2f6fde; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  button.primary:disabled { cursor: wait; }
  .params { display: contents; }
  .remove { margin-left: auto; }
  label.check { flex-direction: row; align-items: center; padding-bottom: .5rem; cursor: pointer; }
  label.check input { width: 1.1rem; height: 1.1rem; margin: 0; }
  .var { align-self: center; min-width: 1.2rem; font: italic 600 1.3rem Georgia, serif; color: var(--color); }
  label.expr { flex: 1; min-width: 16rem; }
  .hint { font-size: .8rem; color: #999; }
  #status { min-height: 1.5rem; margin-bottom: 1rem; }
  .error { color: #ff7b7b; }
  video, #image { width: 100%; border-radius: 8px; background: #000; }
</style>
</head>
<body>
<h1>Distribution Visualizer</h1>
<form id="form">
  <div id="dists"></div>
  <div class="row">
    <button id="add" type="button">+ Add distribution</button>
    <button id="add-compound" type="button">+ Add compound distribution</button>
    <label class="check"><input type="checkbox" id="skip"> Skip animation</label>
    <button id="go" class="primary" type="submit">Render</button>
  </div>
</form>
<div id="status"></div>
<video id="video" controls autoplay muted hidden></video>
<img id="image" alt="Plot of the probability density functions" hidden>

<template id="dist-row">
  <div class="row dist-row">
    <span class="var"></span>
    <label>Distribution
      <select class="dist">
        {% for key, d in dist_specs.items() %}<option value="{{ key }}">{{ d.name }}</option>{% endfor %}
      </select>
    </label>
    <div class="params"></div>
    <button class="remove" type="button" title="Remove this distribution">Remove</button>
  </div>
</template>

<template id="compound-row">
  <div class="row dist-row compound">
    <label class="expr">Compound distribution
      <input class="expression" type="text" placeholder="e.g. 2X^2 + 0.5*Y" required
             spellcheck="false" autocomplete="off">
      <span class="hint">A sum of terms kX^n or k*Y^n (k real, n a positive integer).
        Each term is an independent copy.</span>
    </label>
    <button class="remove" type="button" title="Remove this distribution">Remove</button>
  </div>
</template>

<script>
const SPECS = {{ dist_specs | tojson }};
const MAX_DISTS = {{ max_dists }};
// Match the curve colours used by manim (RED, GREEN, BLUE), in order.
const COLORS = ["#FC6255", "#83C167", "#58C4DD"];
const distsDiv = document.getElementById("dists");
const rowTemplate = document.getElementById("dist-row");
const compoundTemplate = document.getElementById("compound-row");
const addButton = document.getElementById("add");
const addCompoundButton = document.getElementById("add-compound");
const statusEl = document.getElementById("status");
const video = document.getElementById("video");
const image = document.getElementById("image");
const skip = document.getElementById("skip");
const button = document.getElementById("go");

function buildParamFields(row) {
  const paramsDiv = row.querySelector(".params");
  paramsDiv.innerHTML = "";
  for (const p of SPECS[row.querySelector(".dist").value].params) {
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

// Recolour rows by position, name the ordinary distributions X and Y, and
// enable/disable the add and remove buttons. The last ordinary distribution
// can't be removed, since compound distributions are built from them.
function refreshRows() {
  const rows = [...distsDiv.children];
  const bases = rows.filter((row) => !row.classList.contains("compound"));
  rows.forEach((row, i) => row.style.setProperty("--color", COLORS[i]));
  bases.forEach((row, i) => (row.querySelector(".var").textContent = ["X", "Y"][i] || ""));
  for (const row of rows) {
    const isBase = !row.classList.contains("compound");
    row.querySelector(".remove").disabled = rows.length === 1 || (isBase && bases.length === 1);
  }
  addButton.disabled = rows.length >= MAX_DISTS;
  addCompoundButton.disabled = rows.length >= MAX_DISTS || bases.length === 0;
}

function appendRow(row) {
  if (distsDiv.children.length >= MAX_DISTS) return;
  row.querySelector(".remove").addEventListener("click", () => {
    row.remove();
    refreshRows();
  });
  distsDiv.appendChild(row);
  refreshRows();
}

function addRow() {
  const row = rowTemplate.content.firstElementChild.cloneNode(true);
  row.querySelector(".dist").addEventListener("change", () => buildParamFields(row));
  buildParamFields(row);
  appendRow(row);
}

function addCompoundRow() {
  const row = compoundTemplate.content.firstElementChild.cloneNode(true);
  appendRow(row);
  row.querySelector(".expression").focus();
}
addButton.addEventListener("click", addRow);
addCompoundButton.addEventListener("click", addCompoundRow);
addRow();

document.getElementById("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const distributions = [...distsDiv.children].map((row) => {
    if (row.classList.contains("compound")) return {compound: row.querySelector(".expression").value};
    const params = {};
    for (const input of row.querySelectorAll(".params input")) params[input.name] = input.value;
    return {distribution: row.querySelector(".dist").value, params};
  });
  button.disabled = true;
  statusEl.className = "";
  statusEl.textContent = "Rendering with manim… (this can take several seconds)";
  try {
    const res = await fetch("/render", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({distributions, skip_animation: skip.checked}),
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
