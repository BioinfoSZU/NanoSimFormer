#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np
from flask import Flask, Response, request

INT_TO_BASE = {0: "pad", 1: "A", 2: "C", 3: "G", 4: "T"}
BASE_COLORS = {
    "A": "#22c55e",  # green
    "C": "#3b82f6",  # blue
    "G": "#f59e0b",  # amber
    "T": "#ef4444",  # red
    "pad": "#6b7280",
}


app = Flask(__name__)

dataset = {}


def load_dataset(data_dir: str) -> dict:
    """Load the four .npy files into memory."""
    paths = {
        "signal": os.path.join(data_dir, "signal.npy"),
        "sequence": os.path.join(data_dir, "sequence.npy"),
        "sequence_length": os.path.join(data_dir, "sequence_length.npy"),
        "dwells": os.path.join(data_dir, "dwells.npy"),
    }
    for name, p in paths.items():
        if not os.path.exists(p):
            print(f"ERROR: missing {p}")
            sys.exit(1)

    data = {k: np.load(v, mmap_mode='r') for k, v in paths.items()}
    print(f"Loaded dataset from {data_dir}")
    print(f"  signal          : {data['signal'].shape}")
    print(f"  sequence        : {data['sequence'].shape}")
    print(f"  sequence_length : {data['sequence_length'].shape}")
    print(f"  dwells          : {data['dwells'].shape}")
    return data


@app.route("/api/chunk/<int:idx>")
def api_chunk(idx):
    n = len(dataset["signal"])
    idx = max(0, min(idx, n - 1))

    sig = dataset["signal"][idx].tolist()
    seq_len = int(dataset["sequence_length"][idx])
    seq_ints = dataset["sequence"][idx][:seq_len].tolist()
    dw = dataset["dwells"][idx][:seq_len].tolist()

    bases = [INT_TO_BASE.get(s, "?") for s in seq_ints]
    colors = [BASE_COLORS.get(b, "#6b7280") for b in bases]

    # Compute dwell boundaries (cumulative sum) and per-base mean signal
    boundaries = []
    base_means = []
    pos = 0
    for i, d in enumerate(dw):
        end = pos + d
        seg = sig[pos:end] if end <= len(sig) else sig[pos:]
        mean_val = float(np.mean(seg)) if len(seg) > 0 else 0.0
        boundaries.append({"start": pos, "end": end, "base": bases[i],
                           "color": colors[i], "mean": mean_val})
        base_means.append(mean_val)
        pos = end

    payload = {
        "idx": idx,
        "total": n,
        "signal_len": len(sig),
        "seq_len": seq_len,
        "signal": sig,
        "bases": bases,
        "dwells": dw,
        "boundaries": boundaries,
    }
    return Response(json.dumps(payload), mimetype="application/json")


@app.route("/api/random")
def api_random():
    n = len(dataset["signal"])
    idx = int(np.random.randint(0, n))
    return api_chunk(idx)


@app.route("/")
def index():
    n = len(dataset["signal"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NanoSimFormer Dataset Visualizer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
  :root {{
    --bg: #0f172a; --surface: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #6366f1;
    --accent-hover: #818cf8;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{
    font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text);
    min-height: 100vh;
  }}
  .header {{
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #1e293b 100%);
    padding: 20px 32px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
  }}
  .header h1 {{
    font-size: 1.4rem; font-weight: 700;
    background: linear-gradient(90deg, #a5b4fc, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .header .badge {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;
    background: rgba(99,102,241,0.2); border: 1px solid var(--accent);
    padding: 4px 12px; border-radius: 20px; color: var(--accent-hover);
  }}
  .controls {{
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 16px 32px; display: flex; align-items: center; gap: 12px;
    flex-wrap: wrap;
  }}
  .controls label {{ font-size: 0.85rem; color: var(--muted); font-weight: 500; }}
  .controls input[type=number] {{
    font-family: 'JetBrains Mono', monospace; width: 100px;
    background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
    color: var(--text); padding: 6px 10px; font-size: 0.9rem;
    outline: none; transition: border-color 0.2s;
  }}
  .controls input[type=number]:focus {{ border-color: var(--accent); }}
  .btn {{
    font-family: 'Inter', sans-serif; font-size: 0.85rem; font-weight: 500;
    padding: 7px 16px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--surface); color: var(--text); cursor: pointer;
    transition: all 0.15s;
  }}
  .btn:hover {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .btn.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .btn.primary:hover {{ background: var(--accent-hover); }}
  .divider {{ width: 1px; height: 28px; background: var(--border); }}
  .meta {{
    padding: 16px 32px; display: flex; gap: 24px; flex-wrap: wrap;
  }}
  .meta-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 20px; min-width: 140px;
  }}
  .meta-card .label {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 4px; }}
  .meta-card .value {{ font-family: 'JetBrains Mono', monospace; font-size: 1.1rem; font-weight: 600; }}
  #plot {{ margin: 0 32px 16px; border-radius: 10px; overflow: hidden; }}
  .seq-strip {{
    margin: 0 32px 24px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 16px 20px; overflow-x: auto;
  }}
  .seq-strip h3 {{
    font-size: 0.8rem; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 10px;
  }}
  .seq-strip .bases {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;
    letter-spacing: 1px; line-height: 1.8; word-break: break-all;
  }}
  .seq-strip .bases span {{ padding: 1px 2px; border-radius: 2px; }}
  .loading {{
    display: none; position: fixed; top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    font-size: 1rem; color: var(--muted);
  }}
  .loading.active {{ display: block; }}
  .footer {{
    text-align: center; padding: 16px; color: var(--muted); font-size: 0.75rem;
  }}
</style>
</head>
<body>

<div class="header">
  <h1>NanoSimFormer Dataset Visualizer</h1>
  <span class="badge">{n:,} chunks loaded</span>
</div>

<div class="controls">
  <label>Chunk index</label>
  <input type="number" id="idxInput" value="0" min="0" max="{n-1}" />
  <span style="color:var(--muted);font-size:0.8rem">/ {n-1:,}</span>
  <button class="btn" onclick="go()">Go</button>
  <div class="divider"></div>
  <button class="btn" onclick="prev()">← Prev</button>
  <button class="btn" onclick="next()">Next →</button>
  <div class="divider"></div>
  <button class="btn primary" onclick="rand()">🎲 Random</button>
  <div style="flex:1"></div>
  <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
    <input type="checkbox" id="showMeans" checked onchange="replot()" /> Show base means
  </label>
  <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
    <input type="checkbox" id="showBounds" checked onchange="replot()" /> Show dwell bounds
  </label>
</div>

<div class="meta" id="metaRow"></div>
<div id="plot"></div>
<div class="seq-strip" id="seqStrip">
  <h3>Sequence</h3>
  <div class="bases" id="seqBases"></div>
</div>
<div class="footer">
  NanoSimFormer &middot; Bind to 0.0.0.0 &middot; Use <code>ssh -L port:localhost:port</code> for remote access
</div>

<div class="loading" id="loader">Loading…</div>

<script>
const TOTAL = {n};
let current = null;

const BASE_COLORS = {{
  "A": "#22c55e", "C": "#3b82f6", "G": "#f59e0b", "T": "#ef4444", "pad": "#6b7280"
}};

async function loadChunk(url) {{
  document.getElementById('loader').classList.add('active');
  try {{
    const r = await fetch(url);
    current = await r.json();
    document.getElementById('idxInput').value = current.idx;
    renderMeta();
    replot();
    renderSeq();
  }} finally {{
    document.getElementById('loader').classList.remove('active');
  }}
}}

function go() {{
  const v = parseInt(document.getElementById('idxInput').value) || 0;
  loadChunk('/api/chunk/' + v);
}}
function prev() {{
  if (!current) return;
  loadChunk('/api/chunk/' + Math.max(0, current.idx - 1));
}}
function next() {{
  if (!current) return;
  loadChunk('/api/chunk/' + Math.min(TOTAL - 1, current.idx + 1));
}}
function rand() {{ loadChunk('/api/random'); }}

function renderMeta() {{
  const d = current;
  const html = [
    ['Chunk Index', `${{d.idx}} / ${{d.total - 1}}`],
    ['Signal Length', d.signal_len.toLocaleString()],
    ['Sequence Length', d.seq_len],
    ['Mean Dwell', (d.signal_len / d.seq_len).toFixed(1)],
    ['Signal Range',
      `[${{Math.min(...d.signal).toFixed(2)}}, ${{Math.max(...d.signal).toFixed(2)}}]`],
  ].map(([l, v]) =>
    `<div class="meta-card"><div class="label">${{l}}</div><div class="value">${{v}}</div></div>`
  ).join('');
  document.getElementById('metaRow').innerHTML = html;
}}

function replot() {{
  if (!current) return;
  const d = current;
  const showMeans = document.getElementById('showMeans').checked;
  const showBounds = document.getElementById('showBounds').checked;

  // Signal trace
  const xSig = Array.from({{length: d.signal.length}}, (_, i) => i);
  const traces = [{{
    x: xSig, y: d.signal, type: 'scattergl', mode: 'lines',
    line: {{ color: '#a5b4fc', width: 1 }},
    name: 'Signal', hovertemplate: 'Sample %{{x}}<br>Value: %{{y:.3f}}<extra></extra>'
  }}];

  const shapes = [];
  const annotations = [];

  d.boundaries.forEach((b, i) => {{
    // Vertical dwell boundary lines
    if (showBounds && b.start > 0) {{
      shapes.push({{
        type: 'line', x0: b.start, x1: b.start,
        y0: 0, y1: 1, yref: 'paper',
        line: {{ color: 'rgba(100,116,139,0.35)', width: 1, dash: 'dot' }}
      }});
    }}

    // Horizontal mean-level dash per base
    if (showMeans) {{
      shapes.push({{
        type: 'line', x0: b.start, x1: b.end,
        y0: b.mean, y1: b.mean,
        line: {{ color: b.color, width: 2, dash: 'dash' }}
      }});
    }}

    // Base label annotation at top (sample every N bases to avoid clutter)
    const step = Math.max(1, Math.floor(d.seq_len / 120));
    if (i % step === 0) {{
      annotations.push({{
        x: (b.start + b.end) / 2, y: 1.02, yref: 'paper',
        text: b.base, showarrow: false,
        font: {{ family: 'JetBrains Mono', size: 10, color: b.color }}
      }});
    }}
  }});

  const layout = {{
    paper_bgcolor: '#1e293b', plot_bgcolor: '#0f172a',
    font: {{ family: 'Inter', color: '#e2e8f0' }},
    margin: {{ l: 60, r: 20, t: 40, b: 50 }},
    height: 420,
    xaxis: {{
      title: 'Signal sample index', gridcolor: '#1e293b',
      zerolinecolor: '#334155', color: '#94a3b8'
    }},
    yaxis: {{
      title: 'Normalized signal', gridcolor: '#1e293b',
      zerolinecolor: '#334155', color: '#94a3b8'
    }},
    shapes: shapes,
    annotations: annotations,
    dragmode: 'zoom',
    modebar: {{ bgcolor: 'rgba(0,0,0,0)', color: '#94a3b8', activecolor: '#6366f1' }}
  }};

  Plotly.react('plot', traces, layout, {{
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d']
  }});
}}

function renderSeq() {{
  const d = current;
  const html = d.bases.map((b, i) => {{
    const c = BASE_COLORS[b] || '#6b7280';
    return `<span style="color:${{c}}" title="Base ${{i}}: ${{b}}, dwell=${{d.dwells[i]}}">${{b}}</span>`;
  }}).join('');
  document.getElementById('seqBases').innerHTML = html;
}}

// Keyboard shortcuts
document.addEventListener('keydown', e => {{
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft') prev();
  else if (e.key === 'ArrowRight') next();
  else if (e.key === 'r') rand();
}});

// Load first chunk on page load
go();
</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(
        description="NanoSimFormer Dataset Visualizer — interactive web viewer "
                    "for training chunks. Bind to 0.0.0.0 for SSH tunnelling.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Path to directory containing signal.npy, sequence.npy, "
             "sequence_length.npy, and dwells.npy.",
    )
    parser.add_argument(
        "--port", type=int, default=8765,
        help="Port to serve on. Forward via: ssh -L <port>:localhost:<port> user@host",
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="Host to bind to. Use 0.0.0.0 for remote access.",
    )
    args = parser.parse_args()

    global dataset
    dataset = load_dataset(args.data_dir)

    print(f"\n{'='*60}")
    print(f"  NanoSimFormer Dataset Visualizer")
    print(f"  Serving on http://{args.host}:{args.port}")
    print(f"  Remote access: ssh -L {args.port}:localhost:{args.port} user@host")
    print(f"  Then open: http://localhost:{args.port}")
    print(f"{'='*60}\n")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
