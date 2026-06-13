"""Local, read-only web view of the knowledge base (critique missing-feature #4).

``build_html`` renders the whole decision graph into a single self-contained
HTML page — no external assets, no network — so it can be served locally
*or* committed to a repo and published on GitHub Pages. ``serve_html`` runs a
throwaway stdlib HTTP server for the live case.

This deliberately mirrors what the CLI shows (decisions, verdicts, staleness,
hotspots) but in a browsable, shareable, team-facing surface.
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

from ..models import EdgeKind, utcnow
from .report import _badge, _quarter


def _decisions_payload(cm) -> list[dict]:
    from ..core.graph_builder import out_neighbors
    hl = cm.cfg.decay.confidence_half_life_days
    out = []
    for d in cm.decisions(10_000):
        files = [cm.graph.nodes[f].get("path", "") for f in
                 out_neighbors(cm.graph, d.id, EdgeKind.JUSTIFIES) if f in cm.graph]
        out.append({
            "summary": d.summary, "rationale": d.rationale,
            "kind": d.decision_kind.value, "when": d.created_at.strftime("%Y-%m-%d"),
            "quarter": _quarter(d.created_at), "staleness": d.staleness,
            "verdict": ("superseded" if d.superseded_by else
                        "valid" if d.staleness < cm.cfg.decay.fresh_below else
                        "review" if d.staleness <= cm.cfg.decay.stale_above else
                        "stale"),
            "confidence": d.effective_confidence(half_life_days=hl),
            "source": d.extraction, "files": [f for f in files if f],
            "alternatives": d.alternatives, "tradeoffs": d.tradeoffs,
            "superseded": bool(d.superseded_by),
        })
    return out


def _hotspots_payload(cm) -> list[dict]:
    return [{"path": e.path, "staleness": e.staleness, "churn": e.churn_rate,
             "age_days": e.age_days, "decisions": e.decision_count,
             "verdict": e.verdict}
            for e in sorted(cm.status(), key=lambda e: e.churn_rate, reverse=True)[:15]]


_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CodeMemory — {repo}</title>
<style>
  :root {{
    --bg:#0d1117; --panel:#161b22; --border:#30363d; --ink:#e6edf3;
    --dim:#8b949e; --green:#3fb950; --yellow:#d29922; --red:#f85149;
    --accent:#58a6ff;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
    font:15px/1.55 ui-sans-serif,-apple-system,Segoe UI,Roboto,sans-serif; }}
  header {{ padding:28px 32px; border-bottom:1px solid var(--border);
    background:linear-gradient(180deg,#161b22,#0d1117); }}
  header h1 {{ margin:0 0 4px; font-size:22px; }}
  header .sub {{ color:var(--dim); font-size:13px; }}
  main {{ max-width:1000px; margin:0 auto; padding:28px 32px 80px; }}
  h2 {{ font-size:16px; margin:34px 0 14px; color:var(--accent);
    text-transform:uppercase; letter-spacing:.06em; }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:18px; }}
  .controls input, .controls select {{ background:var(--panel);
    border:1px solid var(--border); color:var(--ink); padding:8px 12px;
    border-radius:8px; font-size:14px; }}
  .controls input {{ flex:1; min-width:220px; }}
  .card {{ background:var(--panel); border:1px solid var(--border);
    border-left-width:4px; border-radius:10px; padding:16px 18px; margin:12px 0; }}
  .card.valid {{ border-left-color:var(--green); }}
  .card.review {{ border-left-color:var(--yellow); }}
  .card.stale, .card.superseded {{ border-left-color:var(--red); }}
  .card h3 {{ margin:0 0 6px; font-size:15px; }}
  .card .meta {{ color:var(--dim); font-size:12.5px; margin-bottom:8px; }}
  .card .why {{ margin:6px 0; }}
  .pill {{ display:inline-block; padding:1px 8px; border-radius:20px;
    font-size:11.5px; border:1px solid var(--border); margin-right:6px; }}
  .pill.valid {{ color:var(--green); }} .pill.review {{ color:var(--yellow); }}
  .pill.stale, .pill.superseded {{ color:var(--red); }}
  .files code {{ background:#0d1117; border:1px solid var(--border);
    padding:1px 6px; border-radius:5px; font-size:12.5px; margin-right:5px; }}
  .extra {{ color:var(--dim); font-size:13px; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--dim); font-weight:600; }}
  .bar {{ height:8px; border-radius:4px; background:#0d1117; overflow:hidden;
    width:90px; display:inline-block; vertical-align:middle; }}
  .bar > i {{ display:block; height:100%; }}
  .muted {{ color:var(--dim); font-size:13px; }}
  footer {{ color:var(--dim); font-size:12px; text-align:center;
    padding:30px; border-top:1px solid var(--border); }}
</style></head>
<body>
<header>
  <h1>🧠 CodeMemory — {repo}</h1>
  <div class="sub">{decision_count} decisions · {commit_count} commits ·
    {span} · generated {generated}{calib}</div>
</header>
<main>
  <h2>Decisions</h2>
  <div class="controls">
    <input id="q" placeholder="Filter decisions… (text, file, kind)">
    <select id="verdict">
      <option value="">all verdicts</option>
      <option value="valid">likely valid</option>
      <option value="review">review recommended</option>
      <option value="stale">probably stale</option>
      <option value="superseded">superseded</option>
    </select>
  </div>
  <div id="decisions"></div>

  <h2>Hotspots</h2>
  <table><thead><tr><th>file</th><th>staleness</th><th>churn</th>
    <th>age</th><th>decisions</th><th>verdict</th></tr></thead>
    <tbody id="hotspots"></tbody></table>
</main>
<footer>Read-only knowledge base · generated by CodeMemory · all data local</footer>
<script>
const DECISIONS = {decisions_json};
const HOTSPOTS = {hotspots_json};
const vColor = {{valid:'valid', review:'review', stale:'stale', superseded:'superseded'}};
function esc(s) {{ const d=document.createElement('div'); d.textContent=s??''; return d.innerHTML; }}
function barColor(s) {{ return s < 0.35 ? 'var(--green)' : s <= 0.70 ? 'var(--yellow)' : 'var(--red)'; }}
function renderDecisions() {{
  const q = document.getElementById('q').value.toLowerCase();
  const vf = document.getElementById('verdict').value;
  const host = document.getElementById('decisions');
  const rows = DECISIONS.filter(d => {{
    if (vf && d.verdict !== vf) return false;
    if (!q) return true;
    const hay = (d.summary+' '+d.rationale+' '+d.kind+' '+d.files.join(' ')).toLowerCase();
    return hay.includes(q);
  }});
  if (!rows.length) {{ host.innerHTML = '<p class="muted">No decisions match.</p>'; return; }}
  host.innerHTML = rows.map(d => `
    <div class="card ${{vColor[d.verdict]}}">
      <h3>${{esc(d.summary)}}</h3>
      <div class="meta">${{d.kind}} · ${{d.when}} · ${{d.source}} ·
        confidence ${{d.confidence.toFixed(2)}}</div>
      <div class="why">${{esc(d.rationale)}}</div>
      ${{d.alternatives.length ? `<div class="extra">alternatives: ${{esc(d.alternatives.join('; '))}}</div>`:''}}
      ${{d.tradeoffs.length ? `<div class="extra">tradeoffs: ${{esc(d.tradeoffs.join('; '))}}</div>`:''}}
      ${{d.files.length ? `<div class="files">${{d.files.map(f=>`<code>${{esc(f)}}</code>`).join('')}}</div>`:''}}
      <div style="margin-top:8px">
        <span class="pill ${{vColor[d.verdict]}}">staleness ${{d.staleness.toFixed(2)}} · ${{d.verdict}}</span>
      </div>
    </div>`).join('');
}}
function renderHotspots() {{
  document.getElementById('hotspots').innerHTML = HOTSPOTS.map(h => `
    <tr><td><code>${{esc(h.path)}}</code></td>
    <td><span class="bar"><i style="width:${{Math.round(h.staleness*100)}}%;background:${{barColor(h.staleness)}}"></i></span>
      ${{h.staleness.toFixed(2)}}</td>
    <td>${{h.churn.toFixed(2)}}</td><td>${{h.age_days}}d</td>
    <td>${{h.decisions||''}}</td><td>${{esc(h.verdict)}}</td></tr>`).join('');
}}
document.getElementById('q').addEventListener('input', renderDecisions);
document.getElementById('verdict').addEventListener('change', renderDecisions);
renderDecisions(); renderHotspots();
</script>
</body></html>"""


def build_html(cm) -> str:
    span = cm.history.commit_span()
    span_str = (f"{span[0].date()} → {span[1].date()}" if span else "no history")
    calib = "" if cm.cfg.decay.calibrated else " · thresholds uncalibrated"
    return _TEMPLATE.format(
        repo=html.escape(cm.repo.name),
        decision_count=cm.history.decision_count(),
        commit_count=cm.history.commit_count(),
        span=span_str,
        generated=utcnow().strftime("%Y-%m-%d"),
        calib=calib,
        decisions_json=json.dumps(_decisions_payload(cm)),
        hotspots_json=json.dumps(_hotspots_payload(cm)),
    )


def serve_html(page: str, port: int = 7414) -> None:
    body = page.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # silence default stderr logging
            pass

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
