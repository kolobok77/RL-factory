"""Self-contained zero-network interactive HTML report renderer for GridFactory."""

from __future__ import annotations

import json
import os
from pathlib import Path

from grid_factory.dashboard.report_builder import DashboardSnapshot


def _safe_embed_json(snapshot: DashboardSnapshot) -> str:
    raw = json.dumps(snapshot.model_dump(), allow_nan=False, separators=(",", ":"))
    return raw.replace("</", "<\\/")


def render_html_report(snapshot: DashboardSnapshot, api_mode: bool = False) -> str:
    """Render a zero-CDN, single-file interactive HTML dashboard from `snapshot`."""
    snapshot_json = _safe_embed_json(snapshot)
    api_flag = "true" if api_mode else "false"
    title = f"GridFactory Dashboard — {snapshot.case_name.upper()}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 16px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 14px;
    line-height: 1.45;
    background: var(--background, #0f172a);
    color: var(--foreground, #e2e8f0);
    transition: background 0.15s ease, color 0.15s ease;
  }}
  body[data-theme="light"] {{
    --background: #f8fafc;
    --card: #ffffff;
    --border: #cbd5e1;
    --foreground: #0f172a;
    --muted-foreground: #475569;
    --primary: #2563eb;
    --primary-foreground: #ffffff;
    --success: #15803d;
    --warning: #b45309;
    --error: #b91c1c;
    --surface-alt: #f1f5f9;
  }}
  body[data-theme="dark"] {{
    --background: #0b1120;
    --card: #111827;
    --border: #334155;
    --foreground: #e5e7eb;
    --muted-foreground: #94a3b8;
    --primary: #3b82f6;
    --primary-foreground: #ffffff;
    --success: #22c55e;
    --warning: #f59e0b;
    --error: #ef4444;
    --surface-alt: #1e293b;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
  .header {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 12px 16px;
    background: var(--card, #111827); border: 1px solid var(--border, #334155); border-radius: 10px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .brand h1 {{ margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--surface-alt, #1e293b); border: 1px solid var(--border, #334155); color: var(--foreground, #e5e7eb);
  }}
  .badge-ok {{ color: var(--success, #22c55e); border-color: var(--success, #22c55e); }}
  .badge-warn {{ color: var(--warning, #f59e0b); border-color: var(--warning, #f59e0b); }}
  .badge-err {{ color: var(--error, #ef4444); border-color: var(--error, #ef4444); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  button, select {{
    font-size: 12px; padding: 6px 10px; border-radius: 7px;
    border: 1px solid var(--border, #334155);
    background: var(--surface-alt, #1e293b); color: var(--foreground, #e5e7eb);
    cursor: pointer; font-weight: 500;
  }}
  button.primary {{
    background: var(--primary, #3b82f6); color: var(--primary-foreground, #ffffff); border-color: var(--primary, #3b82f6);
  }}
  button:disabled {{ opacity: 0.55; cursor: wait; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px;
  }}
  .kpi {{
    background: var(--card, #111827); border: 1px solid var(--border, #334155); border-radius: 10px; padding: 10px 12px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted-foreground, #94a3b8); margin-bottom: 2px; }}
  .kpi-val {{ font-size: 17px; font-weight: 700; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted-foreground, #94a3b8); margin-top: 2px; }}
  .tabs {{
    display: flex; gap: 6px; overflow-x: auto; white-space: nowrap; padding-bottom: 2px;
  }}
  .tab-btn {{
    font-size: 13px; padding: 8px 14px; border-radius: 8px;
    background: var(--card, #111827); color: var(--muted-foreground, #94a3b8);
    border: 1px solid var(--border, #334155); font-weight: 600;
  }}
  .tab-btn.active {{
    background: var(--primary, #3b82f6); color: var(--primary-foreground, #ffffff); border-color: var(--primary, #3b82f6);
  }}
  .panel {{ display: none; flex-direction: column; gap: 12px; }}
  .panel.active {{ display: flex; }}
  .card {{
    background: var(--card, #111827); border: 1px solid var(--border, #334155); border-radius: 10px; padding: 14px;
    min-width: 0;
  }}
  .card h2 {{ margin: 0 0 10px 0; font-size: 14px; font-weight: 700; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  .topo-layout {{ display: grid; grid-template-columns: minmax(0, 1fr) 290px; gap: 12px; }}
  @media (max-width: 860px) {{
    .grid-2, .topo-layout {{ grid-template-columns: 1fr; }}
  }}
  .svg-wrap {{ width: 100%; overflow-x: auto; }}
  svg text {{ font-size: 12px; fill: var(--foreground, #e5e7eb); }}
  svg .axis-label {{ fill: var(--muted-foreground, #94a3b8); font-size: 12px; }}
  .table-wrap {{ overflow-x: auto; width: 100%; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid var(--border, #334155); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted-foreground, #94a3b8); font-weight: 600; }}
  .bar-bg {{ width: 90px; height: 8px; background: var(--surface-alt, #1e293b); border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .inspector {{ font-size: 12px; display: flex; flex-direction: column; gap: 6px; }}
  .kv {{ display: flex; justify-content: space-between; gap: 8px; border-bottom: 1px dashed var(--border, #334155); padding-bottom: 4px; }}
  .kv span:first-child {{ color: var(--muted-foreground, #94a3b8); }}
  .kv span:last-child {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }}
  .status-line {{ font-size: 12px; color: var(--muted-foreground, #94a3b8); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted-foreground, #94a3b8); margin-top: 8px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 4px; vertical-align: middle; }}
  .stack-bar {{ display: flex; height: 22px; width: 100%; border-radius: 8px; overflow: hidden; border: 1px solid var(--border, #334155); }}
  .tag-list {{ display: flex; flex-wrap: wrap; gap: 6px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="brand">
      <h1>GridFactory</h1>
      <span class="badge" id="hdr-case">-</span>
      <span class="badge badge-ok" id="hdr-version">Standalone Report</span>
    </div>
    <div class="controls">
      <span class="status-line" id="status-msg"></span>
      <div id="api-controls" style="display:none; gap:6px; align-items:center; flex-wrap:wrap;">
        <select id="case-select" aria-label="Benchmark Case">
          <option value="ieee14">IEEE 14</option>
          <option value="ieee39">IEEE 39</option>
          <option value="ieee118">IEEE 118</option>
        </select>
        <button class="primary" id="btn-analyze">Run Analysis</button>
        <button id="btn-evolve">Run RL-Factory Evolve</button>
        <button id="btn-download">Download HTML</button>
      </div>
      <button id="btn-theme">Theme</button>
    </div>
  </div>

  <div class="kpi-grid" id="kpi-strip"></div>

  <div class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="topology">Topology &amp; Observability</button>
    <button class="tab-btn" data-tab="losses">Losses &amp; OPF</button>
    <button class="tab-btn" data-tab="stability">Stability (N-1 / PV / QV / Dyn)</button>
    <button class="tab-btn" data-tab="evolution">RL-Factory &amp; Registry</button>
  </div>

  <div class="panel active" id="panel-topology">
    <div class="topo-layout">
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
          <h2 style="margin:0;">Network Topology Map</h2>
          <div class="controls">
            <select id="filter-zone"><option value="all">All Zones</option></select>
            <select id="filter-prov">
              <option value="all">All Provenance</option>
              <option value="observed">Observed</option>
              <option value="inferred">Inferred</option>
              <option value="synthetic">Synthetic</option>
              <option value="equivalent">Equivalent</option>
            </select>
          </div>
        </div>
        <div class="svg-wrap" id="topo-svg-wrap"></div>
        <div class="legend">
          <span><span class="dot" style="background:#ef4444;"></span>V &lt; 0.94 pu</span>
          <span><span class="dot" style="background:#22c55e;"></span>0.94–1.05 pu</span>
          <span><span class="dot" style="background:#f59e0b;"></span>V &gt; 1.05 pu</span>
          <span>Dashed line = inferred/synthetic/equivalent</span>
        </div>
      </div>
      <div class="card">
        <h2>Element Inspector</h2>
        <div class="inspector" id="inspector">Click or hover a bus or branch on the map to inspect voltage, loading, losses, and provenance.</div>
        <div style="margin-top:14px;">
          <h2>Provenance Coverage</h2>
          <div id="prov-summary" class="inspector"></div>
        </div>
      </div>
    </div>
  </div>

  <div class="panel" id="panel-losses">
    <div class="grid-2">
      <div class="card">
        <h2>Loss Decomposition (MW)</h2>
        <div id="loss-stack"></div>
        <div id="loss-breakdown-kv" class="inspector" style="margin-top:10px;"></div>
      </div>
      <div class="card">
        <h2>Zonal Active Losses (MW)</h2>
        <div class="svg-wrap" id="zone-loss-chart"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>OPF Loss Reduction &amp; Congestion</h2>
        <div id="opf-card" class="inspector"></div>
      </div>
      <div class="card">
        <h2>Non-Technical Loss Anomalies</h2>
        <div id="anom-card" class="inspector"></div>
      </div>
    </div>
    <div class="card">
      <h2>Top-12 Highest-Loss / Highest-Loaded Branches</h2>
      <div class="table-wrap" id="top-branches-table"></div>
    </div>
  </div>

  <div class="panel" id="panel-stability">
    <div class="grid-2">
      <div class="card">
        <h2>PV Curve (Loadability Margin)</h2>
        <div class="svg-wrap" id="pv-chart"></div>
      </div>
      <div class="card">
        <h2>QV Curve (Reactive Margin)</h2>
        <div class="svg-wrap" id="qv-chart"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Frequency Response (SFR)</h2>
        <div class="svg-wrap" id="freq-chart"></div>
      </div>
      <div class="card">
        <h2>Transient Swing (COI Angle Spread)</h2>
        <div class="svg-wrap" id="swing-chart"></div>
      </div>
    </div>
    <div class="card">
      <h2>Top-10 N-1 Contingency Screening</h2>
      <div class="table-wrap" id="n1-table"></div>
    </div>
  </div>

  <div class="panel" id="panel-evolution">
    <div class="card">
      <h2>Public Gate Score &amp; Observation Mismatch Trajectory</h2>
      <div class="svg-wrap" id="evo-chart"></div>
    </div>
    <div class="card">
      <h2>Versioned Model Registry</h2>
      <div class="table-wrap" id="registry-table"></div>
    </div>
  </div>
</div>

<script id="grid-factory-snapshot" type="application/json">{snapshot_json}</script>
<script>
(function() {{
  const API_MODE = {api_flag};
  let snap = JSON.parse(document.getElementById("grid-factory-snapshot").textContent);

  const SVG_NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, parent) {{
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {{}})) node.setAttribute(k, String(v));
    if (parent) parent.appendChild(node);
    return node;
  }}
  function h(tag, cls, text) {{
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }}
  function fmt(v, d = 2, fallback = "N/A") {{
    return (v === null || v === undefined || !Number.isFinite(Number(v))) ? fallback : Number(v).toFixed(d);
  }}
  function vmColor(v) {{
    if (v === null || v === undefined) return "#64748b";
    if (v < 0.94) return "#ef4444";
    if (v > 1.05) return "#f59e0b";
    return "#22c55e";
  }}
  function loadColor(pct) {{
    if (pct >= 100) return "#ef4444";
    if (pct >= 80) return "#f59e0b";
    if (pct >= 50) return "#38bdf8";
    return "#64748b";
  }}
  function setStatus(msg) {{
    document.getElementById("status-msg").textContent = msg || "";
  }}

  // Theme toggle (only sets data-theme when user clicks, preserving host theme tokens by default).
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.body.setAttribute("data-theme", prefersDark ? "dark" : "light");
  document.getElementById("btn-theme").addEventListener("click", () => {{
    const cur = document.body.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.body.setAttribute("data-theme", cur);
  }});

  // Tab switching.
  document.querySelectorAll(".tab-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("panel-" + btn.dataset.tab).classList.add("active");
    }});
  }});

  if (API_MODE) {{
    const apiBox = document.getElementById("api-controls");
    apiBox.style.display = "flex";
    const sel = document.getElementById("case-select");
    if (["ieee14", "ieee39", "ieee118"].includes(snap.case_name)) sel.value = snap.case_name;

    document.getElementById("btn-analyze").addEventListener("click", async () => {{
      const btn = document.getElementById("btn-analyze");
      btn.disabled = true;
      setStatus("Running multi-physics analysis...");
      try {{
        const res = await fetch("/api/analyze", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ case: sel.value, zones: 3, include_opf: true }}),
        }});
        if (!res.ok) throw new Error(await res.text());
        snap = await res.json();
        renderAll();
        setStatus("Analysis updated (" + snap.case_name.toUpperCase() + ")");
      }} catch (e) {{
        setStatus("Error: " + e.message);
      }} finally {{
        btn.disabled = false;
      }}
    }});

    document.getElementById("btn-evolve").addEventListener("click", async () => {{
      const btn = document.getElementById("btn-evolve");
      btn.disabled = true;
      setStatus("Running RL-Factory evolve loop...");
      try {{
        const res = await fetch("/api/evolve", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ case: sel.value, steps: 6, iterations: 2, budget: 3.0, no_surrogate: true }}),
        }});
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        snap = data.snapshot;
        renderAll();
        setStatus("Evolve done: champion v" + data.champion_version + " (promoted=" + data.n_promotions + ")");
      }} catch (e) {{
        setStatus("Error: " + e.message);
      }} finally {{
        btn.disabled = false;
      }}
    }});

    document.getElementById("btn-download").addEventListener("click", () => {{
      window.location.href = "/api/report.html";
    }});
  }}

  function renderHeaderAndKPIs() {{
    const s = snap.summary || {{}};
    const n1 = snap.n1_security || {{}};
    const vs = snap.voltage_stability || {{}};
    const ds = snap.dynamic_stability || {{}};
    const reg = snap.registry;

    document.getElementById("hdr-case").textContent = (snap.case_name || "grid").toUpperCase();
    document.getElementById("hdr-version").textContent = reg && reg.champion_version
      ? ("Champion v" + reg.champion_version + " · score " + fmt(reg.champion_public_score, 3))
      : ("PF: " + (s.solver_method || "n/a"));

    const kpis = [
      ["Network", `${{s.n_buses || 0}}B / ${{s.n_lines || 0}}L / ${{s.n_trafos || 0}}T`, `${{s.n_zones || 0}} zones`],
      ["Total Loss", `${{fmt(s.total_loss_p_mw, 2)}} MW`, `${{fmt(s.loss_pct_of_load, 2)}}% of load`],
      ["Voltage Range", `${{fmt(s.min_vm_pu, 3)}}–${{fmt(s.max_vm_pu, 3)}} pu`, `Gen ${{fmt(s.total_gen_p_mw, 0)}} MW`],
      ["N-1 Security", `${{n1.n_critical || 0}} critical`, `${{n1.n_islanding || 0}} islanding · sev ${{fmt(n1.severity_index, 1)}}`],
      ["PV / QV Margin", `λ=${{fmt(vs.pv_lambda_max, 2)}}`, `QV ${{fmt(vs.qv_margin_mvar, 1)}} MVAr`],
      ["Freq / CCT", `${{fmt(ds.freq_nadir_hz, 3)}} Hz`, `CCT ${{ds.cct_s !== null && ds.cct_s !== undefined ? fmt(ds.cct_s, 3) + " s" : "N/A"}}`],
    ];
    if (reg && reg.champion_version) {{
      kpis.push(["Registry Champion", `v${{reg.champion_version}}`, `${{reg.n_versions}} versions · pub ${{fmt(reg.champion_public_score, 3)}}`]);
    }}
    const strip = document.getElementById("kpi-strip");
    strip.innerHTML = "";
    kpis.forEach(([label, val, sub]) => {{
      const k = h("div", "kpi");
      k.appendChild(h("div", "kpi-label", label));
      k.appendChild(h("div", "kpi-val", val));
      k.appendChild(h("div", "kpi-sub", sub));
      strip.appendChild(k);
    }});
  }}

  function showInspector(items) {{
    const box = document.getElementById("inspector");
    box.innerHTML = "";
    items.forEach(([k, v]) => {{
      const row = h("div", "kv");
      row.appendChild(h("span", "", k));
      row.appendChild(h("span", "", String(v)));
      box.appendChild(row);
    }});
  }}

  function renderTopology() {{
    const zSel = document.getElementById("filter-zone");
    const curZ = zSel.value || "all";
    const zones = Array.from(new Set(snap.nodes.map(n => n.zone))).sort();
    zSel.innerHTML = '<option value="all">All Zones</option>';
    zones.forEach(z => {{
      const o = document.createElement("option");
      o.value = z; o.textContent = "Zone " + z;
      zSel.appendChild(o);
    }});
    zSel.value = zones.includes(curZ) ? curZ : "all";

    const provBox = document.getElementById("prov-summary");
    provBox.innerHTML = "";
    Object.entries((snap.summary && snap.summary.provenance_counts) || {{}}).forEach(([k, v]) => {{
      const r = h("div", "kv");
      r.appendChild(h("span", "", k));
      r.appendChild(h("span", "", String(v)));
      provBox.appendChild(r);
    }});

    const drawTopo = () => {{
      const fZone = document.getElementById("filter-zone").value;
      const fProv = document.getElementById("filter-prov").value;
      const wrap = document.getElementById("topo-svg-wrap");
      wrap.innerHTML = "";
      const W = 780, H = 430, PAD = 38;
      const svg = el("svg", {{ viewBox: `0 0 ${{W}} ${{H}}`, style: "width:100%; height:auto; display:block;" }});

      const xs = snap.nodes.map(n => n.x);
      const ys = snap.nodes.map(n => n.y);
      const minX = Math.min(...xs, 0), maxX = Math.max(...xs, 1);
      const minY = Math.min(...ys, 0), maxY = Math.max(...ys, 1);
      const dx = Math.max(maxX - minX, 1e-4), dy = Math.max(maxY - minY, 1e-4);
      const mapX = x => PAD + ((x - minX) / dx) * (W - 2 * PAD);
      const mapY = y => H - PAD - ((y - minY) / dy) * (H - 2 * PAD);
      const nodeMap = new Map(snap.nodes.map(n => [n.bus_id, n]));

      snap.branches.forEach(br => {{
        const nu = nodeMap.get(br.from_bus), nv = nodeMap.get(br.to_bus);
        if (!nu || !nv) return;
        const zoneHit = fZone === "all" || nu.zone === fZone || nv.zone === fZone;
        const provHit = fProv === "all" || br.provenance === fProv;
        const dim = !(zoneHit && provHit);
        const line = el("line", {{
          x1: mapX(nu.x).toFixed(1), y1: mapY(nu.y).toFixed(1),
          x2: mapX(nv.x).toFixed(1), y2: mapY(nv.y).toFixed(1),
          stroke: loadColor(br.loading_pct),
          "stroke-width": Math.max(1.5, Math.min(5.0, 1.4 + br.loading_pct / 35)).toFixed(1),
          "stroke-opacity": dim ? "0.14" : "0.88",
          "stroke-dasharray": br.provenance === "observed" ? "none" : "6 4",
          style: "cursor:pointer;",
        }}, svg);
        line.addEventListener("mouseenter", () => showInspector([
          ["Branch", br.branch_key],
          ["Endpoints", `${{br.from_bus}} → ${{br.to_bus}}`],
          ["Provenance", br.provenance],
          ["Active Flow", `${{fmt(br.p_from_mw, 2)}} MW`],
          ["Loading", `${{fmt(br.loading_pct, 1)}} %`],
          ["Loss", `${{fmt(br.loss_mw, 4)}} MW`],
          ["R Uncertainty", `${{fmt(br.r_uncertainty_rel * 100, 1)}} %`],
        ]));
        line.addEventListener("click", () => line.dispatchEvent(new Event("mouseenter")));
      }});

      snap.nodes.forEach(n => {{
        const zoneHit = fZone === "all" || n.zone === fZone;
        const provHit = fProv === "all" || n.provenance === fProv;
        const dim = !(zoneHit && provHit);
        const r = n.bus_type === "slack" ? 9 : (n.bus_type === "pv" ? 7.5 : 6);
        const g = el("g", {{ opacity: dim ? "0.2" : "1", style: "cursor:pointer;" }}, svg);
        el("circle", {{
          cx: mapX(n.x).toFixed(1), cy: mapY(n.y).toFixed(1), r,
          fill: vmColor(n.vm_pu), stroke: n.bus_type === "slack" ? "#ffffff" : "#0f172a",
          "stroke-width": n.bus_type === "slack" ? "2.4" : "1.2",
        }}, g);
        if (snap.nodes.length <= 45) {{
          const t = el("text", {{ x: (mapX(n.x) + r + 3).toFixed(1), y: (mapY(n.y) + 4).toFixed(1), style: "font-size:11px;" }}, g);
          t.textContent = String(n.bus_id);
        }}
        g.addEventListener("mouseenter", () => showInspector([
          ["Bus", `${{n.bus_id}} (${{n.name}})`],
          ["Type / Zone", `${{n.bus_type.toUpperCase()}} / ${{n.zone}}`],
          ["Voltage Class", `${{fmt(n.vn_kv, 1)}} kV`],
          ["V_mag / Angle", `${{fmt(n.vm_pu, 4)}} pu / ${{fmt(n.va_deg, 2)}}°`],
          ["Load / Gen", `${{fmt(n.p_load_mw, 1)}} / ${{fmt(n.p_gen_mw, 1)}} MW`],
          ["L-Index", fmt(n.l_index, 4)],
          ["Provenance", n.provenance],
        ]));
        g.addEventListener("click", () => g.dispatchEvent(new Event("mouseenter")));
      }});
      wrap.appendChild(svg);
    }};

    document.getElementById("filter-zone").onchange = drawTopo;
    document.getElementById("filter-prov").onchange = drawTopo;
    drawTopo();
  }}

  function renderLineChart(containerId, seriesList, opts) {{
    const wrap = document.getElementById(containerId);
    wrap.innerHTML = "";
    const valid = seriesList.filter(s => s.x && s.x.length > 0 && s.y && s.y.length > 0);
    if (!valid.length) {{
      wrap.appendChild(h("div", "status-line", opts.empty || "No data available."));
      return;
    }}
    const W = 540, H = 240, PL = 54, PR = 20, PT = 18, PB = 34;
    const svg = el("svg", {{ viewBox: `0 0 ${{W}} ${{H}}`, style: "width:100%; height:auto; display:block;" }});

    const allX = valid.flatMap(s => s.x);
    const allY = valid.flatMap(s => s.y);
    if (opts.refY !== undefined && opts.refY !== null) allY.push(opts.refY);
    const minX = Math.min(...allX), maxX = Math.max(...allX);
    let minY = Math.min(...allY), maxY = Math.max(...allY);
    if (Math.abs(maxY - minY) < 1e-6) {{ minY -= 0.5; maxY += 0.5; }}
    const padY = (maxY - minY) * 0.08;
    minY -= padY; maxY += padY;
    const dx = Math.max(maxX - minX, 1e-6), dy = Math.max(maxY - minY, 1e-6);
    const mx = x => PL + ((x - minX) / dx) * (W - PL - PR);
    const my = y => H - PB - ((y - minY) / dy) * (H - PT - PB);

    // Axes and gridlines.
    for (let i = 0; i <= 4; i++) {{
      const gy = PT + (i / 4) * (H - PT - PB);
      const yVal = maxY - (i / 4) * dy;
      el("line", {{ x1: PL, y1: gy, x2: W - PR, y2: gy, stroke: "var(--border, #334155)", "stroke-width": "0.7" }}, svg);
      const lbl = el("text", {{ x: PL - 6, y: gy + 4, "text-anchor": "end", class: "axis-label" }}, svg);
      lbl.textContent = yVal.toFixed(opts.yDigits !== undefined ? opts.yDigits : 2);
    }}
    for (let i = 0; i <= 4; i++) {{
      const gx = PL + (i / 4) * (W - PL - PR);
      const xVal = minX + (i / 4) * dx;
      const lbl = el("text", {{ x: gx, y: H - 12, "text-anchor": "middle", class: "axis-label" }}, svg);
      lbl.textContent = xVal.toFixed(opts.xDigits !== undefined ? opts.xDigits : 2);
    }}
    if (opts.refY !== undefined && opts.refY !== null) {{
      const ry = my(opts.refY);
      el("line", {{ x1: PL, y1: ry, x2: W - PR, y2: ry, stroke: "#ef4444", "stroke-width": "1.2", "stroke-dasharray": "5 4" }}, svg);
      const rt = el("text", {{ x: W - PR - 4, y: Math.max(14, ry - 4), "text-anchor": "end", fill: "#ef4444" }}, svg);
      rt.textContent = opts.refLabel || String(opts.refY);
    }}

    valid.forEach(s => {{
      const pts = s.x.map((x, i) => `${{mx(x).toFixed(1)}},${{my(s.y[i]).toFixed(1)}}`).join(" ");
      el("polyline", {{ fill: "none", stroke: s.color, "stroke-width": "2.2", points: pts }}, svg);
      if (s.x.length <= 20) {{
        s.x.forEach((x, i) => el("circle", {{ cx: mx(x).toFixed(1), cy: my(s.y[i]).toFixed(1), r: 3.5, fill: s.color }}, svg));
      }}
    }});
    if (opts.xLabel) {{
      const xl = el("text", {{ x: (PL + W - PR) / 2, y: H - 1, "text-anchor": "middle", class: "axis-label" }}, svg);
      xl.textContent = opts.xLabel;
    }}
    wrap.appendChild(svg);
    if (valid.length > 0) {{
      const leg = h("div", "legend");
      valid.forEach(s => {{
        const sp = h("span");
        const dot = h("span", "dot"); dot.style.background = s.color;
        sp.appendChild(dot); sp.appendChild(document.createTextNode(s.label));
        leg.appendChild(sp);
      }});
      wrap.appendChild(leg);
    }}
  }}

  function renderLosses() {{
    const lb = snap.loss_breakdown || {{}};
    const tot = Math.max(lb.total_loss_mw || 0, 1e-6);
    const segs = [
      ["Line Losses", lb.line_loss_mw || 0, "#3b82f6"],
      ["Trafo Winding", lb.trafo_load_loss_mw || 0, "#f59e0b"],
      ["Trafo Core", lb.trafo_core_loss_mw || 0, "#a855f7"],
    ];
    const stack = document.getElementById("loss-stack");
    stack.innerHTML = "";
    const bar = h("div", "stack-bar");
    segs.forEach(([label, val, color]) => {{
      const seg = h("div");
      seg.style.width = ((val / tot) * 100).toFixed(2) + "%";
      seg.style.background = color;
      seg.title = `${{label}}: ${{fmt(val, 3)}} MW`;
      bar.appendChild(seg);
    }});
    stack.appendChild(bar);

    const kv = document.getElementById("loss-breakdown-kv");
    kv.innerHTML = "";
    segs.forEach(([label, val]) => {{
      const r = h("div", "kv");
      r.appendChild(h("span", "", label));
      r.appendChild(h("span", "", `${{fmt(val, 3)}} MW (${{fmt((val / tot) * 100, 1)}}%)`));
      kv.appendChild(r);
    }});

    // Zonal bar chart.
    const zEntries = Object.entries(snap.zone_losses || {{}});
    const zWrap = document.getElementById("zone-loss-chart");
    zWrap.innerHTML = "";
    if (zEntries.length) {{
      const W = 500, H = 200, PL = 46, PB = 28, PT = 16, PR = 16;
      const svg = el("svg", {{ viewBox: `0 0 ${{W}} ${{H}}`, style: "width:100%; height:auto; display:block;" }});
      const maxV = Math.max(...zEntries.map(e => e[1]), 1e-3);
      const bw = Math.min(80, ((W - PL - PR) / zEntries.length) * 0.6);
      const gap = (W - PL - PR) / zEntries.length;
      zEntries.forEach(([z, v], i) => {{
        const bh = (v / maxV) * (H - PT - PB);
        const x = PL + i * gap + (gap - bw) / 2;
        const y = H - PB - bh;
        el("rect", {{ x, y, width: bw, height: bh, rx: 5, fill: "#3b82f6" }}, svg);
        const vt = el("text", {{ x: x + bw / 2, y: Math.max(12, y - 4), "text-anchor": "middle" }}, svg);
        vt.textContent = fmt(v, 2);
        const zt = el("text", {{ x: x + bw / 2, y: H - 8, "text-anchor": "middle", class: "axis-label" }}, svg);
        zt.textContent = z;
      }});
      zWrap.appendChild(svg);
    }}

    // OPF card.
    const opfBox = document.getElementById("opf-card");
    opfBox.innerHTML = "";
    if (snap.opf) {{
      const o = snap.opf;
      [
        ["DC Cost OPF", o.dc_converged ? `converged (cost ${{fmt(o.dc_total_cost, 1)}})` : "failed"],
        ["AC Min-Loss OPF", o.ac_converged ? `${{fmt(o.base_loss_mw, 2)}} → ${{fmt(o.ac_min_loss_mw, 2)}} MW` : "failed"],
        ["Loss Reduction Potential", `${{fmt(o.loss_reduction_mw, 3)}} MW`],
        ["Congested Lines", (o.congested_lines || []).length ? o.congested_lines.join(", ") : "None"],
        ["Congested Trafos", (o.congested_trafos || []).length ? o.congested_trafos.join(", ") : "None"],
      ].forEach(([k, v]) => {{
        const r = h("div", "kv"); r.appendChild(h("span", "", k)); r.appendChild(h("span", "", v)); opfBox.appendChild(r);
      }});
    }} else {{
      opfBox.appendChild(h("div", "status-line", "OPF skipped for this snapshot."));
    }}

    // Anomalies card.
    const anBox = document.getElementById("anom-card");
    anBox.innerHTML = "";
    if (snap.anomalies) {{
      const a = snap.anomalies;
      [
        ["Flagged Non-Technical Zones", (a.flagged_nontechnical_zones || []).join(", ") || "None"],
        ["Flagged Miscalibrated Zones", (a.flagged_miscalibrated_zones || []).join(", ") || "None"],
      ].forEach(([k, v]) => {{
        const r = h("div", "kv"); r.appendChild(h("span", "", k)); r.appendChild(h("span", "", v)); anBox.appendChild(r);
      }});
    }} else {{
      anBox.appendChild(h("div", "status-line", "No anomaly time-series attached to this snapshot."));
    }}

    // Top-12 branches table.
    const topBr = [...snap.branches].sort((a, b) => (b.loss_mw + b.loading_pct * 0.01) - (a.loss_mw + a.loading_pct * 0.01)).slice(0, 12);
    const tblWrap = document.getElementById("top-branches-table");
    tblWrap.innerHTML = "";
    const tbl = h("table");
    const thead = h("thead"); const hr = h("tr");
    ["Branch", "Endpoints", "Flow (MW)", "Loss (MW)", "Loading %", "Provenance"].forEach(c => hr.appendChild(h("th", "", c)));
    thead.appendChild(hr); tbl.appendChild(thead);
    const tbody = h("tbody");
    topBr.forEach(br => {{
      const tr = h("tr");
      tr.appendChild(h("td", "", br.branch_key));
      tr.appendChild(h("td", "", `${{br.from_bus}} → ${{br.to_bus}}`));
      tr.appendChild(h("td", "", fmt(br.p_from_mw, 2)));
      tr.appendChild(h("td", "", fmt(br.loss_mw, 4)));
      const tdL = h("td");
      const bg = h("span", "bar-bg");
      const fill = h("span", "bar-fill");
      fill.style.width = Math.min(100, br.loading_pct).toFixed(1) + "%";
      fill.style.background = loadColor(br.loading_pct);
      bg.appendChild(fill); tdL.appendChild(bg);
      tdL.appendChild(document.createTextNode(fmt(br.loading_pct, 1) + "%"));
      tr.appendChild(tdL);
      tr.appendChild(h("td", "", br.provenance));
      tbody.appendChild(tr);
    }});
    tbl.appendChild(tbody); tblWrap.appendChild(tbl);
  }}

  function renderStability() {{
    const vs = snap.voltage_stability || {{}};
    const ds = snap.dynamic_stability || {{}};
    const pvc = vs.pv_curve || {{}};
    const qvc = vs.qv_curve || {{}};
    const frc = ds.freq_curve || {{}};
    const swc = ds.swing_curve || {{}};

    renderLineChart("pv-chart", [
      {{ label: `Monitor bus ${{vs.pv_critical_bus ?? ""}} (λ_max=${{fmt(vs.pv_lambda_max, 2)}})`, x: pvc.lambdas || [], y: pvc.monitor_vm_pu || [], color: "#3b82f6" }},
      {{ label: "System min V (pu)", x: pvc.lambdas || [], y: pvc.min_vm_pu || [], color: "#f59e0b" }},
    ], {{ xLabel: "Load Multiplier λ", refY: 0.90, refLabel: "0.90 pu", yDigits: 2, xDigits: 2 }});

    renderLineChart("qv-chart", [
      {{ label: `Bus ${{vs.qv_bus}} (margin=${{fmt(vs.qv_margin_mvar, 1)}} MVAr, V_crit=${{fmt(vs.qv_v_critical_pu, 3)}})`, x: qvc.vm_pu || [], y: qvc.q_demand_mvar || [], color: "#22c55e" }},
    ], {{ xLabel: "Bus Voltage (pu)", refY: 0.0, refLabel: "Q = 0", yDigits: 0, xDigits: 2 }});

    renderLineChart("freq-chart", [
      {{ label: `SFR f(t) (nadir=${{fmt(ds.freq_nadir_hz, 3)}} Hz, RoCoF=${{fmt(ds.rocof_hz_per_s, 3)}} Hz/s)`, x: frc.t_s || [], y: frc.freq_hz || [], color: "#a855f7" }},
    ], {{ xLabel: "Time (s)", refY: (ds.f_nom_hz || 50) - 1.0, refLabel: "UFLS threshold", yDigits: 2, xDigits: 1 }});

    renderLineChart("swing-chart", [
      {{ label: `COI Angle Spread (CCT=${{ds.cct_s !== null && ds.cct_s !== undefined ? fmt(ds.cct_s, 3) + "s" : "N/A"}}, ζ=${{fmt(ds.min_damping_ratio, 3)}})`, x: swc.t_s || [], y: swc.coi_angle_spread_deg || [], color: "#ef4444" }},
    ], {{ xLabel: "Time (s)", yDigits: 1, xDigits: 2 }});

    const n1Wrap = document.getElementById("n1-table");
    n1Wrap.innerHTML = "";
    const tbl = h("table");
    const thead = h("thead"); const hr = h("tr");
    ["Branch", "Endpoints", "Type", "Max Line %", "Min V (pu)", "Severity", "Status"].forEach(c => hr.appendChild(h("th", "", c)));
    thead.appendChild(hr); tbl.appendChild(thead);
    const tbody = h("tbody");
    ((snap.n1_security && snap.n1_security.top_cases) || []).forEach(c => {{
      const tr = h("tr");
      tr.appendChild(h("td", "", c.branch_key));
      tr.appendChild(h("td", "", `${{c.from_bus}} → ${{c.to_bus}}`));
      tr.appendChild(h("td", "", c.islanding ? "Island" : "Network"));
      tr.appendChild(h("td", "", fmt(c.max_line_loading_pct, 1) + "%"));
      tr.appendChild(h("td", "", fmt(c.min_bus_vm_pu, 3)));
      tr.appendChild(h("td", "", fmt(c.severity_score, 2)));
      const tdS = h("td");
      const b = h("span", "badge " + (c.critical ? "badge-err" : "badge-ok"), c.islanding ? "ISLAND" : (c.critical ? "CRITICAL" : "OK"));
      tdS.appendChild(b); tr.appendChild(tdS);
      tbody.appendChild(tr);
    }});
    tbl.appendChild(tbody); n1Wrap.appendChild(tbl);
  }}

  function renderEvolution() {{
    const reg = snap.registry;
    const tblWrap = document.getElementById("registry-table");
    const chartWrap = document.getElementById("evo-chart");
    tblWrap.innerHTML = "";
    if (!reg || !reg.versions || !reg.versions.length) {{
      chartWrap.innerHTML = '<div class="status-line">No RL-Factory registry attached. Run `grid-factory evolve` or click "Run RL-Factory Evolve".</div>';
      tblWrap.innerHTML = '<div class="status-line">Registry empty.</div>';
      return;
    }}
    const vers = reg.versions;
    renderLineChart("evo-chart", [
      {{ label: "Public Holdout Score", x: vers.map(v => v.version), y: vers.map(v => v.public_score), color: "#22c55e" }},
      {{ label: "Obs Mismatch Cost", x: vers.map(v => v.version), y: vers.map(v => v.obs_mismatch_cost), color: "#f59e0b" }},
    ], {{ xLabel: "Model Version", yDigits: 3, xDigits: 0 }});

    const tbl = h("table");
    const thead = h("thead"); const hr = h("tr");
    const cols = ["Version", "Parent", "Source", "Status", "Public Score", "Mismatch Cost", "Flow MAE", "VM MAE", "Loss MAPE", "Reason"];
    if (API_MODE) cols.push("Action");
    cols.forEach(c => hr.appendChild(h("th", "", c)));
    thead.appendChild(hr); tbl.appendChild(thead);
    const tbody = h("tbody");
    vers.forEach(v => {{
      const tr = h("tr");
      tr.appendChild(h("td", "", "v" + v.version));
      tr.appendChild(h("td", "", v.parent_version ? "v" + v.parent_version : "-"));
      tr.appendChild(h("td", "", v.source));
      const tdSt = h("td");
      const cls = v.is_champion ? "badge badge-ok" : (v.promoted ? "badge" : "badge badge-warn");
      tdSt.appendChild(h("span", cls, v.is_champion ? "CHAMPION" : (v.promoted ? "PROMOTED" : "REJECTED")));
      tr.appendChild(tdSt);
      tr.appendChild(h("td", "", fmt(v.public_score, 4)));
      tr.appendChild(h("td", "", fmt(v.obs_mismatch_cost, 4)));
      tr.appendChild(h("td", "", fmt(v.obs_flow_mae_mw, 2) + " MW"));
      tr.appendChild(h("td", "", fmt(v.obs_vm_mae_pu, 4) + " pu"));
      tr.appendChild(h("td", "", fmt(v.obs_zone_loss_mape_pct, 1) + "%"));
      tr.appendChild(h("td", "", v.reason || ""));
      if (API_MODE) {{
        const tdA = h("td");
        if (!v.is_champion) {{
          const rb = h("button", "", "Rollback");
          rb.addEventListener("click", async () => {{
            setStatus("Rolling back to v" + v.version + "...");
            const res = await fetch("/api/registry/rollback/" + v.version, {{ method: "POST" }});
            if (res.ok) {{
              const d = await res.json();
              snap = d.snapshot;
              renderAll();
              setStatus("Champion rolled back to v" + v.version);
            }} else {{
              setStatus("Rollback failed: " + await res.text());
            }}
          }});
          tdA.appendChild(rb);
        }}
        tr.appendChild(tdA);
      }}
      tbody.appendChild(tr);
    }});
    tbl.appendChild(tbody); tblWrap.appendChild(tbl);
  }}

  function renderAll() {{
    renderHeaderAndKPIs();
    renderTopology();
    renderLosses();
    renderStability();
    renderEvolution();
  }}

  renderAll();
}})();
</script>
</body>
</html>
"""


def export_html_report(snapshot: DashboardSnapshot, output_path: str | Path) -> Path:
    """Write a self-contained HTML dashboard report atomically and return its resolved Path."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html_report(snapshot, api_mode=False)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, out)
    return out
