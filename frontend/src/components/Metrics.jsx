import { useEffect, useState } from "react";
import {
  Target, Zap, Users, AlertCircle, TrendingDown,
  CheckCircle2, Info, RefreshCw, Loader2,
} from "lucide-react";
import { fetchMetrics, fetchSessionMetrics } from "../api";

// ─── Exact benchmark data ─────────────────────────────────────────────────────

const NEU_BAR_DATA = [
  { label: "Accuracy", baseline: 0.939, hybrid: 0.918 },
  { label: "Precision", baseline: 0.891, hybrid: 0.860 },
  { label: "Recall", baseline: 0.928, hybrid: 1.000 },
  { label: "F1-Score", baseline: 0.941, hybrid: 0.924 },
];

const NEU_PIE_DATA = [
  { label: "AUTO-CLEAR", pct: 41.8, color: "#22c55e", light: "#dcfce7", text: "#15803d" },
  { label: "HUMAN REVIEW", pct: 42.9, color: "#eab308", light: "#fef9c3", text: "#a16207" },
  { label: "ESCALATE", pct: 15.3, color: "#ef4444", light: "#fee2e2", text: "#b91c1c" },
];

const AIRCRAFT_BAR_DATA = [
  { label: "Accuracy", baseline: 0.744, hybrid: 0.719 },
  { label: "Precision", baseline: 0.724, hybrid: 0.661 },
  { label: "Recall", baseline: 0.787, hybrid: 0.900 },
  { label: "F1-Score", baseline: 0.754, hybrid: 0.762 },
];

const AIRCRAFT_PIE_DATA = [
  { label: "AUTO-CLEAR", pct: 31.9, color: "#22c55e", light: "#dcfce7", text: "#15803d" },
  { label: "HUMAN REVIEW", pct: 44.4, color: "#eab308", light: "#fef9c3", text: "#a16207" },
  { label: "ESCALATE", pct: 23.8, color: "#ef4444", light: "#fee2e2", text: "#b91c1c" },
];

const HERO_STATS = [
  { value: "90.00%", label: "Defect Recall", sub: "Aircraft Dataset (Hybrid CNN+FIS)", icon: Target, color: "text-blue-700", bg: "bg-blue-50", border: "border-blue-200" },
  { value: "0%", label: "Escapes on NEU Dataset", sub: "Zero missed defects across 6 surface classes", icon: CheckCircle2, color: "text-green-700", bg: "bg-green-50", border: "border-green-200" },
  { value: "31.9%", label: "Mechanic Labor Saved", sub: "Aircraft Dataset auto-clear rate", icon: Users, color: "text-amber-700", bg: "bg-amber-50", border: "border-amber-200" },
  { value: "41.8%", label: "Labor Saved on NEU", sub: "100% recall maintained, zero escapes", icon: Zap, color: "text-purple-700", bg: "bg-purple-50", border: "border-purple-200" },
];

// ─── Bar Chart Colors ──────────────────────────────────────────────────────────
// ✏️  TO CHANGE COLORS IN THE FUTURE: Edit these two hex values:
//    baseline → "Egg Blue"          (#8BBAC5)  — light steel-blue bars
//    hybrid   → "Blue Winged Teal"  (#027F7C)  — deep teal bars
const BAR_COLORS = {
  baseline: "#8BBAC5",
  hybrid: "#027F7C",
};

function VerticalBarChart({ data }) {
  const chartH = 200;
  const barW = 28;
  const gap = 14;
  const groupW = barW * 2 + gap;
  const groupGap = 28;
  const groupStartOff = 16;   // extra space so first bar clears the Y-axis
  const padL = 58;
  const padR = 16;
  const padT = 16;
  const padB = 40;
  const n = data.length;
  const totalW = padL + groupStartOff + n * groupW + (n - 1) * groupGap + padR;

  const yMax = 1.0;
  const toY = v => padT + chartH - (v / yMax) * chartH;
  const gridLines = [0.25, 0.50, 0.75, 1.00];

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${totalW} ${padT + chartH + padB}`}
        className="w-full"
        style={{ minWidth: 280 }}
      >
        {/* Y-axis grid lines */}
        {gridLines.map(v => (
          <g key={v}>
            <line
              x1={padL} y1={toY(v)} x2={totalW - padR} y2={toY(v)}
              stroke="#e2e8f0" strokeWidth="1" strokeDasharray="4 3"
            />
            <text x={padL - 6} y={toY(v) + 4} textAnchor="end" fontSize="9" fill="#94a3b8">
              {v.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Baseline tick */}
        <line x1={padL} y1={toY(0)} x2={totalW - padR} y2={toY(0)} stroke="#cbd5e1" strokeWidth="1" />

        {/* Bars */}
        {data.map((d, i) => {
          const x = padL + groupStartOff + i * (groupW + groupGap);
          const bH = (d.baseline / yMax) * chartH;
          const hH = (d.hybrid / yMax) * chartH;
          const bY = toY(d.baseline);
          const hY = toY(d.hybrid);
          const cx = x + groupW / 2;

          return (
            <g key={d.label}>
              {/* Baseline bar */}
              <rect x={x} y={bY} width={barW} height={bH} rx="4" fill={BAR_COLORS.baseline} />
              {/* Hybrid bar */}
              <rect x={x + barW + gap} y={hY} width={barW} height={hH} rx="4" fill={BAR_COLORS.hybrid} />

              {/* Value labels on top */}
              <text x={x + barW / 2} y={bY - 4} textAnchor="middle" fontSize="8.5" fill={BAR_COLORS.baseline} fontWeight="700">
                {d.baseline.toFixed(3)}
              </text>
              <text x={x + barW + gap + barW / 2} y={hY - 4} textAnchor="middle" fontSize="8.5" fill={BAR_COLORS.hybrid} fontWeight="700">
                {d.hybrid.toFixed(3)}
              </text>

              {/* X-axis label */}
              <text x={cx} y={padT + chartH + 18} textAnchor="middle" fontSize="10" fill="#475569" fontWeight="500">
                {d.label}
              </text>
            </g>
          );
        })}

        {/* Y-axis line */}
        <line x1={padL} y1={padT} x2={padL} y2={padT + chartH} stroke="#cbd5e1" strokeWidth="1.5" />
      </svg>

      {/* Legend - single unified legend */}
      <div className="flex items-center justify-center gap-6 mt-3 pb-1">
        <span className="flex items-center gap-2 text-xs text-slate-700">
          <span className="w-3.5 h-3.5 rounded shadow-sm" style={{ background: BAR_COLORS.baseline }} />
          <span className="font-medium text-slate-600">Baseline (Binary CNN)</span>
        </span>
        <span className="flex items-center gap-2 text-xs text-slate-700">
          <span className="w-3.5 h-3.5 rounded shadow-sm" style={{ background: BAR_COLORS.hybrid }} />
          <span className="font-semibold text-slate-800">Hybrid (CNN + FIS)</span>
        </span>
      </div>
    </div>
  );
}

// ─── Pie Chart (SVG) ──────────────────────────────────────────────────────────

function PieChart({ data }) {
  const cx = 100, cy = 100, r = 80, gap = 2;

  // Convert pct to angles
  let cumulative = 0;
  const slices = data.map(d => {
    const startAngle = cumulative * 3.6 - 90; // degrees, starting top
    cumulative += d.pct;
    const endAngle = cumulative * 3.6 - 90;
    return { ...d, startAngle, endAngle };
  });

  const toRad = deg => (deg * Math.PI) / 180;
  const arc = (cx, cy, r, startDeg, endDeg) => {
    const x1 = cx + r * Math.cos(toRad(startDeg + gap / 2));
    const y1 = cy + r * Math.sin(toRad(startDeg + gap / 2));
    const x2 = cx + r * Math.cos(toRad(endDeg - gap / 2));
    const y2 = cy + r * Math.sin(toRad(endDeg - gap / 2));
    const large = endDeg - startDeg > 180 ? 1 : 0;
    return `M ${cx} ${cy} L ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2} Z`;
  };

  return (
    <div className="flex flex-col items-center gap-4">
      <svg viewBox="0 0 200 200" className="w-64 h-64">
        {slices.map(s => (
          <path
            key={s.label}
            d={arc(cx, cy, r, s.startAngle, s.endAngle)}
            fill={s.color}
          />
        ))}
        {/* Center circle (donut hole) */}
        <circle cx={cx} cy={cy} r={40} fill="white" />
        <text x={cx} y={cy - 6} textAnchor="middle" fontSize="9" fill="#64748b" fontWeight="500">Triage</text>
        <text x={cx} y={cy + 8} textAnchor="middle" fontSize="9" fill="#64748b" fontWeight="500">Split</text>
      </svg>

      {/* Legend */}
      <div className="w-full space-y-2">
        {data.map(d => (
          <div key={d.label} className="flex items-center justify-between rounded-lg px-3 py-2" style={{ backgroundColor: d.light }}>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full shrink-0" style={{ backgroundColor: d.color }} />
              <span className="text-[11px] font-semibold" style={{ color: d.text }}>{d.label}</span>
            </div>
            <span className="text-sm font-bold" style={{ color: d.text }}>{d.pct}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── Dataset Card ─────────────────────────────────────────────────────────────

function DatasetCard({ title, subtitle, barData, pieData }) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
      <div className="px-6 py-4 border-b border-slate-100 bg-slate-50">
        <h3 className="text-base font-semibold text-slate-800">{title}</h3>
        <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
      </div>

      {/* Bar Chart */}
      <div className="px-6 py-5 border-b border-slate-100">
        <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider mb-3">
          Metrics Comparison — Baseline vs Hybrid (Vertical Bar Chart)
        </p>
        <VerticalBarChart data={barData} />
      </div>

      {/* Pie Chart */}
      <div className="px-6 py-5">
        <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider mb-4">
          Triage Distribution — Hybrid Pipeline (Pie Chart)
        </p>
        <PieChart data={pieData} />
      </div>
    </div>
  );
}

// ─── Hero Stat Card ───────────────────────────────────────────────────────────

function HeroStatCard({ stat }) {
  const Icon = stat.icon;
  return (
    <div className={`stat-card border ${stat.border} ${stat.bg}`}>
      <div className={`p-2 rounded-lg ${stat.bg} border ${stat.border} w-fit`}>
        <Icon size={18} className={stat.color} />
      </div>
      <p className={`text-3xl font-bold mt-3 ${stat.color} tracking-tight`}>{stat.value}</p>
      <p className="text-sm font-semibold text-slate-700">{stat.label}</p>
      <p className="text-xs text-slate-500">{stat.sub}</p>
    </div>
  );
}

// ─── Live Metrics Panel ────────────────────────────────────────────────────────

function LiveMetricsPanel({ metrics, loading, onRefresh }) {
  if (loading) return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm p-6 flex items-center justify-center h-40">
      <Loader2 size={24} className="animate-spin text-blue-500" />
    </div>
  );
  if (!metrics) return null;
  const { total_inspections, triage_counts, derived } = metrics;
  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-base font-semibold text-slate-800">Live Session Metrics</h3>
          <p className="text-xs text-slate-500">From your current backend session</p>
        </div>
        <button onClick={onRefresh} className="btn-ghost text-xs py-1.5"><RefreshCw size={13} /> Refresh</button>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {[
          { label: "Inspected", value: total_inspections, cls: "text-slate-800" },
          { label: "Auto-Clear", value: triage_counts?.GREEN || 0, cls: "text-green-700" },
          { label: "Review Queue", value: triage_counts?.YELLOW || 0, cls: "text-yellow-700" },
          { label: "Critical", value: triage_counts?.RED || 0, cls: "text-red-700" },
        ].map(({ label, value, cls }) => (
          <div key={label} className="bg-slate-50 rounded-lg p-3 text-center border border-slate-100">
            <p className={`text-2xl font-bold ${cls}`}>{value}</p>
            <p className="text-[11px] text-slate-500 mt-0.5">{label}</p>
          </div>
        ))}
      </div>
      <div className="grid grid-cols-3 gap-3 pt-1">
        {[
          { label: "Auto-Clear Rate", value: `${derived?.auto_clear_pct ?? 0}%`, icon: CheckCircle2, cls: "text-green-600" },
          { label: "Override Rate", value: `${derived?.override_rate_pct ?? 0}%`, icon: Users, cls: "text-blue-600" },
          { label: "Escalation Rate", value: `${derived?.escalation_pct ?? 0}%`, icon: TrendingDown, cls: "text-red-600" },
        ].map(({ label, value, icon: Icon, cls }) => (
          <div key={label} className="flex flex-col items-center gap-1 py-3 border border-slate-100 rounded-lg bg-white">
            <Icon size={16} className={cls} />
            <p className={`text-lg font-bold ${cls}`}>{value}</p>
            <p className="text-[10px] text-slate-500 text-center">{label}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── Asymmetric Risk callout ───────────────────────────────────────────────────

function AsymmetricRiskCallout() {
  return (
    <div className="bg-blue-50 border border-blue-200 rounded-xl p-6 flex gap-4">
      <div className="shrink-0 mt-0.5">
        <div className="bg-blue-100 rounded-lg p-2">
          <AlertCircle size={20} className="text-blue-700" />
        </div>
      </div>
      <div className="space-y-2">
        <h3 className="text-base font-semibold text-blue-900">The Overconfidence Trap -- Why Asymmetric Risk Matters</h3>
        <p className="text-sm text-blue-800 leading-relaxed">Traditional binary classifiers are trained to maximise overall accuracy. In aerospace inspection, this creates a dangerous failure mode: a model that is 95% accurate can still <strong>miss 1-in-20 structural cracks</strong> -- with catastrophic consequences.</p>
        <p className="text-sm text-blue-800 leading-relaxed">Our hybrid CNN + Mamdani FIS architecture deliberately introduces <strong>ambiguity awareness</strong>. When the CNN is highly confident but texture variance is low (classic paint-scratch trap, Rule R4), the FIS downgrades the verdict to <span className="font-semibold text-amber-700">YELLOW</span> and routes the decision to a certified mechanic.</p>
        <div className="flex flex-wrap gap-2 pt-1">
          {[
            ["GREEN", "FIS score less than 30", "bg-green-100 text-green-800 border-green-200"],
            ["YELLOW", "30 to 70 -- Human review", "bg-yellow-100 text-yellow-800 border-yellow-200"],
            ["RED", "score over 70 -- Ground aircraft", "bg-red-100 text-red-800 border-red-200"],
          ].map(([band, rule, cls]) => (
            <span key={band} className={`text-xs font-medium px-2.5 py-1 rounded-full border ${cls}`}><strong>{band}:</strong> {rule}</span>
          ))}
        </div>
        <p className="text-xs text-blue-600 italic pt-1"><Info size={11} className="inline mr-1" />In aerospace, catching 100% of flaws (recall) always outweighs minimising false positives.</p>
      </div>
    </div>
  );
}

// ─── Why Lower — flat, no accordion ──────────────────────────────────────────

function WhyLowerExplanation() {
  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
      <div className="px-6 py-5 bg-amber-50 border-b border-amber-100">
        <div className="flex items-start gap-3">
          <div className="shrink-0 bg-amber-100 border border-amber-200 rounded-lg p-2 mt-0.5">
            <AlertCircle size={18} className="text-amber-700" />
          </div>
          <h3 className="text-base font-semibold text-slate-800 leading-snug">
            Why Are Raw Accuracy and Precision Slightly Lower Than Baseline
            <span className="text-amber-700"> (While Recall is Significantly Higher)</span>?
          </h3>
        </div>
      </div>

      <div className="px-6 py-6 space-y-6">
        <p className="text-sm text-slate-700 leading-relaxed">
          When reviewing the benchmark tables, one might notice that while <strong>Defect Recall</strong> (flight safety) jumps significantly -- e.g. from{" "}
          <span className="font-mono bg-green-50 text-green-800 px-1.5 py-0.5 rounded border border-green-200 text-xs">78.75%</span> to{" "}
          <span className="font-mono bg-green-50 text-green-800 px-1.5 py-0.5 rounded border border-green-200 text-xs">90.00%</span>{" "}
          on aircraft parts -- the raw binary <strong>Accuracy</strong> and <strong>Precision</strong> appear 2%-3% lower.
        </p>

        <div className="bg-blue-50 border border-blue-200 rounded-lg px-5 py-4">
          <p className="text-sm font-semibold text-blue-900 mb-1">This is neither a bug nor a shortcoming.</p>
          <p className="text-sm text-blue-800 leading-relaxed">It is the <strong>intentional mathematical design of an aerospace fail-safe system.</strong> Here is the engineering explanation:</p>
        </div>

        <div className="border-t border-slate-100" />

        <div className="space-y-3">
          <h4 className="text-sm font-bold text-slate-800 flex items-center gap-2">
            <span className="bg-slate-100 text-slate-600 text-xs font-bold px-2 py-0.5 rounded border border-slate-200">A</span>
            The Asymmetric Risk Profile of Aerospace MRO
          </h4>
          <p className="text-sm text-slate-700 leading-relaxed">In consumer computer vision, a False Positive (false alarm) and a False Negative (missed flaw) are weighted equally. In aerospace engineering, <strong>the costs are completely asymmetric:</strong></p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="bg-red-50 border border-red-200 rounded-lg p-4">
              <p className="text-xs font-bold text-red-800 uppercase tracking-wider mb-1.5">False Negative (Missed Crack)</p>
              <p className="text-sm text-red-700 leading-relaxed">Catastrophic in-flight hull breach or wing failure.</p>
              <p className="mt-2 text-xs font-bold text-red-900 bg-red-100 px-2 py-1 rounded border border-red-200 inline-block">Zero tolerance.</p>
            </div>
            <div className="bg-green-50 border border-green-200 rounded-lg p-4">
              <p className="text-xs font-bold text-green-800 uppercase tracking-wider mb-1.5">False Positive (False Alarm)</p>
              <p className="text-sm text-green-700 leading-relaxed">A certified human inspector spends 10 seconds glancing at an inspection tile on a tablet.</p>
              <p className="mt-2 text-xs font-bold text-green-900 bg-green-100 px-2 py-1 rounded border border-green-200 inline-block">Negligible cost.</p>
            </div>
          </div>
          <p className="text-sm text-slate-600 leading-relaxed">The Fuzzy Inference System (FIS) is intentionally constructed with an <strong>asymmetric safety bias</strong>: whenever there is ambiguity (e.g. surface glare, lighting reflections, rivet seams, or subtle scratch textures), it refuses to auto-clear the tile and flags it for <span className="font-semibold text-amber-700">YELLOW (Human Review)</span>.</p>
        </div>

        <div className="border-t border-slate-100" />

        <div className="space-y-3">
          <h4 className="text-sm font-bold text-slate-800 flex items-center gap-2">
            <span className="bg-slate-100 text-slate-600 text-xs font-bold px-2 py-0.5 rounded border border-slate-200">B</span>
            The Binary Projection Penalty in Evaluation
          </h4>
          <p className="text-sm text-slate-700 leading-relaxed">Our hybrid pipeline is a <strong>3-tier triage system</strong> (GREEN, YELLOW, RED), but standard benchmark scripts convert its decisions into a rigid 2x2 binary confusion matrix for head-to-head comparison with the baseline:</p>

          <div className="grid grid-cols-3 gap-2">
            {[
              { band: "GREEN", label: "Auto-Clear", arrow: "0", note: "Benign", cls: "bg-green-50 border-green-200 text-green-800" },
              { band: "YELLOW", label: "Human Review", arrow: "1", note: "Defect / Flagged", cls: "bg-yellow-50 border-yellow-200 text-yellow-800" },
              { band: "RED", label: "Escalated", arrow: "1", note: "Defect", cls: "bg-red-50 border-red-200 text-red-800" },
            ].map(({ band, label, arrow, note, cls }) => (
              <div key={band} className={`rounded-lg border p-3 text-center space-y-1 ${cls}`}>
                <p className="font-bold text-xs">{band}</p>
                <p className="text-[10px] text-slate-500">{label}</p>
                <p className="text-lg font-mono font-bold">to {arrow}</p>
                <p className="text-[10px] italic">{note}</p>
              </div>
            ))}
          </div>

          <ul className="space-y-2 pl-1">
            <li className="flex items-start gap-2">
              <span className="mt-1.5 shrink-0 w-1.5 h-1.5 rounded-full bg-blue-500" />
              <p className="text-sm text-slate-700 leading-relaxed"><strong>Defect Recall Surges:</strong> Borderline defects that the baseline CNN missed (softmax confidence between <span className="font-mono bg-slate-100 px-1 rounded text-xs">0.20</span> and <span className="font-mono bg-slate-100 px-1 rounded text-xs">0.45</span>) get captured by fuzzy rules (Rule R2, R3, R4) and routed to YELLOW.</p>
            </li>
            <li className="flex items-start gap-2">
              <span className="mt-1.5 shrink-0 w-1.5 h-1.5 rounded-full bg-rose-400" />
              <p className="text-sm text-slate-700 leading-relaxed"><strong>Raw Precision and Accuracy Take a Mathematical Hit:</strong> Benign panels with surface features (rivets, seamlines, lighting transitions) that trigger YELLOW are mathematically counted as "False Positives" in a standard 2x2 table, even though the system never declared them broken -- it simply asked a human to verify them.</p>
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}

// ─── Session Breakdown Table ──────────────────────────────────────────────────

function SessionBreakdownTable({ rows, loading }) {
  if (loading) return (
    <div className="bg-white border border-slate-200 rounded-xl p-8 flex items-center justify-center shadow-sm">
      <Loader2 size={20} className="text-blue-500 animate-spin mr-2" />
      <span className="text-sm text-slate-500">Loading session history...</span>
    </div>
  );
  if (!rows || rows.length === 0) return (
    <div className="bg-white border border-slate-200 rounded-xl p-8 text-center shadow-sm">
      <p className="text-sm text-slate-400">No sessions recorded yet. Upload images on the Triage Board to get started.</p>
    </div>
  );
  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
      <div className="px-6 py-4 border-b border-slate-100">
        <h3 className="text-base font-semibold text-slate-800">Session-by-Session Breakdown</h3>
        <p className="text-xs text-slate-500 mt-0.5">Each row represents one inspection session. Newest first.</p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50 text-xs text-slate-500 uppercase tracking-wide">
              {["Session", "Date", "Total", "Auto-Cleared", "Human Review", "Defect", "Reviewed"].map(h => (
                <th key={h} className="px-4 py-3 text-left font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => {
              const reviewed = row.benign + row.defect;
              const reviewPct = row.total > 0 ? Math.round((reviewed / row.total) * 100) : 0;
              return (
                <tr key={row.sessionId} className={`border-t border-slate-100 ${i % 2 === 1 ? "bg-slate-50/40" : ""}`}>
                  <td className="px-4 py-3"><span className="text-xs font-semibold text-blue-700 bg-blue-50 border border-blue-200 px-2 py-0.5 rounded-full">{row.label}</span></td>
                  <td className="px-4 py-3 text-xs text-slate-500">{new Date(row.createdAt).toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" })}</td>
                  <td className="px-4 py-3 font-mono font-bold text-slate-700">{row.total}</td>
                  <td className="px-4 py-3"><span className="font-mono font-semibold text-green-700">{row.green}</span><span className="text-xs text-slate-400 ml-1">({row.total > 0 ? Math.round((row.green / row.total) * 100) : 0}%)</span></td>
                  <td className="px-4 py-3"><span className="font-mono font-semibold text-yellow-700">{row.yellow}</span><span className="text-xs text-slate-400 ml-1">({row.total > 0 ? Math.round((row.yellow / row.total) * 100) : 0}%)</span></td>
                  <td className="px-4 py-3"><span className="font-mono font-semibold text-red-700">{row.red}</span><span className="text-xs text-slate-400 ml-1">({row.total > 0 ? Math.round((row.red / row.total) * 100) : 0}%)</span></td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-1.5 bg-slate-100 rounded-full overflow-hidden w-16">
                        <div className="h-1.5 bg-blue-500 rounded-full" style={{ width: `${reviewPct}%` }} />
                      </div>
                      <span className="text-xs font-mono text-slate-600">{reviewPct}%</span>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
          {rows.length > 1 && (() => {
            const totals = rows.reduce((acc, r) => ({ total: acc.total + r.total, green: acc.green + r.green, yellow: acc.yellow + r.yellow, red: acc.red + r.red }), { total: 0, green: 0, yellow: 0, red: 0 });
            return (
              <tfoot>
                <tr className="border-t-2 border-slate-200 bg-slate-50 font-semibold">
                  <td className="px-4 py-3 text-xs text-slate-600 uppercase">All Sessions</td>
                  <td className="px-4 py-3 text-xs text-slate-400">{rows.length} sessions</td>
                  <td className="px-4 py-3 font-mono font-bold text-slate-800">{totals.total}</td>
                  <td className="px-4 py-3 font-mono font-bold text-green-700">{totals.green}</td>
                  <td className="px-4 py-3 font-mono font-bold text-yellow-700">{totals.yellow}</td>
                  <td className="px-4 py-3 font-mono font-bold text-red-700">{totals.red}</td>
                  <td className="px-4 py-3 text-xs text-slate-400">-</td>
                </tr>
              </tfoot>
            );
          })()}
        </table>
      </div>
    </div>
  );
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function Metrics({ refreshKey = 0 }) {
  const [liveMetrics, setLiveMetrics] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [sessionRows, setSessionRows] = useState([]);
  const [sessionLoading, setSessionLoading] = useState(false);

  async function loadMetrics() {
    setMetricsLoading(true);
    setSessionLoading(true);
    try {
      const [metrics, sessions] = await Promise.all([fetchMetrics(), fetchSessionMetrics()]);
      setLiveMetrics(metrics);
      setSessionRows(sessions);
    } catch (err) {
      console.warn("Could not fetch metrics:", err.message);
    } finally {
      setMetricsLoading(false);
      setSessionLoading(false);
    }
  }

  useEffect(() => { loadMetrics(); }, [refreshKey]);

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-xl font-bold text-slate-800">Benchmark Metrics</h1>
        <p className="text-sm text-slate-500 mt-0.5">Performance validation across aircraft surface and NEU industrial defect datasets</p>
      </div>

      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Core Achievements</h2>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {HERO_STATS.map(stat => <HeroStatCard key={stat.label} stat={stat} />)}
        </div>
      </div>

      <AsymmetricRiskCallout />

      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Dataset Comparison</h2>
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
          <DatasetCard
            title="NEU Industrial Defect Dataset"
            subtitle="6 surface defect categories -- 98 test images"
            barData={NEU_BAR_DATA}
            pieData={NEU_PIE_DATA}
          />
          <DatasetCard
            title="Aircraft Surface Dataset"
            subtitle="Baseline CNN vs Hybrid (CNN + Mamdani FIS) -- 160 test images"
            barData={AIRCRAFT_BAR_DATA}
            pieData={AIRCRAFT_PIE_DATA}
          />
        </div>
      </div>

      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Performance Trade-off Analysis</h2>
        <WhyLowerExplanation />
      </div>

      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Live Global Totals</h2>
        <LiveMetricsPanel metrics={liveMetrics} loading={metricsLoading} onRefresh={loadMetrics} />
      </div>

      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Session History</h2>
        <SessionBreakdownTable rows={sessionRows} loading={sessionLoading} />
      </div>
    </div>
  );
}
