import { useEffect, useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, Cell,
} from 'recharts';
import {
  Target, Zap, Users, AlertCircle, TrendingDown,
  CheckCircle2, Info, RefreshCw, Loader2,
} from 'lucide-react';
import { fetchMetrics, fetchSessionMetrics } from '../api';

// ─── Static benchmark data ─────────────────────────────────────────────────────

const AIRCRAFT_BENCHMARK = [
  { metric: 'False Negative Rate (FNR)', baseline: 21.25, hybrid: 10.00 },
  { metric: 'False Positive Rate (FPR)', baseline: 5.00,  hybrid: 8.75  },
  { metric: 'Accuracy',                  baseline: 86.88, hybrid: 90.63 },
  { metric: 'Defect Recall',             baseline: 78.75, hybrid: 90.00 },
];

const NEU_BENCHMARK = [
  { metric: 'False Negative Rate (FNR)', baseline: 0.00,  hybrid: 0.00  },
  { metric: 'False Positive Rate (FPR)', baseline: 0.00,  hybrid: 0.00  },
  { metric: 'Accuracy',                  baseline: 100.0, hybrid: 100.0 },
  { metric: 'Defect Recall',             baseline: 100.0, hybrid: 100.0 },
];

const HERO_STATS = [
  {
    value: '90.00%',
    label: 'Defect Recall',
    sub: 'Aircraft Dataset (Hybrid CNN+FIS)',
    icon: Target,
    color: 'text-blue-700',
    bg: 'bg-blue-50',
    border: 'border-blue-200',
  },
  {
    value: '0%',
    label: 'Escapes on NEU Dataset',
    sub: 'Zero missed defects across 6 surface classes',
    icon: CheckCircle2,
    color: 'text-green-700',
    bg: 'bg-green-50',
    border: 'border-green-200',
  },
  {
    value: '31.9%',
    label: 'Mechanic Labor Saved',
    sub: 'Aircraft Dataset auto-clear rate',
    icon: Users,
    color: 'text-amber-700',
    bg: 'bg-amber-50',
    border: 'border-amber-200',
  },
  {
    value: '41.8%',
    label: 'Labor Saved on NEU',
    sub: '100% recall maintained, zero escapes',
    icon: Zap,
    color: 'text-purple-700',
    bg: 'bg-purple-50',
    border: 'border-purple-200',
  },
];

// ─── Sub-components ────────────────────────────────────────────────────────────

function HeroStatCard({ stat }) {
  const Icon = stat.icon;
  return (
    <div className={`stat-card border ${stat.border} ${stat.bg}`}>
      <div className="flex items-start justify-between">
        <div className={`p-2 rounded-lg ${stat.bg} border ${stat.border}`}>
          <Icon size={18} className={stat.color} />
        </div>
      </div>
      <p className={`text-3xl font-bold mt-3 ${stat.color} tracking-tight`}>{stat.value}</p>
      <p className="text-sm font-semibold text-slate-700">{stat.label}</p>
      <p className="text-xs text-slate-500">{stat.sub}</p>
    </div>
  );
}

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-white border border-slate-200 rounded-lg shadow-md px-3 py-2 text-xs">
      <p className="font-semibold text-slate-700 mb-1">{label}</p>
      {payload.map(p => (
        <p key={p.name} style={{ color: p.color }}>
          {p.name}: <strong>{p.value.toFixed(2)}%</strong>
        </p>
      ))}
    </div>
  );
};

function BenchmarkChart({ title, subtitle, data, datasetKey }) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm p-6">
      <div className="mb-4">
        <h3 className="text-base font-semibold text-slate-800">{title}</h3>
        <p className="text-xs text-slate-500">{subtitle}</p>
      </div>
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }} barGap={6}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
          <XAxis
            dataKey="metric"
            tick={{ fontSize: 10, fill: '#64748b' }}
            tickLine={false}
            axisLine={false}
            interval={0}
            width={60}
          />
          <YAxis
            tick={{ fontSize: 10, fill: '#64748b' }}
            tickLine={false}
            axisLine={false}
            tickFormatter={v => `${v}%`}
            domain={[0, 110]}
          />
          <Tooltip content={<CustomTooltip />} />
          <Legend
            iconType="circle"
            iconSize={8}
            wrapperStyle={{ fontSize: 11, paddingTop: 8 }}
          />
          <Bar dataKey="baseline" name="Baseline (Binary CNN)" fill="#94a3b8" radius={[4, 4, 0, 0]} maxBarSize={32} />
          <Bar dataKey="hybrid"   name="Hybrid (CNN + FIS)"   fill="#2563eb" radius={[4, 4, 0, 0]} maxBarSize={32} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function LiveMetricsPanel({ metrics, loading, onRefresh }) {
  if (loading) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm p-6 flex items-center justify-center h-40">
        <Loader2 size={24} className="animate-spin text-blue-500" />
      </div>
    );
  }
  if (!metrics) return null;

  const { total_inspections, triage_counts, human_review_counts, derived } = metrics;

  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-base font-semibold text-slate-800">Live Session Metrics</h3>
          <p className="text-xs text-slate-500">From your current backend session (in-memory)</p>
        </div>
        <button onClick={onRefresh} className="btn-ghost text-xs py-1.5">
          <RefreshCw size={13} />
          Refresh
        </button>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {[
          { label: 'Inspected',      value: total_inspections, cls: 'text-slate-800' },
          { label: '🟢 Auto-Clear',  value: triage_counts?.GREEN  || 0, cls: 'text-green-700' },
          { label: '🟡 Review Queue',value: triage_counts?.YELLOW || 0, cls: 'text-yellow-700' },
          { label: '🔴 Critical',    value: triage_counts?.RED    || 0, cls: 'text-red-700' },
        ].map(({ label, value, cls }) => (
          <div key={label} className="bg-slate-50 rounded-lg p-3 text-center border border-slate-100">
            <p className={`text-2xl font-bold ${cls}`}>{value}</p>
            <p className="text-[11px] text-slate-500 mt-0.5">{label}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-3 gap-3 pt-1">
        {[
          { label: 'Auto-Clear Rate',   value: `${derived?.auto_clear_pct ?? 0}%`,   icon: CheckCircle2,  cls: 'text-green-600' },
          { label: 'Override Rate',     value: `${derived?.override_rate_pct ?? 0}%`, icon: Users,         cls: 'text-blue-600'  },
          { label: 'Escalation Rate',   value: `${derived?.escalation_pct ?? 0}%`,    icon: TrendingDown,  cls: 'text-red-600'   },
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

function AsymmetricRiskCallout() {
  return (
    <div className="bg-blue-50 border border-blue-200 rounded-xl p-6 flex gap-4">
      <div className="shrink-0 mt-0.5">
        <div className="bg-blue-100 rounded-lg p-2">
          <AlertCircle size={20} className="text-blue-700" />
        </div>
      </div>
      <div className="space-y-2">
        <h3 className="text-base font-semibold text-blue-900">
          The Overconfidence Trap — Why Asymmetric Risk Matters
        </h3>
        <p className="text-sm text-blue-800 leading-relaxed">
          Traditional binary classifiers are trained to maximise overall accuracy. In aerospace inspection,
          this creates a dangerous failure mode: a model that is 95% accurate can still <strong>miss 1-in-20
          structural cracks</strong> — with catastrophic consequences.
        </p>
        <p className="text-sm text-blue-800 leading-relaxed">
          Our hybrid CNN + Mamdani FIS architecture deliberately introduces <strong>ambiguity awareness</strong>.
          When the CNN is highly confident but texture variance is low (classic paint-scratch trap, Rule R4),
          the FIS downgrades the verdict to <span className="font-semibold text-amber-700">YELLOW</span> and
          routes the decision to a certified mechanic — rather than forcing a binary guess.
        </p>
        <div className="flex flex-wrap gap-2 pt-1">
          {[
            ['🟢 GREEN', 'FIS score < 30', 'bg-green-100 text-green-800 border-green-200'],
            ['🟡 YELLOW', '30 ≤ score < 70 · Human review', 'bg-yellow-100 text-yellow-800 border-yellow-200'],
            ['🔴 RED', 'score ≥ 70 · Ground aircraft', 'bg-red-100 text-red-800 border-red-200'],
          ].map(([band, rule, cls]) => (
            <span key={band} className={`text-xs font-medium px-2.5 py-1 rounded-full border ${cls}`}>
              <strong>{band}:</strong> {rule}
            </span>
          ))}
        </div>
        <p className="text-xs text-blue-600 italic pt-1">
          <Info size={11} className="inline mr-1" />
          In aerospace, catching 100% of flaws (recall) always outweighs minimising false positives.
          A missed crack grounds a flight; an extra mechanic check costs minutes.
        </p>
      </div>
    </div>
  );
}

function BenchmarkTable() {
  const rows = [
    { dataset: 'Aircraft Surface Dataset', model: 'Baseline (Binary CNN)',    fnr: '21.25%', recall: '78.75%', labor: 'N/A',   note: '' },
    { dataset: 'Aircraft Surface Dataset', model: 'Hybrid (CNN + FIS)',       fnr: '10.00%', recall: '90.00%', labor: '31.9%', note: '↓ 52.9% fewer escapes' },
    { dataset: 'NEU Surface Defect',       model: 'Baseline (Binary CNN)',    fnr: '0.00%',  recall: '100%',   labor: 'N/A',   note: '' },
    { dataset: 'NEU Surface Defect',       model: 'Hybrid (CNN + FIS)',       fnr: '0.00%',  recall: '100%',   labor: '41.8%', note: 'Zero escapes maintained' },
  ];

  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
      <div className="px-6 py-4 border-b border-slate-100">
        <h3 className="text-base font-semibold text-slate-800">Detailed Benchmark Results</h3>
        <p className="text-xs text-slate-500 mt-0.5">FNR = False Negative Rate (missed defects). Lower is better for safety-critical systems.</p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50 text-xs text-slate-500 uppercase tracking-wide">
              {['Dataset', 'Model', 'FNR ↓', 'Defect Recall ↑', 'Labor Saved', 'Notes'].map(h => (
                <th key={h} className="px-4 py-3 text-left font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className={`border-t border-slate-100 ${i % 2 === 1 ? 'bg-slate-50/50' : ''}`}>
                <td className="px-4 py-3 text-slate-700 font-medium text-xs">{r.dataset}</td>
                <td className="px-4 py-3">
                  <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                    r.model.includes('Hybrid')
                      ? 'bg-blue-100 text-blue-800'
                      : 'bg-slate-100 text-slate-600'
                  }`}>{r.model}</span>
                </td>
                <td className={`px-4 py-3 font-mono font-semibold ${r.fnr === '0.00%' ? 'text-green-700' : 'text-red-600'}`}>{r.fnr}</td>
                <td className="px-4 py-3 font-mono font-semibold text-blue-700">{r.recall}</td>
                <td className="px-4 py-3 font-mono text-amber-700 font-semibold">{r.labor || '—'}</td>
                <td className="px-4 py-3 text-xs text-slate-500 italic">{r.note || '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ─── Session Breakdown Table ──────────────────────────────────────────────────

function SessionBreakdownTable({ rows, loading }) {
  if (loading) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-8 flex items-center justify-center shadow-sm">
        <Loader2 size={20} className="text-blue-500 animate-spin mr-2" />
        <span className="text-sm text-slate-500">Loading session history…</span>
      </div>
    );
  }

  if (!rows || rows.length === 0) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-8 text-center shadow-sm">
        <p className="text-sm text-slate-400">No sessions recorded yet. Upload images on the Triage Board to get started.</p>
      </div>
    );
  }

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
              {['Session', 'Date', 'Total', 'Auto-Cleared', 'Human Review', 'Defect', 'Reviewed'].map(h => (
                <th key={h} className="px-4 py-3 text-left font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => {
              const reviewed = row.benign + row.defect;
              const reviewPct = row.total > 0 ? Math.round((reviewed / row.total) * 100) : 0;
              return (
                <tr key={row.sessionId} className={`border-t border-slate-100 ${i % 2 === 1 ? 'bg-slate-50/40' : ''}`}>
                  <td className="px-4 py-3">
                    <span className="text-xs font-semibold text-blue-700 bg-blue-50 border border-blue-200 px-2 py-0.5 rounded-full">
                      {row.label}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-xs text-slate-500">
                    {new Date(row.createdAt).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })}
                  </td>
                  <td className="px-4 py-3 font-mono font-bold text-slate-700">{row.total}</td>
                  <td className="px-4 py-3">
                    <span className="font-mono font-semibold text-green-700">{row.green}</span>
                    <span className="text-xs text-slate-400 ml-1">({row.total > 0 ? Math.round((row.green/row.total)*100) : 0}%)</span>
                  </td>
                  <td className="px-4 py-3">
                    <span className="font-mono font-semibold text-yellow-700">{row.yellow}</span>
                    <span className="text-xs text-slate-400 ml-1">({row.total > 0 ? Math.round((row.yellow/row.total)*100) : 0}%)</span>
                  </td>
                  <td className="px-4 py-3">
                    <span className="font-mono font-semibold text-red-700">{row.red}</span>
                    <span className="text-xs text-slate-400 ml-1">({row.total > 0 ? Math.round((row.red/row.total)*100) : 0}%)</span>
                  </td>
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
          {/* Global totals footer */}
          {rows.length > 1 && (() => {
            const totals = rows.reduce((acc, r) => ({
              total: acc.total + r.total,
              green: acc.green + r.green,
              yellow: acc.yellow + r.yellow,
              red: acc.red + r.red,
            }), { total: 0, green: 0, yellow: 0, red: 0 });
            return (
              <tfoot>
                <tr className="border-t-2 border-slate-200 bg-slate-50 font-semibold">
                  <td className="px-4 py-3 text-xs text-slate-600 uppercase">All Sessions</td>
                  <td className="px-4 py-3 text-xs text-slate-400">{rows.length} sessions</td>
                  <td className="px-4 py-3 font-mono font-bold text-slate-800">{totals.total}</td>
                  <td className="px-4 py-3 font-mono font-bold text-green-700">{totals.green}</td>
                  <td className="px-4 py-3 font-mono font-bold text-yellow-700">{totals.yellow}</td>
                  <td className="px-4 py-3 font-mono font-bold text-red-700">{totals.red}</td>
                  <td className="px-4 py-3 text-xs text-slate-400">—</td>
                </tr>
              </tfoot>
            );
          })()}
        </table>
      </div>
    </div>
  );
}

// ─── Main Metrics Page ────────────────────────────────────────────────────────

export default function Metrics({ refreshKey = 0 }) {
  const [liveMetrics, setLiveMetrics]       = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [sessionRows, setSessionRows]       = useState([]);
  const [sessionLoading, setSessionLoading] = useState(false);

  async function loadMetrics() {
    setMetricsLoading(true);
    setSessionLoading(true);
    try {
      const [metrics, sessions] = await Promise.all([fetchMetrics(), fetchSessionMetrics()]);
      setLiveMetrics(metrics);
      setSessionRows(sessions);
    } catch (err) {
      console.warn('Could not fetch metrics:', err.message);
    } finally {
      setMetricsLoading(false);
      setSessionLoading(false);
    }
  }

  // Re-fetch whenever refreshKey changes (tab switch or new upload)
  useEffect(() => { loadMetrics(); }, [refreshKey]);

  return (
    <div className="space-y-8">
      {/* Page header */}
      <div>
        <h1 className="text-xl font-bold text-slate-800">Benchmark Metrics</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Performance validation across aircraft surface and NEU industrial defect datasets
        </p>
      </div>

      {/* Hero stat cards */}
      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Core Achievements</h2>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {HERO_STATS.map(stat => <HeroStatCard key={stat.label} stat={stat} />)}
        </div>
      </div>

      {/* Asymmetric Risk explanation */}
      <AsymmetricRiskCallout />

      {/* Charts */}
      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Dataset Comparison</h2>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <BenchmarkChart
            title="Aircraft Surface Dataset"
            subtitle="Baseline CNN vs Hybrid (CNN + Mamdani FIS) — 160 test images"
            data={AIRCRAFT_BENCHMARK}
            datasetKey="aircraft"
          />
          <BenchmarkChart
            title="NEU Industrial Defect Dataset"
            subtitle="Baseline CNN vs Hybrid — 6 surface defect categories"
            data={NEU_BENCHMARK}
            datasetKey="neu"
          />
        </div>
      </div>

      {/* Detailed table */}
      <BenchmarkTable />

      {/* Live session metrics */}
      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Live Global Totals</h2>
        <LiveMetricsPanel
          metrics={liveMetrics}
          loading={metricsLoading}
          onRefresh={loadMetrics}
        />
      </div>

      {/* Session-by-session breakdown */}
      <div>
        <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-widest mb-3">Session History</h2>
        <SessionBreakdownTable rows={sessionRows} loading={sessionLoading} />
      </div>
    </div>
  );
}
