import { useState, useCallback } from 'react';
import { Plane, BarChart3, Menu, X } from 'lucide-react';
import TriageBoard from './components/TriageBoard';
import Metrics from './components/Metrics';
import { createSession } from './api';

const NAV_ITEMS = [
  { id: 'triage',  label: 'Inspection Triage', icon: Plane },
  { id: 'metrics', label: 'Benchmark Metrics',  icon: BarChart3 },
];

export default function App() {
  const [activePage, setActivePage] = useState('triage');
  const [mobileOpen, setMobileOpen] = useState(false);

  // ── Session state lifted here so it survives tab switches ──────────────────
  const [session, setSession]          = useState(null); // { session_id, label }
  const [creatingSession, setCreating] = useState(false);

  // Triage board items also lifted so they survive tab switches
  const [triageItems, setTriageItems]  = useState([]);

  // Metrics refresh trigger — incremented whenever we navigate to metrics tab
  // or when triage items change, so Metrics auto-refreshes
  const [metricsKey, setMetricsKey] = useState(0);

  const handleCreateSession = useCallback(async () => {
    setCreating(true);
    try {
      const newSession = await createSession();
      setSession(newSession);
      setTriageItems([]); // Clear the board only on explicit "New Session"
    } catch (err) {
      alert(`Failed to create session: ${err?.response?.data?.error || err.message}`);
    } finally {
      setCreating(false);
    }
  }, []);

  function handleNavChange(id) {
    setActivePage(id);
    // Refresh metrics whenever the user switches to the metrics tab
    if (id === 'metrics') setMetricsKey(k => k + 1);
    setMobileOpen(false);
  }

  // Called by TriageBoard when new items arrive — also triggers a metrics refresh
  const addTriageItems = useCallback((newItems) => {
    setTriageItems(prev => {
      const map = new Map(prev.map(i => [i.inspection_id, i]));
      newItems.forEach(i => map.set(i.inspection_id, i));
      return [...map.values()];
    });
    // Live-refresh the metrics panel so it reflects the new upload
    setMetricsKey(k => k + 1);
  }, []);

  const handleDecision = useCallback((inspectionId, newStatus) => {
    setTriageItems(prev =>
      prev.map(i => i.inspection_id === inspectionId ? { ...i, human_review_status: newStatus } : i)
    );
    setMetricsKey(k => k + 1); // refresh metrics on every human override too
  }, []);

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      {/* ── Top Navigation Bar ── */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30 shadow-sm">
        <div className="max-w-screen-xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">

          {/* Brand */}
          <div className="flex items-center gap-3">
            <div className="bg-blue-600 text-white rounded-lg p-1.5">
              <Plane size={20} strokeWidth={2} />
            </div>
            <div className="leading-tight">
              <p className="text-sm font-bold text-slate-800 tracking-tight">
                Neuro-Fuzzy Aero-Inspector
              </p>
              <p className="text-[10px] text-slate-500 uppercase tracking-widest font-medium">
                Team Hikari · Edge AI
              </p>
            </div>
          </div>

          {/* Desktop nav */}
          <nav className="hidden sm:flex items-center gap-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => handleNavChange(id)}
                className={[
                  'flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors',
                  activePage === id
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-slate-600 hover:bg-slate-100',
                ].join(' ')}
              >
                <Icon size={16} />
                {label}
              </button>
            ))}
          </nav>

          {/* Mobile hamburger */}
          <button
            className="sm:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100"
            onClick={() => setMobileOpen(v => !v)}
          >
            {mobileOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>

        {/* Mobile nav dropdown */}
        {mobileOpen && (
          <div className="sm:hidden border-t border-slate-100 bg-white px-4 pb-3">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => handleNavChange(id)}
                className={[
                  'w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium mt-1 transition-colors',
                  activePage === id
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-slate-700 hover:bg-slate-50',
                ].join(' ')}
              >
                <Icon size={16} />
                {label}
              </button>
            ))}
          </div>
        )}
      </header>

      {/* ── Page Content ──
          Both pages are ALWAYS mounted but only one is visible.
          This preserves all component state (scroll position, open modals, etc.)
          across tab switches without losing anything. ── */}
      <main className="flex-1 max-w-screen-xl w-full mx-auto px-4 sm:px-6 py-8">

        {/* Triage Board — hidden via CSS, never unmounted */}
        <div className={activePage === 'triage' ? '' : 'hidden'}>
          <TriageBoard
            session={session}
            creatingSession={creatingSession}
            onCreateSession={handleCreateSession}
            items={triageItems}
            onAddItems={addTriageItems}
            onDecision={handleDecision}
          />
        </div>

        {/* Metrics — hidden via CSS, never unmounted; refreshKey forces re-fetch */}
        <div className={activePage === 'metrics' ? '' : 'hidden'}>
          <Metrics refreshKey={metricsKey} />
        </div>

      </main>

      {/* ── Footer ── */}
      <footer className="bg-white border-t border-slate-200 py-4 text-center text-xs text-slate-400">
        Neuro-Fuzzy Aero-Inspector · Team Hikari · TATA Innovent Hackathon 2026
      </footer>
    </div>
  );
}
