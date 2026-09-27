import { useState } from 'react';
import { Plane, BarChart3, Menu, X } from 'lucide-react';
import TriageBoard from './components/TriageBoard';
import Metrics from './components/Metrics';

const NAV_ITEMS = [
  { id: 'triage',  label: 'Inspection Triage', icon: Plane },
  { id: 'metrics', label: 'Benchmark Metrics',  icon: BarChart3 },
];

export default function App() {
  const [activePage, setActivePage] = useState('triage');
  const [mobileOpen, setMobileOpen] = useState(false);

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
                onClick={() => setActivePage(id)}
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
                onClick={() => { setActivePage(id); setMobileOpen(false); }}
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

      {/* ── Page Content ── */}
      <main className="flex-1 max-w-screen-xl w-full mx-auto px-4 sm:px-6 py-8">
        {activePage === 'triage'  && <TriageBoard />}
        {activePage === 'metrics' && <Metrics />}
      </main>

      {/* ── Footer ── */}
      <footer className="bg-white border-t border-slate-200 py-4 text-center text-xs text-slate-400">
        Neuro-Fuzzy Aero-Inspector · Team Hikari · TATA Innovent Hackathon 2026
      </footer>
    </div>
  );
}
