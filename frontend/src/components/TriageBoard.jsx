import { useRef, useState, useCallback } from 'react';
import {
  UploadCloud, Image as ImageIcon, Archive, CheckCircle2,
  AlertTriangle, ShieldAlert, X, Loader2, Eye,
  ThumbsUp, AlertOctagon, ChevronDown,
} from 'lucide-react';
import { inspectSingle, inspectBatch, overrideTriage } from '../api';

// ─── Helpers ─────────────────────────────────────────────────────────────────

const COLUMNS = [
  {
    id: 'GREEN',
    label: 'Auto-Cleared',
    sublabel: 'Benign surfaces — no defects detected',
    headerClass: 'bg-green-50 border-green-200',
    titleClass: 'text-green-800',
    icon: CheckCircle2,
    iconClass: 'text-green-500',
    badge: 'badge-green',
    emptyMsg: 'No images auto-cleared yet',
  },
  {
    id: 'YELLOW',
    label: 'Human Review',
    sublabel: 'Ambiguous signal — mechanic decision required',
    headerClass: 'bg-yellow-50 border-yellow-200',
    titleClass: 'text-yellow-800',
    icon: AlertTriangle,
    iconClass: 'text-yellow-500',
    badge: 'badge-yellow',
    emptyMsg: 'No images pending review',
  },
  {
    id: 'RED',
    label: 'Critical Escalation',
    sublabel: 'High-severity defect — ground aircraft',
    headerClass: 'bg-red-50 border-red-200',
    titleClass: 'text-red-800',
    icon: ShieldAlert,
    iconClass: 'text-red-500',
    badge: 'badge-red',
    emptyMsg: 'No critical defects detected',
  },
];

function MetricBar({ label, value, max = 1, color = 'bg-blue-500' }) {
  const pct = Math.min((value / max) * 100, 100).toFixed(0);
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-xs text-slate-600">
        <span>{label}</span>
        <span className="font-mono font-semibold">{typeof value === 'number' ? value.toFixed(4) : value}</span>
      </div>
      <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
        <div className={`${color} h-2 rounded-full transition-all duration-500`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

// ─── Human-in-the-loop Modal ──────────────────────────────────────────────────

function ReviewModal({ item, onClose, onDecision }) {
  const [loading, setLoading] = useState(false);
  const [note, setNote] = useState('');

  async function decide(status) {
    setLoading(true);
    try {
      // db_inspection_id is the actual key stored in the mock DB (bare filename).
      // inspection_id may have a batchId:: prefix for React deduplication — do NOT use it here.
      const dbId = item.db_inspection_id || item.inspection_id;
      await overrideTriage(dbId, item.batch_id, status, note);
      onDecision(item.inspection_id, status); // use the React key for state update
    } catch (err) {
      console.error('Override failed:', err);
      alert(`Override failed: ${err?.response?.data?.error || err.message}`);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/40 backdrop-blur-sm">
      <div className="bg-white rounded-2xl shadow-xl w-full max-w-lg border border-slate-200 overflow-hidden">

        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-100">
          <div>
            <h2 className="text-base font-semibold text-slate-800">Mechanic Review</h2>
            <p className="text-xs text-slate-500 mt-0.5 font-mono truncate max-w-xs">
              {item.display_name || item.db_inspection_id || item.inspection_id}
            </p>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-slate-100 text-slate-400">
            <X size={18} />
          </button>
        </div>

        {/* Image */}
        <div className="bg-slate-100 flex items-center justify-center h-48">
          {item.previewUrl ? (
            <img src={item.previewUrl} alt="Surface patch" className="h-full w-full object-cover" />
          ) : (
            <div className="flex flex-col items-center gap-2 text-slate-400">
              <ImageIcon size={36} />
              <span className="text-xs">Preview unavailable</span>
            </div>
          )}
        </div>

        {/* AI Metrics */}
        <div className="px-6 py-4 space-y-3 border-b border-slate-100">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">AI Analysis</p>
          <MetricBar label="CNN Defect Confidence" value={item.cnn_confidence} max={1} color="bg-blue-500" />
          <MetricBar label="Texture Variance" value={item.texture_variance} max={1} color="bg-amber-400" />
          <MetricBar label="FIS Severity Score" value={item.severity_score} max={100} color="bg-red-400" />
          <div className="flex items-center gap-2 pt-1">
            <span className="badge-yellow"><AlertTriangle size={10} /> YELLOW — Ambiguous</span>
            <span className="text-xs text-slate-500">Awaiting mechanic judgement</span>
          </div>
        </div>

        {/* Reviewer note */}
        <div className="px-6 pt-4">
          <label className="text-xs font-medium text-slate-600 block mb-1">
            Reviewer Note <span className="text-slate-400">(optional)</span>
          </label>
          <input
            type="text"
            placeholder="e.g. hairline scratch on fuselage rib 3"
            value={note}
            onChange={e => setNote(e.target.value)}
            className="w-full border border-slate-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-200"
          />
        </div>

        {/* Actions */}
        <div className="flex gap-3 px-6 py-5">
          <button
            onClick={() => decide('Benign')}
            disabled={loading}
            className="btn-success flex-1"
          >
            {loading ? <Loader2 size={15} className="animate-spin" /> : <ThumbsUp size={15} />}
            Mark as Benign Scratch
          </button>
          <button
            onClick={() => decide('Defect')}
            disabled={loading}
            className="btn-danger flex-1"
          >
            {loading ? <Loader2 size={15} className="animate-spin" /> : <AlertOctagon size={15} />}
            Escalate to Defect
          </button>
        </div>
      </div>
    </div>
  );
}

// ─── Thumbnail Card ───────────────────────────────────────────────────────────

function ThumbnailCard({ item, column, onClickYellow }) {
  const isYellow = column.id === 'YELLOW';
  const isReviewed = item.human_review_status !== 'Pending';

  return (
    <div
      className={[
        'bg-white border border-slate-200 rounded-lg overflow-hidden shadow-sm',
        isYellow && !isReviewed ? 'cursor-pointer hover:border-yellow-400 hover:shadow-md transition-all' : '',
        isReviewed ? 'opacity-70' : '',
      ].join(' ')}
      onClick={isYellow && !isReviewed ? () => onClickYellow(item) : undefined}
    >
      {/* Thumbnail */}
      <div className="bg-slate-100 h-28 flex items-center justify-center relative">
        {item.previewUrl ? (
          <img src={item.previewUrl} alt="" className="h-full w-full object-cover" />
        ) : (
          <ImageIcon size={28} className="text-slate-300" />
        )}
        {isYellow && !isReviewed && (
          <div className="absolute inset-0 bg-yellow-500/0 hover:bg-yellow-500/10 transition-colors flex items-center justify-center">
            <div className="opacity-0 hover:opacity-100 transition-opacity bg-white/90 rounded-full p-1.5">
              <Eye size={14} className="text-yellow-700" />
            </div>
          </div>
        )}
        {isReviewed && (
          <div className="absolute top-1.5 right-1.5">
            <span className={item.human_review_status === 'Benign' ? 'badge-green' : 'badge-red'}>
              {item.human_review_status}
            </span>
          </div>
        )}
      </div>

      {/* Info */}
      <div className="px-2.5 py-2 space-y-1">
        <p className="text-[11px] font-mono text-slate-700 truncate">{item.inspection_id}</p>
        <div className="flex items-center justify-between">
          <span className="text-[10px] text-slate-400">
            Score <span className="font-semibold text-slate-600">{item.severity_score?.toFixed(1)}</span>
          </span>
          <span className="text-[10px] text-slate-400">
            CNN <span className="font-semibold text-slate-600">{(item.cnn_confidence * 100).toFixed(0)}%</span>
          </span>
        </div>
        {isYellow && !isReviewed && (
          <p className="text-[10px] text-yellow-600 font-medium flex items-center gap-1">
            <Eye size={9} /> Click to review
          </p>
        )}
      </div>
    </div>
  );
}

// ─── Kanban Column ────────────────────────────────────────────────────────────

function KanbanColumn({ column, items, onClickYellow }) {
  const Icon = column.icon;
  const [collapsed, setCollapsed] = useState(false);

  return (
    <div className="flex flex-col rounded-xl border border-slate-200 shadow-sm overflow-hidden">
      {/* Column header */}
      <div
        className={`flex items-center justify-between px-4 py-3 border-b ${column.headerClass} cursor-pointer`}
        onClick={() => setCollapsed(v => !v)}
      >
        <div className="flex items-center gap-2">
          <Icon size={16} className={column.iconClass} />
          <div>
            <p className={`text-sm font-semibold ${column.titleClass}`}>{column.label}</p>
            <p className="text-[10px] text-slate-500 hidden sm:block">{column.sublabel}</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className={`${column.badge} text-xs px-2 py-0.5`}>{items.length}</span>
          <ChevronDown size={14} className={`text-slate-400 transition-transform ${collapsed ? '-rotate-90' : ''}`} />
        </div>
      </div>

      {/* Cards grid */}
      {!collapsed && (
        <div className="bg-slate-50 p-3 flex-1 min-h-[12rem]">
          {items.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-full min-h-[10rem] gap-2 text-slate-400">
              <Icon size={28} className="opacity-30" />
              <p className="text-xs">{column.emptyMsg}</p>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-2">
              {items.map(item => (
                <ThumbnailCard
                  key={item.inspection_id}
                  item={item}
                  column={column}
                  onClickYellow={onClickYellow}
                />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ─── Upload Zone ──────────────────────────────────────────────────────────────

function UploadZone({ onResults, loading, setLoading }) {
  const [dragActive, setDragActive] = useState(false);
  const [progress, setProgress] = useState(0);
  const [mode, setMode] = useState('single'); // 'single' | 'batch'
  const inputRef = useRef(null);

  const handleFiles = useCallback(async (files) => {
    if (!files.length) return;
    const file = files[0];
    const isZip = file.name.endsWith('.zip');

    setLoading(true);
    setProgress(0);

    // Reset the file input IMMEDIATELY so the same file can be re-selected
    // from the dialog on the next upload without the browser swallowing the event.
    if (inputRef.current) inputRef.current.value = '';

    const fd = new FormData();
    fd.append('file', file);

    const onProgress = (e) => {
      if (e.total) setProgress(Math.round((e.loaded / e.total) * 100));
    };

    try {
      let data;
      if (isZip) {
        data = await inspectBatch(fd, onProgress);
        // Prefix inspection_id with batchId so the same ZIP can be re-uploaded
        // without colliding with the previous run's Map keys in the board.
        const items = (data.results || []).map((r, i) => ({
          // inspection_id: unique React key (batchId::filename) for deduplication
          inspection_id: `${data.batch_id}::${r.image_path || i}`,
          // db_inspection_id: the key the mock DB actually stored (bare filename)
          // This is what PATCH /api/triage/:id/override must receive.
          db_inspection_id: r.image_path || `batch-${i}`,
          batch_id: data.batch_id,
          triage_band: r.triage_band,
          severity_score: r.severity_score,
          cnn_confidence: r.cnn_confidence,
          texture_variance: r.texture_variance,
          human_review_status: r.triage_band === 'GREEN' ? 'Benign' : r.triage_band === 'RED' ? 'Defect' : 'Pending',
          previewUrl: r.preview_url || null,
          display_name: r.image_path,
        }));
        onResults(items);
      } else {
        data = await inspectSingle(fd, onProgress);
        const item = {
          inspection_id: data.inspection_id,
          batch_id: data.batch_id || 'single',
          triage_band: data.triage_band,
          severity_score: data.severity_score,
          cnn_confidence: data.cnn_confidence,
          texture_variance: data.texture_variance,
          human_review_status: data.human_review_status,
          previewUrl: URL.createObjectURL(file),
          display_name: file.name,
        };
        onResults([item]);
      }
    } catch (err) {
      console.error(err);
      alert(`Inspection failed: ${err?.response?.data?.error || err.message}`);
    } finally {
      setLoading(false);
      setProgress(0);
    }
  }, [onResults, setLoading]);

  const onDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    handleFiles([...e.dataTransfer.files]);
  };

  const onDragOver = (e) => { e.preventDefault(); setDragActive(true); };
  const onDragLeave = () => setDragActive(false);
  const onInputChange = (e) => {
    handleFiles([...e.target.files]);
    // Note: input value is reset inside handleFiles immediately after reading files
  };

  const accept = mode === 'batch' ? '.zip' : '.jpg,.jpeg,.png,.bmp,.tiff';

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
      {/* Mode toggle */}
      <div className="flex items-center gap-3">
        <p className="text-sm font-medium text-slate-700">Upload Mode:</p>
        <div className="flex rounded-lg border border-slate-200 overflow-hidden text-sm">
          {[['single', 'Single Image', ImageIcon], ['batch', 'Batch ZIP', Archive]].map(([m, label, Icon]) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={[
                'flex items-center gap-1.5 px-3 py-1.5 transition-colors',
                mode === m ? 'bg-blue-600 text-white' : 'text-slate-600 hover:bg-slate-50',
              ].join(' ')}
            >
              <Icon size={13} />
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Drop zone */}
      <div
        className={`drop-zone h-40 ${dragActive ? 'active' : ''}`}
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onClick={() => !loading && inputRef.current?.click()}
      >
        {loading ? (
          <div className="flex flex-col items-center gap-3">
            <Loader2 size={32} className="text-blue-500 animate-spin" />
            <p className="text-sm font-medium text-slate-600">Running ML Pipeline…</p>
            <div className="w-48 h-1.5 bg-slate-200 rounded-full overflow-hidden">
              <div
                className="h-1.5 bg-blue-500 rounded-full transition-all duration-300"
                style={{ width: `${progress || 10}%` }}
              />
            </div>
            <p className="text-xs text-slate-400">{progress > 0 ? `${progress}% uploaded` : 'Processing…'}</p>
          </div>
        ) : (
          <>
            <UploadCloud size={36} className="text-slate-400" />
            <div className="text-center">
              <p className="text-sm font-medium text-slate-600">
                Drop {mode === 'batch' ? 'a .zip file' : 'an image'} here, or{' '}
                <span className="text-blue-600 underline underline-offset-2">browse</span>
              </p>
              <p className="text-xs text-slate-400 mt-0.5">
                {mode === 'batch'
                  ? 'ZIP archive of .jpg/.png aircraft surface patches'
                  : 'Supported: .jpg, .jpeg, .png, .bmp, .tiff · Max 25 MB'}
              </p>
            </div>
          </>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept={accept}
        className="hidden"
        onChange={onInputChange}
      />
    </div>
  );
}

// ─── Main Triage Board Page ───────────────────────────────────────────────────

export default function TriageBoard() {
  const [items, setItems]       = useState([]);
  const [loading, setLoading]   = useState(false);
  const [modalItem, setModalItem] = useState(null);

  function addResults(newItems) {
    setItems(prev => {
      // Merge: deduplicate by inspection_id
      const map = new Map(prev.map(i => [i.inspection_id, i]));
      newItems.forEach(i => map.set(i.inspection_id, i));
      return [...map.values()];
    });
  }

  function handleDecision(inspectionId, newStatus) {
    setItems(prev =>
      prev.map(i =>
        i.inspection_id === inspectionId
          ? { ...i, human_review_status: newStatus }
          : i
      )
    );
    setModalItem(null);
  }

  const byBand = (band) => items.filter(i => i.triage_band === band);

  const totalInspected = items.length;
  const greenCount  = byBand('GREEN').length;
  const yellowCount = byBand('YELLOW').length;
  const redCount    = byBand('RED').length;

  return (
    <div className="space-y-6">
      {/* Page title */}
      <div>
        <h1 className="text-xl font-bold text-slate-800">Inspection Triage</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Upload aircraft surface patches to run the CNN + Fuzzy Inference pipeline
        </p>
      </div>

      {/* Upload zone */}
      <UploadZone onResults={addResults} loading={loading} setLoading={setLoading} />

      {/* Session summary bar */}
      {totalInspected > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl px-5 py-3 shadow-sm flex flex-wrap items-center gap-6">
          <div className="text-sm text-slate-500">
            Session: <span className="font-semibold text-slate-800">{totalInspected}</span> inspected
          </div>
          <div className="flex items-center gap-1.5">
            <span className="badge-green"><CheckCircle2 size={10} /> {greenCount} Auto-cleared</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="badge-yellow"><AlertTriangle size={10} /> {yellowCount} Pending review</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="badge-red"><ShieldAlert size={10} /> {redCount} Critical</span>
          </div>
        </div>
      )}

      {/* Kanban board */}
      <div>
        <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">
          Triage Board
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {COLUMNS.map(col => (
            <KanbanColumn
              key={col.id}
              column={col}
              items={byBand(col.id)}
              onClickYellow={setModalItem}
            />
          ))}
        </div>
      </div>

      {/* Human-in-loop modal */}
      {modalItem && (
        <ReviewModal
          item={modalItem}
          onClose={() => setModalItem(null)}
          onDecision={handleDecision}
        />
      )}
    </div>
  );
}
