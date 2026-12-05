import { useEffect, useState, type CSSProperties } from 'react';
import type { HealthResponse, InferenceMode } from './types';
import SinglePredictView from './SinglePredictView';
import ExcelBatchView from './ExcelBatchView';
import InsightsView from './InsightsView';

type TabKey = 'single' | 'excel' | 'insights';

const GLASS_MODES = [
  { name: '✦ Kính: Trong bóng', hi: '0.17', mid: '0.06', lo: '0.34', blur: '16px' },
  { name: '✦ Kính: Siêu trong (Thấy rõ máy)', hi: '0.11', mid: '0.03', lo: '0.20', blur: '9px' },
  { name: '✦ Kính: Mờ đậm (Đọc tập trung)', hi: '0.22', mid: '0.10', lo: '0.58', blur: '26px' },
] as const;

const TABS: ReadonlyArray<{ key: TabKey; code: string; label: string }> = [
  { key: 'single', code: '01 //', label: 'PHÂN TÍCH 1 CÂU' },
  { key: 'excel', code: '02 //', label: 'UPLOAD EXCEL (NB06)' },
  { key: 'insights', code: '03 //', label: 'INSIGHTS & SHAP' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('single');
  const [mountedTabs, setMountedTabs] = useState<Record<TabKey, boolean>>({
    single: true,
    excel: false,
    insights: false,
  });
  const [glassIdx, setGlassIdx] = useState(0);
  const [mode, setMode] = useState<InferenceMode>('fast');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthOffline, setHealthOffline] = useState(false);

  useEffect(() => {
    const ac = new AbortController();
    fetch('/api/health', { signal: ac.signal })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data: HealthResponse) => {
        setHealth(data);
        setHealthOffline(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setHealthOffline(true);
      });
    return () => ac.abort();
  }, []);

  const switchTab = (tab: TabKey) => {
    setActiveTab(tab);
    setMountedTabs((prev) => (prev[tab] ? prev : { ...prev, [tab]: true }));
  };

  const glassMode = GLASS_MODES[glassIdx];
  const shellStyle = {
    '--glass-hi': glassMode.hi,
    '--glass-mid': glassMode.mid,
    '--glass-lo': glassMode.lo,
    '--glass-blur': glassMode.blur,
  } as CSSProperties;

  const threshold = health?.review_conf_threshold ?? 0.4404;
  const statusLabel = health
    ? `${health.active_model} ONLINE`
    : healthOffline
      ? 'BACKEND OFFLINE'
      : 'CONNECTING...';

  return (
    <div
      id="app-shell"
      style={shellStyle}
      className="max-w-6xl mx-auto space-y-5 transition-opacity duration-300"
    >
      {/* TOP LIQUID GLASS INSTRUMENT HEADER */}
      <header className="liquid-glass rounded-2xl p-4 md:px-5 flex flex-col xl:flex-row xl:items-center xl:justify-between gap-4">
        <div className="relative z-10 flex items-start sm:items-center gap-3.5">
          {/* Glossy 3D Chip Emblem */}
          <div className="w-12 h-12 rounded-xl jewel-cyan flex flex-col items-center justify-center shrink-0 font-mono text-xs font-bold tracking-tighter">
            <span className="text-sky-200">5×4</span>
            <span className="text-white/80">ABSA</span>
          </div>

          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs uppercase tracking-widest px-2.5 py-0.5 rounded-full jewel-cyan font-semibold">
                VOC-INSIGHT // v4.4 LAB
              </span>

              <span
                className={`inline-flex items-center gap-1.5 font-mono text-xs px-2.5 py-0.5 rounded-full glass-well ${
                  healthOffline ? 'text-rose-200' : 'text-emerald-200'
                }`}
              >
                <span
                  className={`w-2 h-2 rounded-full inline-block ${
                    healthOffline
                      ? 'bg-rose-400 shadow-[0_0_10px_#fb7185]'
                      : health
                        ? 'bg-emerald-400 led-pulse'
                        : 'bg-amber-400 animate-pulse'
                  }`}
                />
                {statusLabel}
              </span>

              <span className="font-mono text-xs px-2.5 py-0.5 rounded-full glass-well text-sky-200/90 tabular-nums">
                τ_conf = {threshold.toFixed(4)}
              </span>

              <button
                type="button"
                onClick={() => setGlassIdx((i) => (i + 1) % GLASS_MODES.length)}
                className="font-mono text-xs px-2.5 py-0.5 rounded-full glass-well text-amber-200 hover:text-white transition cursor-pointer"
              >
                {glassMode.name}
              </button>
            </div>

            <h1 className="text-lg md:text-xl font-semibold tracking-tight text-white mt-1.5 drop-shadow">
              Hệ thống Phân tích Đánh giá Điện thoại &amp; Phát hiện Khiếu nại Ngầm
            </h1>
          </div>
        </div>

        {/* 3-SCREEN LIQUID GLASS TABS */}
        <nav className="relative z-10 flex flex-wrap gap-2" aria-label="Chế độ vận hành">
          {TABS.map((t) => {
            const isActive = activeTab === t.key;
            return (
              <button
                key={t.key}
                type="button"
                onClick={() => switchTab(t.key)}
                className={`${
                  isActive
                    ? 'tab-glossy-active'
                    : 'glass-well text-slate-200/80 hover:text-white'
                } px-3.5 py-2 rounded-xl text-xs font-mono font-semibold transition flex items-center gap-1.5 cursor-pointer`}
              >
                <span className={isActive ? 'text-sky-200' : 'text-sky-300/70'}>{t.code}</span>
                {t.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* SCREEN 01 */}
      <div className={activeTab === 'single' ? '' : 'hidden'}>
        <SinglePredictView health={health} mode={mode} onModeChange={setMode} />
      </div>

      {/* SCREEN 02 (lazy-mounted on first visit, stays alive across tab switches) */}
      {mountedTabs.excel && (
        <div className={activeTab === 'excel' ? '' : 'hidden'}>
          <ExcelBatchView health={health} mode={mode} onModeChange={setMode} />
        </div>
      )}

      {/* SCREEN 03 (lazy-mounted on first visit, stays alive across tab switches) */}
      {mountedTabs.insights && (
        <div className={activeTab === 'insights' ? '' : 'hidden'}>
          <InsightsView />
        </div>
      )}
    </div>
  );
}
