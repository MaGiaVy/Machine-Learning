import { useEffect, useState, type CSSProperties } from 'react';
import type { HealthResponse, InferenceMode } from './types';
import SinglePredictView from './SinglePredictView';
import ExcelBatchView from './ExcelBatchView';

type TabKey = 'single' | 'excel';

const GLASS_MODES = [
  { name: '✦ Nền: Trong', hi: '0.17', mid: '0.06', lo: '0.34', blur: '16px' },
  { name: '✦ Nền: Rõ chữ', hi: '0.22', mid: '0.10', lo: '0.58', blur: '26px' },
] as const;

const TABS: ReadonlyArray<{ key: TabKey; label: string }> = [
  { key: 'single', label: 'Phân tích 1 đánh giá' },
  { key: 'excel', label: 'Phân tích file Excel' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('single');
  const [mountedExcel, setMountedExcel] = useState(false);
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
    if (tab === 'excel') setMountedExcel(true);
  };

  const glassMode = GLASS_MODES[glassIdx];
  const shellStyle = {
    '--glass-hi': glassMode.hi,
    '--glass-mid': glassMode.mid,
    '--glass-lo': glassMode.lo,
    '--glass-blur': glassMode.blur,
  } as CSSProperties;

  const statusLabel = health
    ? 'Hệ thống sẵn sàng'
    : healthOffline
      ? 'Mất kết nối máy chủ'
      : 'Đang kết nối...';

  return (
    <div
      id="app-shell"
      style={shellStyle}
      className="max-w-5xl mx-auto space-y-5 transition-opacity duration-300"
    >
      <header className="liquid-glass rounded-2xl p-4 md:px-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div className="relative z-10 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs uppercase tracking-wider px-2.5 py-0.5 rounded-full jewel-cyan font-semibold">
              VoC-Insight
            </span>
            <span
              className={`inline-flex items-center gap-1.5 text-xs px-2.5 py-0.5 rounded-full glass-well ${
                healthOffline ? 'text-rose-200' : 'text-emerald-200'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full inline-block ${
                  healthOffline
                    ? 'bg-rose-400'
                    : health
                      ? 'bg-emerald-400 led-pulse'
                      : 'bg-amber-400 animate-pulse'
                }`}
              />
              {statusLabel}
            </span>
            <button
              type="button"
              onClick={() => setGlassIdx((i) => (i + 1) % GLASS_MODES.length)}
              className="text-xs px-2.5 py-0.5 rounded-full glass-well text-amber-200 hover:text-white transition cursor-pointer"
            >
              {glassMode.name}
            </button>
          </div>
          <h1 className="text-lg md:text-xl font-semibold tracking-tight text-white drop-shadow">
            Phân tích Đánh giá Điện thoại &amp; Phát hiện Khiếu nại Ngầm
          </h1>
        </div>

        <nav className="relative z-10 flex flex-wrap gap-2" aria-label="Chức năng">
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
                } px-4 py-2 rounded-xl text-sm font-medium transition cursor-pointer`}
              >
                {t.label}
              </button>
            );
          })}
        </nav>
      </header>

      <div className={activeTab === 'single' ? '' : 'hidden'}>
        <SinglePredictView health={health} mode={mode} onModeChange={setMode} />
      </div>

      {mountedExcel && (
        <div className={activeTab === 'excel' ? '' : 'hidden'}>
          <ExcelBatchView health={health} mode={mode} onModeChange={setMode} />
        </div>
      )}
    </div>
  );
}
