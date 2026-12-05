import { useEffect, useRef, useState, type DragEvent } from 'react';
import {
  parseApiError,
  type ExcelAnalyzeResponse,
  type ExcelSample,
  type ExcelSamplesResponse,
  type HealthResponse,
  type InferenceMode,
} from './types';

type RowFilter = 'all' | 'silent' | 'review';

const ASPECT_VI_LABELS: Record<string, string> = {
  PERF_FEAT: 'Hiệu năng',
  SCREEN_CAM: 'Màn hình & Camera',
  BATTERY: 'Pin & Sạc',
  PRICE_SER: 'Giá & Hậu mãi',
  DESIGN_GEN: 'Thiết kế & Tổng quan',
};

function silentBadgeClass(level: string): string {
  if (level === 'Cao') return 'jewel-neg font-semibold';
  if (level === 'Nhẹ') return 'jewel-neu font-semibold';
  return 'jewel-none';
}

function aspectTagClass(val: string): string {
  if (val === 'Tiêu cực') return 'text-rose-200 bg-rose-500/20 border-rose-400/35';
  if (val === 'Tích cực') return 'text-emerald-200 bg-emerald-500/20 border-emerald-400/35';
  if (val === 'Trung lập') return 'text-amber-200 bg-amber-500/20 border-amber-400/35';
  return 'text-slate-300 bg-slate-500/20 border-white/10';
}

export default function ExcelBatchView({
  health,
  mode,
  onModeChange,
}: {
  health: HealthResponse | null;
  mode: InferenceMode;
  onModeChange: (m: InferenceMode) => void;
}) {
  const accurateAvailable = health?.modes?.accurate?.available ?? false;
  const accurateMaxRows = health?.modes?.accurate?.max_excel_rows ?? 300;
  const [samples, setSamples] = useState<ExcelSample[]>([]);
  const [activeSample, setActiveSample] = useState<string | null>(null);

  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ExcelAnalyzeResponse | null>(null);
  const [filter, setFilter] = useState<RowFilter>('all');

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    fetch('/api/excel/samples', { signal: ac.signal })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data: ExcelSamplesResponse) => setSamples(data.samples ?? []))
      .catch(() => {});
    return () => ac.abort();
  }, []);

  const analyzeBatch = async (opts: { file?: File; sampleName?: string }) => {
    setLoading(true);
    setError(null);
    setFilter('all');
    setActiveSample(opts.sampleName ?? opts.file?.name ?? null);

    try {
      const fd = new FormData();
      if (opts.file) {
        fd.append('file', opts.file);
      } else if (opts.sampleName) {
        fd.append('sample_name', opts.sampleName);
      }
      fd.append('force_fallback', 'false');
      fd.append('mode', mode);

      const res = await fetch('/api/excel/analyze', {
        method: 'POST',
        body: fd,
      });
      if (!res.ok) throw new Error(await parseApiError(res));
      const data: ExcelAnalyzeResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể xử lý tệp Excel/CSV.');
    } finally {
      setLoading(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) analyzeBatch({ file });
  };

  const rows = result?.preview_rows ?? [];
  const silentCount = rows.filter(
    (r) => r.silent_complaint_level === 'Cao' || r.silent_complaint_level === 'Nhẹ'
  ).length;
  const reviewCount = rows.filter((r) => r.needs_review).length;

  const filteredRows = rows.filter((r) => {
    if (filter === 'silent') {
      return r.silent_complaint_level === 'Cao' || r.silent_complaint_level === 'Nhẹ';
    }
    if (filter === 'review') return r.needs_review;
    return true;
  });

  return (
    <section className="space-y-4">
      {error && (
        <div className="liquid-glass rounded-2xl p-4 text-sm text-rose-200">
          <div className="relative z-10">⚠ {error}</div>
        </div>
      )}

      {/* UPLOAD & CONTROLS */}
      <div className="liquid-glass rounded-2xl p-5 space-y-4">
        <div className="relative z-10 flex flex-wrap items-center justify-between gap-3 border-b border-white/15 pb-2.5">
          <h2 className="text-sm font-semibold text-sky-200">Tải lên file Excel / CSV đánh giá</h2>

          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-200/85">Chế độ:</span>
            <div className="inline-flex gap-1.5" role="group" aria-label="Chọn chế độ phân tích Excel">
              <button
                type="button"
                aria-pressed={mode === 'fast'}
                disabled={loading}
                onClick={() => onModeChange('fast')}
                className={`${
                  mode === 'fast'
                    ? 'jewel-cyan font-semibold'
                    : 'glass-well text-slate-200/80 hover:text-white'
                } px-2.5 py-1 rounded-lg text-xs cursor-pointer transition disabled:opacity-60`}
              >
                ⚡ Nhanh
              </button>
              <button
                type="button"
                aria-pressed={mode === 'accurate'}
                disabled={loading || !accurateAvailable}
                onClick={() => onModeChange('accurate')}
                title={
                  accurateAvailable
                    ? `Chế độ Chính xác (tối đa ${accurateMaxRows} dòng)`
                    : 'Chế độ Chính xác chưa sẵn sàng trên máy chủ'
                }
                className={`${
                  mode === 'accurate'
                    ? 'jewel-cyan font-semibold'
                    : 'glass-well text-slate-200/80 hover:text-white'
                } px-2.5 py-1 rounded-lg text-xs cursor-pointer transition disabled:opacity-45 disabled:cursor-not-allowed`}
              >
                🎯 Chính xác
              </button>
            </div>
          </div>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".xlsx,.xls,.csv,.tsv,.txt"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) analyzeBatch({ file });
            e.target.value = '';
          }}
        />

        <div
          role="button"
          tabIndex={0}
          onClick={() => !loading && fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (!loading && (e.key === 'Enter' || e.key === ' ')) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`relative z-10 glass-well rounded-2xl border border-dashed p-6 text-center space-y-1.5 transition cursor-pointer ${
            dragging
              ? 'border-sky-300 bg-sky-500/15 scale-[1.01]'
              : 'border-sky-300/40 hover:border-sky-300'
          }`}
        >
          <div className="text-sm text-sky-200 font-semibold">
            {loading
              ? `Đang phân tích file ${activeSample ?? ''}...`
              : dragging
                ? 'Thả file vào đây để phân tích ngay'
                : 'Kéo thả hoặc bấm để chọn file Excel / CSV'}
          </div>
          <p className="text-xs text-slate-200/80">
            Hỗ trợ .xlsx, .xls, .csv, .tsv — tự động đọc bảng và ẩn thông tin cá nhân (SĐT, địa chỉ).
          </p>
        </div>

        {mode === 'accurate' && (
          <div className="relative z-10 text-xs text-amber-200/90 glass-well rounded-lg px-3 py-1.5">
            ⚠ Chế độ Chính xác hỗ trợ tối đa {accurateMaxRows} dòng mỗi lần tải lên.
          </div>
        )}

        {samples.length > 0 && (
          <div className="relative z-10 space-y-1.5">
            <div className="text-xs text-slate-200/80">Hoặc bấm chọn file mẫu có sẵn:</div>
            <div className="flex flex-wrap gap-1.5">
              {samples.map((s) => (
                <button
                  key={s.filename}
                  type="button"
                  disabled={loading}
                  onClick={() => analyzeBatch({ sampleName: s.filename })}
                  className={`${
                    activeSample === s.filename
                      ? 'jewel-cyan font-semibold'
                      : 'glass-well text-slate-200/85 hover:text-white'
                  } px-2.5 py-1 rounded-lg text-xs cursor-pointer transition disabled:opacity-50`}
                >
                  {s.filename}
                </button>
              ))}
            </div>
          </div>
        )}

        {result && (
          <div className="relative z-10 flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-white/15">
            <div className="text-sm text-slate-100">
              Đã phân tích xong file <strong className="text-sky-200">{result.filename}</strong>
              {result.diagnostics.silent_high_count + result.diagnostics.silent_mild_count > 0 && (
                <span className="text-amber-200">
                  {' '}
                  — Có phát hiện khiếu nại ngầm trong các đánh giá 4–5 sao.
                </span>
              )}
            </div>
            <a
              href={result.download_url}
              download
              className="glossy-cta px-4 py-2 rounded-xl text-xs font-semibold cursor-pointer transition inline-flex items-center gap-1.5"
            >
              ⬇ Tải file kết quả (.xlsx)
            </a>
          </div>
        )}
      </div>

      {/* CLEAN PREVIEW TABLE */}
      <div className="liquid-glass rounded-2xl overflow-hidden">
        <div className="relative z-10 px-5 py-3.5 border-b border-white/15 flex flex-wrap items-center justify-between gap-3">
          <span className="text-sm font-semibold text-sky-200">Kết quả phân tích từng đánh giá</span>

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {(
              [
                { key: 'all', label: 'Tất cả' },
                { key: 'silent', label: `Khiếu nại ngầm (${silentCount})` },
                { key: 'review', label: `Cần xem lại (${reviewCount})` },
              ] as const
            ).map((f) => (
              <button
                key={f.key}
                type="button"
                onClick={() => setFilter(f.key)}
                className={`${
                  filter === f.key
                    ? 'jewel-cyan font-semibold'
                    : 'glass-well text-slate-200/80 hover:text-white'
                } px-2.5 py-1 rounded-lg cursor-pointer transition`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="relative z-10 overflow-x-auto max-h-[500px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 z-10 bg-slate-950/85 backdrop-blur-md">
              <tr className="border-b border-white/15 text-slate-300/90">
                <th className="py-3 px-4">#</th>
                <th className="py-3 px-4">Nội dung đánh giá</th>
                <th className="py-3 px-2">Sao</th>
                <th className="py-3 px-3">Cảm xúc chung</th>
                <th className="py-3 px-3">Chi tiết theo khía cạnh</th>
                <th className="py-3 px-3">Khiếu nại ngầm</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10 text-slate-100">
              {!result ? (
                <tr>
                  <td colSpan={6} className="py-10 text-center text-slate-300/80">
                    Chọn một file mẫu hoặc tải file Excel/CSV lên để xem kết quả.
                  </td>
                </tr>
              ) : filteredRows.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-8 text-center text-slate-300/80">
                    Không có dòng nào phù hợp bộ lọc này.
                  </td>
                </tr>
              ) : (
                filteredRows.map((row) => {
                  const activeAspects = Object.entries(row.aspects).filter(
                    ([, val]) => val && val !== 'Không có'
                  );
                  return (
                    <tr key={row.row_index} className="hover:bg-white/5 transition align-top">
                      <td className="py-3 px-4 text-slate-300">{row.row_index + 1}</td>
                      <td className="py-3 px-4 max-w-md leading-relaxed">{row.review_text}</td>
                      <td className="py-3 px-2 text-amber-300 whitespace-nowrap">
                        {row.star_rating !== null ? `${row.star_rating}★` : '—'}
                      </td>
                      <td className="py-3 px-3 whitespace-nowrap font-medium">
                        {row.overall_sentiment}
                      </td>
                      <td className="py-3 px-3">
                        {activeAspects.length > 0 ? (
                          <div className="flex flex-wrap gap-1">
                            {activeAspects.map(([k, v]) => (
                              <span
                                key={k}
                                className={`px-2 py-0.5 rounded border text-xs ${aspectTagClass(v)}`}
                              >
                                {ASPECT_VI_LABELS[k] ?? k}: {v}
                              </span>
                            ))}
                          </div>
                        ) : (
                          <span className="text-slate-400">Không đề cập</span>
                        )}
                      </td>
                      <td className="py-3 px-3 whitespace-nowrap">
                        <span
                          className={`px-2.5 py-0.5 rounded-md ${silentBadgeClass(
                            row.silent_complaint_level
                          )}`}
                        >
                          {row.silent_complaint_level === 'N/A' ? '—' : row.silent_complaint_level}
                        </span>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
