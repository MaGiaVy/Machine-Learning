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

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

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
  const accurateMs = health?.modes?.accurate?.ms_per_row;
  const [samples, setSamples] = useState<ExcelSample[]>([]);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [forceFallback, setForceFallback] = useState(false);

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
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setSamplesError(err instanceof Error ? err.message : 'Không tải được danh sách file mẫu.');
      });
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
      fd.append('force_fallback', forceFallback ? 'true' : 'false');
      fd.append('mode', mode);

      const res = await fetch('/api/excel/analyze', {
        method: 'POST',
        body: fd,
      });
      if (!res.ok) throw new Error(await parseApiError(res));
      const data: ExcelAnalyzeResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? `Phân tích Excel thất bại: ${err.message}`
          : 'Không thể xử lý tệp Excel/CSV.'
      );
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

  const diag = result?.diagnostics;

  return (
    <section className="space-y-4">
      {error && (
        <div className="liquid-glass rounded-2xl p-4 text-xs font-mono text-rose-200">
          <div className="relative z-10">⚠ {error}</div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* DROPZONE + 10 MESSY SAMPLES */}
        <div className="lg:col-span-5 liquid-glass rounded-2xl p-5 space-y-4">
          <div className="relative z-10 flex items-center justify-between border-b border-white/15 pb-2.5">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
              [02 // NẠP FILE EXCEL THỰC TẾ (NB06)]
            </span>
            <span className="font-mono text-xs jewel-pos px-2.5 py-0.5 rounded-full font-semibold">
              {samples.length ? `${samples.length} MẪU SẴN` : '10/10 ĐỊNH DẠNG'}
            </span>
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
            className={`relative z-10 glass-well rounded-2xl border border-dashed p-6 text-center space-y-2 transition cursor-pointer ${
              dragging
                ? 'border-sky-300 bg-sky-500/15 scale-[1.01]'
                : 'border-sky-300/40 hover:border-sky-300'
            }`}
          >
            <div className="font-mono text-xs text-sky-200 font-bold">
              {dragging
                ? '[ THẢ FILE ĐỂ BẮT ĐẦU PHÂN TÍCH NGAY ]'
                : '[ KÉO THẢ HOẶC BẤM CHỌN FILE EXCEL / CSV ]'}
            </div>
            <p className="text-xs text-slate-200/85">
              Tự động nhận diện Magic Bytes:{' '}
              <span className="font-mono text-sky-200">.xlsx, .xls, .csv, .tsv, HTML giả .xls</span>
            </p>
            <p className="font-mono text-xs text-slate-300/75">
              Bảo vệ: Chống Zip-Bomb ≤100MB · Ẩn SĐT/Địa chỉ PII · Chống Formula Injection
            </p>
          </div>

          {/* INFERENCE MODE TOGGLE */}
          <div className="relative z-10 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-200/85">Chế độ phân tích:</span>
              <div className="inline-flex gap-1.5" role="group" aria-label="Chọn chế độ phân tích Excel">
                <button
                  type="button"
                  aria-pressed={mode === 'fast'}
                  disabled={loading}
                  onClick={() => onModeChange('fast')}
                  className={`${
                    mode === 'fast'
                      ? 'jewel-cyan font-bold'
                      : 'glass-well text-slate-200/80 hover:text-white'
                  } px-2.5 py-1 rounded-lg font-mono text-xs cursor-pointer transition disabled:opacity-60`}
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
                      : 'Chưa có bundle Chính xác trên máy chủ'
                  }
                  className={`${
                    mode === 'accurate'
                      ? 'jewel-cyan font-bold'
                      : 'glass-well text-slate-200/80 hover:text-white'
                  } px-2.5 py-1 rounded-lg font-mono text-xs cursor-pointer transition disabled:opacity-45 disabled:cursor-not-allowed`}
                >
                  🎯 Chính xác
                </button>
              </div>
            </div>
            {mode === 'accurate' && (
              <div className="font-mono text-[11px] text-amber-200/90 glass-well rounded-lg px-2.5 py-1.5">
                ⚠ Tối đa {accurateMaxRows} dòng · ước tính ≈{' '}
                {accurateMs ? `${accurateMs} ms/dòng` : '0.5–1.5s/dòng trên CPU'}
              </div>
            )}
          </div>

          <label className="relative z-10 flex items-center gap-2 text-xs font-mono text-slate-200/85 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={forceFallback}
              onChange={(e) => setForceFallback(e.target.checked)}
              className="accent-sky-400 w-3.5 h-3.5 rounded cursor-pointer"
            />
            <span>Chạy nhanh Baseline TF-IDF cho file batch</span>
          </label>

          <div className="relative z-10 space-y-2">
            <div className="text-xs font-medium text-slate-200/85">
              Bấm thử các mẫu file bẩn thực tế (
              <span className="font-mono text-sky-200">data/samples_messy/</span>):
            </div>

            {samplesError ? (
              <div className="font-mono text-xs text-rose-300">
                Không tải được file mẫu: {samplesError}
              </div>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {samples.map((s) => {
                  const isActive = activeSample === s.filename;
                  return (
                    <button
                      key={s.filename}
                      type="button"
                      disabled={loading}
                      onClick={() => analyzeBatch({ sampleName: s.filename })}
                      className={`${
                        isActive
                          ? 'jewel-cyan font-semibold'
                          : 'glass-well text-slate-200/85 hover:text-white'
                      } px-2.5 py-1 rounded-lg font-mono text-xs cursor-pointer transition disabled:opacity-50`}
                      title={`${s.filename} (${formatBytes(s.size_bytes)})`}
                    >
                      {s.filename}{' '}
                      <span className="opacity-65 text-[11px]">({formatBytes(s.size_bytes)})</span>
                    </button>
                  );
                })}
                {samples.length === 0 && (
                  <span className="font-mono text-xs text-slate-300/75">Đang tải danh sách mẫu...</span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* DETECTED SCHEMA TELEMETRY */}
        <div className="lg:col-span-7 liquid-glass rounded-2xl p-5 space-y-4 flex flex-col justify-between">
          <div className="relative z-10 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/15 pb-2.5">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
                [CHẨN ĐOÁN CẤU TRÚC BẢNG TỰ ĐỘNG]
              </span>
              <div className="flex items-center gap-2">
                {result && (
                  <span className="font-mono text-xs text-slate-300/85 tabular-nums">
                    {result.model_used} · {result.latency_ms.toFixed(0)} ms
                  </span>
                )}
                <span className="font-mono text-xs jewel-cyan px-2.5 py-0.5 rounded-lg font-semibold">
                  {result?.filename ?? activeSample ?? 'Chưa nạp file'}
                </span>
              </div>
            </div>

            {loading ? (
              <div className="glass-well rounded-2xl p-8 flex flex-col items-center justify-center gap-3 text-center">
                <div className="w-8 h-8 border-2 border-sky-300/30 border-t-sky-300 rounded-full animate-spin" />
                <div className="font-mono text-xs text-sky-200">
                  Đang giải mã schema NB06 &amp; suy luận hàng loạt cho <span className="text-white">{activeSample}</span>...
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 font-mono text-xs">
                <div className="glass-well p-3 rounded-xl">
                  <div className="text-slate-300/75">ĐỊNH DẠNG THẬT</div>
                  <div className="font-semibold text-white mt-1 break-words">
                    {diag?.format ?? '—'}
                  </div>
                </div>

                <div className="glass-well p-3 rounded-xl">
                  <div className="text-slate-300/75">SHEET / DÒNG TIÊU ĐỀ</div>
                  <div className="font-semibold text-white mt-1 break-words">
                    {diag ? `${diag.sheet_name} · Row #${diag.header_row}` : '—'}
                  </div>
                </div>

                <div className="glass-well p-3 rounded-xl">
                  <div className="text-slate-300/75">CỘT BÌNH LUẬN</div>
                  <div className="font-semibold text-sky-300 mt-1 break-words">
                    {diag?.text_columns?.length ? diag.text_columns.join(', ') : '—'}
                  </div>
                </div>

                <div className="glass-well p-3 rounded-xl">
                  <div className="text-slate-300/75">CỘT ĐIỂM SAO</div>
                  <div className="font-semibold text-amber-200 mt-1 break-words">
                    {diag ? (diag.star_column ?? 'Không có') : '—'}
                  </div>
                </div>

                <div className="glass-well p-3 rounded-xl">
                  <div className="text-slate-300/75">ĐÃ ẨN PII</div>
                  <div className="font-semibold text-emerald-300 mt-1 break-words">
                    {diag
                      ? diag.pii_masked_columns.length
                        ? diag.pii_masked_columns.join(', ')
                        : 'Không phát hiện PII'
                      : '—'}
                  </div>
                </div>

                <div className="glass-well p-3 rounded-xl">
                  <div className="text-slate-300/75">THỐNG KÊ NHANH</div>
                  <div className="font-semibold text-rose-200 mt-1 tabular-nums">
                    {diag
                      ? `${diag.total_rows} dòng · ${diag.silent_high_count} Cao / ${diag.silent_mild_count} Nhẹ · ${diag.needs_review_count} Kiểm`
                      : '—'}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="relative z-10 flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-white/15">
            <div className="text-xs text-slate-200/85">
              Giữ nguyên dữ liệu gốc + nối thêm các cột dự đoán <span className="font-mono text-sky-200">5×4</span> &amp; mức khiếu nại ngầm.
            </div>
            {result ? (
              <a
                href={result.download_url}
                download
                className="glossy-cta px-4 py-2 rounded-xl font-mono text-xs font-bold cursor-pointer transition inline-flex items-center gap-1.5"
              >
                ⬇ TẢI BÁO CÁO EXCEL (.XLSX)
              </a>
            ) : (
              <button
                type="button"
                disabled
                className="glossy-cta px-4 py-2 rounded-xl font-mono text-xs font-bold transition"
              >
                ⬇ TẢI BÁO CÁO EXCEL (.XLSX)
              </button>
            )}
          </div>
        </div>
      </div>

      {/* BATCH PREVIEW TABLE */}
      <div className="liquid-glass rounded-2xl overflow-hidden">
        <div className="relative z-10 px-5 py-3.5 border-b border-white/15 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
              [XEM TRƯỚC BẢNG KẾT QUẢ PHÂN TÍCH HÀNG LOẠT]
            </span>
            <span className="font-mono text-xs text-emerald-300">sanitize_excel_dataframe = ON</span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs">
            {(
              [
                { key: 'all', label: `Tất cả (${rows.length})` },
                { key: 'silent', label: `Khiếu nại ngầm (${silentCount})` },
                { key: 'review', label: `Cần kiểm duyệt (${reviewCount})` },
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
                } px-2.5 py-1 rounded-lg cursor-pointer transition tabular-nums`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="relative z-10 overflow-x-auto max-h-[500px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 z-10 bg-slate-950/85 backdrop-blur-md">
              <tr className="border-b border-white/15 font-mono text-slate-300/85 uppercase">
                <th className="py-3 px-4">#</th>
                <th className="py-3 px-4">Nội dung đánh giá</th>
                <th className="py-3 px-2">Sao</th>
                <th className="py-3 px-3">Tổng quan</th>
                <th className="py-3 px-3">5 Khía cạnh</th>
                <th className="py-3 px-3">Khiếu nại ngầm</th>
                <th className="py-3 px-4">Độ tin cậy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10 text-slate-100">
              {!result ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center font-mono text-slate-300/75">
                    Chọn một file mẫu bên trên hoặc kéo thả file Excel/CSV để chạy phân tích hàng loạt.
                  </td>
                </tr>
              ) : filteredRows.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center font-mono text-slate-300/75">
                    Không có dòng nào khớp bộ lọc hiện tại.
                  </td>
                </tr>
              ) : (
                filteredRows.map((row) => {
                  const activeAspects = Object.entries(row.aspects).filter(
                    ([, val]) => val && val !== 'Không có'
                  );
                  return (
                    <tr key={row.row_index} className="hover:bg-white/5 transition align-top">
                      <td className="py-3 px-4 font-mono text-slate-300 tabular-nums">
                        {String(row.row_index + 1).padStart(2, '0')}
                      </td>
                      <td className="py-3 px-4 max-w-md leading-relaxed">{row.review_text}</td>
                      <td className="py-3 px-2 font-mono text-amber-300 whitespace-nowrap tabular-nums">
                        {row.star_rating !== null ? `${row.star_rating}★` : '—'}
                      </td>
                      <td className="py-3 px-3 font-mono whitespace-nowrap">
                        {row.overall_sentiment}
                      </td>
                      <td className="py-3 px-3">
                        {activeAspects.length > 0 ? (
                          <div className="flex flex-wrap gap-1">
                            {activeAspects.map(([k, v]) => (
                              <span
                                key={k}
                                className={`px-1.5 py-0.5 rounded border font-mono text-[11px] ${aspectTagClass(v)}`}
                              >
                                {k}: {v}
                              </span>
                            ))}
                          </div>
                        ) : (
                          <span className="font-mono text-slate-400">Không đề cập</span>
                        )}
                      </td>
                      <td className="py-3 px-3 whitespace-nowrap">
                        <span
                          className={`px-2.5 py-0.5 rounded-md font-mono ${silentBadgeClass(
                            row.silent_complaint_level
                          )}`}
                        >
                          {row.silent_complaint_level}
                        </span>
                      </td>
                      <td className="py-3 px-4 font-mono whitespace-nowrap tabular-nums">
                        {row.needs_review ? (
                          <span className="text-amber-300">
                            REVIEW
                            {row.min_aspect_conf !== null ? ` (${row.min_aspect_conf.toFixed(2)})` : ''}
                          </span>
                        ) : (
                          <span className="text-emerald-300">
                            PASS
                            {row.min_aspect_conf !== null ? ` (${row.min_aspect_conf.toFixed(2)})` : ''}
                          </span>
                        )}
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
