import { Fragment, useEffect, useState } from 'react';
import {
  ASPECT_ORDER,
  parseApiError,
  type InsightsResponse,
} from './types';

export default function InsightsView() {
  const [data, setData] = useState<InsightsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedCluster, setExpandedCluster] = useState<number | null>(null);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    fetch('/api/insights', { signal: ac.signal })
      .then(async (res) => {
        if (!res.ok) throw new Error(await parseApiError(res));
        return res.json() as Promise<InsightsResponse>;
      })
      .then((json) => {
        setData(json);
        setError(null);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Không tải được dữ liệu Insights.');
      })
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, []);

  useEffect(() => {
    if (lightboxIdx === null || !data?.figures.length) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightboxIdx(null);
      else if (e.key === 'ArrowRight') {
        setLightboxIdx((i) => (i === null ? null : (i + 1) % data.figures.length));
      } else if (e.key === 'ArrowLeft') {
        setLightboxIdx((i) =>
          i === null ? null : (i - 1 + data.figures.length) % data.figures.length
        );
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lightboxIdx, data]);

  if (loading) {
    return (
      <div className="liquid-glass rounded-2xl p-10 flex flex-col items-center justify-center gap-3">
        <div className="relative z-10 w-8 h-8 border-2 border-sky-300/30 border-t-sky-300 rounded-full animate-spin" />
        <div className="relative z-10 font-mono text-xs text-sky-200">
          Đang nạp báo cáo nghiên cứu, 5 cụm Actionable Insights &amp; biểu đồ SHAP...
        </div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="liquid-glass rounded-2xl p-6 text-xs font-mono text-rose-200">
        <div className="relative z-10">⚠ Không thể tải /api/insights: {error ?? 'Dữ liệu rỗng'}</div>
      </div>
    );
  }

  const { metadata, clusters, figures } = data;
  const pho = metadata.phobert_absa_v4;
  const base = metadata.baseline_absa_v4;
  const nr = metadata.needs_review_test;
  const cal = metadata.calibration;
  const ci = pho.paired_bootstrap_ci_vs_baseline;

  const silentDist = pho.silent_complaint_dist_test ?? {};
  const silentHigh = silentDist['Cao'] ?? 0;
  const silentMild = silentDist['Nhẹ'] ?? 0;
  const silentNone = silentDist['Không'] ?? 0;
  const silentNA = silentDist['N/A'] ?? 0;
  const totalSilentCases = silentHigh + silentMild;
  const totalDistRows = Math.max(silentHigh + silentMild + silentNone + silentNA, 1);

  const f1Rows = ASPECT_ORDER.map((item, i) => ({
    label: item.label,
    phobert: pho.per_aspect_4cls_f1[i] ?? 0,
    baseline: base.per_aspect_4cls_f1[i] ?? 0,
  }));

  const meanDeltaPts = ((pho.mean_4cls_macro_f1 - base.mean_4cls_macro_f1) * 100).toFixed(2);
  const activeFigure = lightboxIdx !== null ? figures[lightboxIdx] : null;

  return (
    <section className="space-y-4">
      {/* 4 BENCHMARK KPI LIQUID GLASS CARDS */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="liquid-glass rounded-2xl p-4 space-y-1">
          <div className="relative z-10 font-mono text-xs text-slate-300/85">
            ABSA MACRO F1 (TEST SET)
          </div>
          <div className="relative z-10 text-2xl font-bold font-mono text-sky-300 tabular-nums">
            {pho.absa_macro_f1.toFixed(4)}
          </div>
          <div className="relative z-10 text-xs font-mono text-emerald-300 tabular-nums">
            +{ci.diff_mean.toFixed(4)} vs {base.family} ({base.absa_macro_f1.toFixed(4)})
          </div>
        </div>

        <div className="liquid-glass rounded-2xl p-4 space-y-1">
          <div className="relative z-10 font-mono text-xs text-slate-300/85">
            MEAN 4-CLASS MACRO F1
          </div>
          <div className="relative z-10 text-2xl font-bold font-mono text-white tabular-nums">
            {pho.mean_4cls_macro_f1.toFixed(4)}
          </div>
          <div className="relative z-10 text-xs font-mono text-slate-200/80 tabular-nums">
            Baseline: {base.mean_4cls_macro_f1.toFixed(4)} (+{meanDeltaPts} pt)
          </div>
        </div>

        <div className="liquid-glass rounded-2xl p-4 space-y-1">
          <div className="relative z-10 font-mono text-xs text-slate-300/85">
            EXACT-MATCH &amp; KIỂM DUYỆT
          </div>
          <div className="relative z-10 text-2xl font-bold font-mono text-white tabular-nums">
            {(pho.review_exact_match * 100).toFixed(2)}%
          </div>
          <div className="relative z-10 text-xs font-mono text-sky-200/90 tabular-nums">
            Flag {(nr.test_flag_rate * 100).toFixed(1)}% · Prec {(nr.test_precision * 100).toFixed(1)}% · Rec {(nr.test_error_recall * 100).toFixed(1)}%
          </div>
        </div>

        <div className="liquid-glass rounded-2xl p-4 space-y-1">
          <div className="relative z-10 font-mono text-xs text-slate-300/85">
            KHIẾU NẠI NGẦM (4–5★ TEST)
          </div>
          <div className="relative z-10 text-2xl font-bold font-mono text-amber-300 tabular-nums">
            {totalSilentCases} ca
          </div>
          <div className="relative z-10 text-xs font-mono text-emerald-300 tabular-nums">
            Cao: {silentHigh} · Nhẹ: {silentMild} · Micro F1: {pho.absa_micro_f1.toFixed(4)}
          </div>
        </div>
      </div>

      {/* PER-ASPECT F1 + CALIBRATION / SILENT DISTRIBUTION */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="liquid-glass rounded-2xl p-5 space-y-3">
          <div className="relative z-10 flex flex-wrap items-center justify-between gap-2 border-b border-white/15 pb-2.5">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
              [SO SÁNH F1 THEO KHÍA CẠNH // FROZEN PHOBERT + ML VS {base.family.toUpperCase()}]
            </span>
            <span className="font-mono text-xs text-slate-300/85 tabular-nums">
              CI 95% [+{ci.diff_ci95[0].toFixed(4)}, +{ci.diff_ci95[1].toFixed(4)}]
            </span>
          </div>

          <div className="relative z-10 space-y-3 pt-1">
            {f1Rows.map((d) => (
              <div key={d.label} className="space-y-1">
                <div className="flex justify-between text-xs font-mono">
                  <span className="text-slate-100">{d.label}</span>
                  <span className="tabular-nums">
                    <strong className="text-sky-300">{d.phobert.toFixed(4)}</strong>{' '}
                    <span className="text-slate-300/75">vs {d.baseline.toFixed(4)}</span>
                  </span>
                </div>
                <div className="h-2.5 rounded-full bg-slate-950/50 relative overflow-hidden border border-white/10">
                  <div
                    className="h-full rounded-full opacity-45 absolute top-0 left-0"
                    style={{ width: `${d.baseline * 100}%`, background: '#94a3b8' }}
                  />
                  <div
                    className="h-full rounded-full relative"
                    style={{
                      width: `${d.phobert * 100}%`,
                      background: 'linear-gradient(90deg,#38bdf8,#818cf8)',
                      boxShadow: '0 0 10px rgba(56,189,248,0.6)',
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="liquid-glass rounded-2xl p-5 space-y-3.5 flex flex-col justify-between">
          <div className="relative z-10 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/15 pb-2.5">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
                [HIỆU CHUẨN T-SCALING &amp; PHÂN BỐ KHIẾU NẠI NGẦM]
              </span>
              <span className="font-mono text-xs text-sky-200/90 tabular-nums">
                τ = {cal.review_conf_threshold.toFixed(4)} (Budget {(cal.review_budget * 100).toFixed(0)}%)
              </span>
            </div>

            <div className="space-y-2.5 pt-0.5">
              {[
                { label: 'Khiếu nại ngầm — Mức Cao', count: silentHigh, bar: '#fb7185', text: 'text-rose-300' },
                { label: 'Khiếu nại ngầm — Mức Nhẹ', count: silentMild, bar: '#fbbf24', text: 'text-amber-300' },
                { label: '4–5★ Đồng nhất (Không)', count: silentNone, bar: '#34d399', text: 'text-emerald-300' },
                { label: '1–3★ Ngoài phạm vi (N/A)', count: silentNA, bar: '#94a3b8', text: 'text-slate-300' },
              ].map((row) => {
                const pct = (row.count / totalDistRows) * 100;
                return (
                  <div key={row.label} className="space-y-1">
                    <div className="flex justify-between text-xs font-mono">
                      <span className="text-slate-100">{row.label}</span>
                      <span className={`${row.text} tabular-nums`}>
                        {row.count} ({pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-950/50 overflow-hidden border border-white/10">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.max(pct, 2)}%`,
                          background: row.bar,
                          boxShadow: `0 0 8px ${row.bar}`,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="relative z-10 glass-well rounded-xl p-3 text-xs font-mono space-y-1 text-slate-200/85">
            <div className="text-sky-200">{metadata.dataset}</div>
            <div className="text-slate-300/80 tabular-nums">
              Per-head Temperatures: [{cal.temps.map((t) => t.toFixed(3)).join(', ')}]
            </div>
          </div>
        </div>
      </div>

      {/* 5 ACTIONABLE INSIGHTS CLUSTERS TABLE */}
      <div className="liquid-glass rounded-2xl overflow-hidden">
        <div className="relative z-10 px-5 py-3.5 border-b border-white/15 flex flex-wrap items-center justify-between gap-2">
          <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
            [ACTIONABLE INSIGHTS // {clusters.length} CỤM LỖI PHẦN CỨNG &amp; DỊCH VỤ TỪ TEST SET]
          </span>
          <span className="font-mono text-xs text-slate-300/85">
            Bấm từng dòng để xem bình luận mẫu thực tế
          </span>
        </div>

        <div className="relative z-10 overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-white/15 font-mono text-slate-300/85 uppercase bg-slate-950/25">
                <th className="py-3 px-4">Cụm</th>
                <th className="py-3 px-3">Khía cạnh</th>
                <th className="py-3 px-3">Số ca chê</th>
                <th className="py-3 px-4">Từ khóa đặc trưng</th>
                <th className="py-3 px-5">Khuyến nghị kỹ thuật &amp; vận hành</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10 text-slate-100">
              {clusters.map((c) => {
                const isOpen = expandedCluster === c.cluster_id;
                const sampleLines = c.sample_reviews
                  .split(/\s*\|\s*|\n+/)
                  .map((s) => s.trim())
                  .filter(Boolean);
                return (
                  <Fragment key={c.cluster_id}>
                    <tr
                      onClick={() => setExpandedCluster(isOpen ? null : c.cluster_id)}
                      className="hover:bg-white/5 transition cursor-pointer"
                    >
                      <td className="py-3.5 px-4 font-mono font-bold text-sky-300 whitespace-nowrap">
                        {isOpen ? '▾' : '▸'} #{String(c.cluster_id).padStart(2, '0')}
                      </td>
                      <td className="py-3.5 px-3 font-medium text-white whitespace-nowrap">
                        {c.aspect_cluster}
                      </td>
                      <td className="py-3.5 px-3 font-mono tabular-nums whitespace-nowrap">
                        <span className="jewel-neg px-2.5 py-0.5 rounded-md font-semibold">
                          {c.negative_count} ({c.pct_of_test_reviews.toFixed(2)}%)
                        </span>
                      </td>
                      <td className="py-3.5 px-4 font-mono text-sky-100/85">
                        {c.extracted_keywords}
                      </td>
                      <td className="py-3.5 px-5 leading-relaxed text-slate-100/90">
                        {c.recommended_action}
                      </td>
                    </tr>

                    {isOpen && (
                      <tr className="bg-slate-950/35">
                        <td colSpan={5} className="px-5 py-3.5">
                          <div className="glass-well rounded-xl p-3.5 space-y-2">
                            <div className="font-mono text-xs text-sky-200 uppercase">
                              Bình luận mẫu đại diện ({c.aspect_cluster}):
                            </div>
                            <ul className="space-y-1.5 text-xs text-slate-100/90 list-disc pl-4">
                              {sampleLines.map((line, idx) => (
                                <li key={idx} className="leading-relaxed">
                                  {line}
                                </li>
                              ))}
                            </ul>
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* INTERACTIVE RESEARCH FIGURES GALLERY */}
      {figures.length > 0 && (
        <div className="liquid-glass rounded-2xl p-5 space-y-4">
          <div className="relative z-10 flex flex-wrap items-center justify-between gap-2 border-b border-white/15 pb-2.5">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
              [THƯ VIỆN BIỂU ĐỒ NGHIÊN CỨU &amp; SHAP ({figures.length} ẢNH PNG GỐC)]
            </span>
            <span className="font-mono text-xs text-slate-300/85">
              Bấm vào ảnh để phóng to toàn màn hình
            </span>
          </div>

          <div className="relative z-10 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {figures.map((fig, idx) => (
              <button
                key={fig.filename}
                type="button"
                onClick={() => setLightboxIdx(idx)}
                className="glass-well rounded-2xl p-3 text-left space-y-2.5 hover:border-sky-300/50 transition cursor-pointer group flex flex-col"
              >
                <div className="rounded-xl overflow-hidden bg-slate-950/60 border border-white/10 aspect-[16/10] flex items-center justify-center">
                  <img
                    src={fig.url}
                    alt={fig.title}
                    loading="lazy"
                    className="w-full h-full object-contain group-hover:scale-[1.03] transition duration-300"
                  />
                </div>
                <div className="space-y-0.5">
                  <div className="text-xs font-medium text-white group-hover:text-sky-200 transition">
                    {fig.title}
                  </div>
                  <div className="font-mono text-[11px] text-slate-300/75 truncate">
                    {fig.filename}
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* LIGHTBOX MODAL */}
      {activeFigure && lightboxIdx !== null && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={activeFigure.title}
          onClick={() => setLightboxIdx(null)}
          className="fixed inset-0 z-50 bg-slate-950/85 backdrop-blur-md flex items-center justify-center p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="liquid-glass rounded-2xl max-w-5xl w-full p-4 md:p-5 space-y-3"
          >
            <div className="relative z-10 flex flex-wrap items-center justify-between gap-2 border-b border-white/15 pb-2.5">
              <div>
                <div className="text-sm font-semibold text-white">{activeFigure.title}</div>
                <div className="font-mono text-xs text-sky-200/80">
                  {activeFigure.filename} ({lightboxIdx + 1}/{figures.length})
                </div>
              </div>
              <div className="flex items-center gap-2">
                {figures.length > 1 && (
                  <>
                    <button
                      type="button"
                      onClick={() =>
                        setLightboxIdx((lightboxIdx - 1 + figures.length) % figures.length)
                      }
                      className="glass-well px-3 py-1 rounded-lg font-mono text-xs text-slate-200 hover:text-white cursor-pointer"
                    >
                      ← Trước
                    </button>
                    <button
                      type="button"
                      onClick={() => setLightboxIdx((lightboxIdx + 1) % figures.length)}
                      className="glass-well px-3 py-1 rounded-lg font-mono text-xs text-slate-200 hover:text-white cursor-pointer"
                    >
                      Sau →
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => setLightboxIdx(null)}
                  className="jewel-neg px-3 py-1 rounded-lg font-mono text-xs font-semibold cursor-pointer"
                >
                  ✕ Đóng (ESC)
                </button>
              </div>
            </div>

            <div className="relative z-10 rounded-xl bg-slate-950/75 border border-white/10 p-2 flex items-center justify-center max-h-[75vh] overflow-auto">
              <img
                src={activeFigure.url}
                alt={activeFigure.title}
                className="max-h-[72vh] w-auto object-contain rounded-lg"
              />
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
