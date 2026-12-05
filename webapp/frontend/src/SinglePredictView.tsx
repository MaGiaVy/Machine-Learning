import { useCallback, useEffect, useRef, useState } from 'react';
import {
  STATE_META,
  parseApiError,
  type FeedbackRequest,
  type HealthResponse,
  type InferenceMode,
  type PredictRequest,
  type PredictResponse,
} from './types';

interface Preset {
  label: string;
  stars: number;
  text: string;
}

const PRESETS: ReadonlyArray<Preset> = [
  {
    label: '#A Khiếu nại ngầm 5★',
    stars: 5,
    text: 'Giao hàng nhanh đóng gói kỹ cho shop 5 sao, nhưng pin tụt khá nhanh còn máy chạy hơi nóng.',
  },
  {
    label: '#B Ca khó (Cần kiểm duyệt)',
    stars: 3,
    text: 'Mới mua hôm qua chưa kịp test kỹ pin, thấy màn hình hơi ám vàng nhẹ còn bh chưa rõ sao.',
  },
  {
    label: '#C Khen toàn diện 5★',
    stars: 5,
    text: 'Máy mượt chiến game ổn áp, màn AMOLED nét căng, pin trâu dùng cả ngày mới sạc.',
  },
];

function overallColorClass(sentiment: string): string {
  if (sentiment.includes('Tiêu cực')) return 'text-rose-300';
  if (sentiment.includes('Tích cực')) return 'text-emerald-300';
  if (sentiment.includes('Hỗn hợp') || sentiment.includes('Trung lập')) return 'text-amber-300';
  return 'text-slate-300';
}

function silentMeta(level: string, starRating: number | null, negCount: number) {
  if (level === 'Cao') {
    return {
      label: 'Mức Cao',
      cls: 'text-rose-300',
      sub: `Lệch ${starRating ?? '4–5'}★ nhưng có ${negCount} khía cạnh chê`,
    };
  }
  if (level === 'Nhẹ') {
    return {
      label: 'Mức Nhẹ',
      cls: 'text-amber-300',
      sub: `${starRating ?? '4'}★ kèm ${negCount} điểm chê phụ`,
    };
  }
  if (level === 'Không') {
    return {
      label: 'Không',
      cls: 'text-emerald-300',
      sub: starRating ? `Đồng nhất với điểm ${starRating}★` : 'Không có khiếu nại ngầm',
    };
  }
  return {
    label: starRating ? `N/A (${starRating}★)` : 'N/A',
    cls: 'text-slate-300',
    sub: 'Chỉ xét khiếu nại ngầm ở 4–5★',
  };
}

function buildAuditMessage(res: PredictResponse): string {
  if (res.is_no_content) {
    return 'Bình luận không chứa nội dung đánh giá phần cứng/dịch vụ cụ thể (No-content / spam).';
  }
  if (res.is_hidden_high || res.silent_complaint_level === 'Cao') {
    const negNames = res.aspects
      .filter((a) => a.label_id === 1)
      .map((a) => a.name_vi)
      .join(', ');
    return `Phát hiện Khiếu nại ngầm mức Cao: Khách chấm ${res.star_rating ?? '4–5'}★ nhưng phản ánh tiêu cực ở ${negNames || `${res.neg_count} khía cạnh`}.`;
  }
  if (res.needs_review) {
    return `Cảnh báo NEEDS_REVIEW: Phát hiện khía cạnh có độ tin cậy thấp hơn ngưỡng hiệu chuẩn τ = ${res.review_conf_threshold.toFixed(4)} (${res.aspects_to_review ?? 'cần rà soát thủ công'}).`;
  }
  if (res.silent_complaint_level === 'Nhẹ') {
    return `Phát hiện Khiếu nại ngầm mức Nhẹ (${res.star_rating ?? 4}★ kèm điểm trừ nhỏ) — ưu tiên theo dõi định kỳ.`;
  }
  return `Đánh giá đồng nhất (${res.overall_sentiment}): Toàn bộ 5 đầu dự đoán đều đạt độ tin cậy cao hơn ngưỡng τ = ${res.review_conf_threshold.toFixed(4)}.`;
}

export default function SinglePredictView({
  health,
  mode,
  onModeChange,
}: {
  health: HealthResponse | null;
  mode: InferenceMode;
  onModeChange: (m: InferenceMode) => void;
}) {
  const [text, setText] = useState<string>(PRESETS[0].text);
  const [starRating, setStarRating] = useState<number | null>(PRESETS[0].stars);
  const [activePreset, setActivePreset] = useState<number | null>(0);
  const [forceFallback, setForceFallback] = useState(false);

  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showJson, setShowJson] = useState(false);

  const [feedbackCount, setFeedbackCount] = useState(0);
  const [aspectVotes, setAspectVotes] = useState<Record<string, 'ok' | 'err'>>({});
  const [feedbackError, setFeedbackError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const runPredict = useCallback(
    async (inputText: string, stars: number | null, useFallback: boolean, activeMode: InferenceMode) => {
      const trimmed = inputText.trim();
      if (!trimmed) {
        setError('Vui lòng nhập nội dung đánh giá trước khi phân tích.');
        return;
      }

      abortRef.current?.abort();
      const ac = new AbortController();
      abortRef.current = ac;

      setLoading(true);
      setError(null);
      setFeedbackError(null);

      try {
        const payload: PredictRequest = {
          text: trimmed,
          star_rating: stars,
          force_fallback: useFallback,
          mode: activeMode,
        };
        const res = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
          signal: ac.signal,
        });
        if (!res.ok) throw new Error(await parseApiError(res));
        const data: PredictResponse = await res.json();
        setResult(data);
        setAspectVotes({});
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(
          err instanceof Error
            ? `Không thể gọi /api/predict: ${err.message}`
            : 'Lỗi kết nối tới FastAPI backend.'
        );
      } finally {
        if (abortRef.current === ac) setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    runPredict(PRESETS[0].text, PRESETS[0].stars, false, 'fast');
    return () => abortRef.current?.abort();
  }, [runPredict]);

  const handlePresetClick = (idx: number) => {
    const p = PRESETS[idx];
    setActivePreset(idx);
    setText(p.text);
    setStarRating(p.stars);
    runPredict(p.text, p.stars, forceFallback, mode);
  };

  const handleFallbackToggle = (checked: boolean) => {
    setForceFallback(checked);
    if (text.trim()) {
      runPredict(text, starRating, checked, mode);
    }
  };

  const handleModeSelect = (nextMode: InferenceMode) => {
    onModeChange(nextMode);
    if (text.trim() && !forceFallback) {
      runPredict(text, starRating, false, nextMode);
    }
  };

  const accurateAvailable = health?.modes?.accurate?.available ?? false;
  const accurateLoaded = health?.modes?.accurate?.loaded ?? false;

  const handleFeedback = async (
    aspectCode: string,
    predictedLabel: string,
    isCorrect: boolean
  ) => {
    if (!result) return;
    setFeedbackError(null);
    const voteKey = isCorrect ? 'ok' : 'err';
    const alreadyVoted = aspectVotes[aspectCode] !== undefined;
    setAspectVotes((prev) => ({ ...prev, [aspectCode]: voteKey }));

    const body: FeedbackRequest = {
      text_cleaned: result.cleaned_text,
      star_rating: result.star_rating,
      aspect_code: aspectCode,
      predicted_label: predictedLabel,
      is_correct: isCorrect,
    };

    try {
      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await parseApiError(res));
      if (!alreadyVoted) setFeedbackCount((n) => n + 1);
    } catch (err) {
      setFeedbackError(
        err instanceof Error ? `Lưu phản hồi thất bại: ${err.message}` : 'Lưu phản hồi thất bại.'
      );
    }
  };

  const posCount = result ? result.aspects.filter((a) => a.label_id === 3).length : 0;
  const neuCount = result ? result.aspects.filter((a) => a.label_id === 2).length : 0;
  const threshold = result?.review_conf_threshold ?? health?.review_conf_threshold ?? 0.4404;
  const silent = result
    ? silentMeta(result.silent_complaint_level, result.star_rating, result.neg_count)
    : null;
  const tempsLabel = health?.temps?.length
    ? `T=[${health.temps.slice(0, 3).map((t) => t.toFixed(2)).join(',')}..]`
    : 'T=[0.74,0.67,0.58..]';

  return (
    <section className="space-y-4">
      {error && (
        <div className="liquid-glass rounded-2xl p-4 border-rose-400/40 flex flex-wrap items-center justify-between gap-3">
          <div className="relative z-10 text-xs font-mono text-rose-200">
            ⚠ {error} — Hãy đảm bảo FastAPI đang chạy tại <span className="text-white">http://127.0.0.1:8000</span>.
          </div>
          <button
            type="button"
            onClick={() => runPredict(text, starRating, forceFallback, mode)}
            className="relative z-10 jewel-neg px-3 py-1 rounded-lg font-mono text-xs font-semibold cursor-pointer"
          >
            Thử lại
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* INPUT CONSOLE (LEFT 5 COLS) */}
        <div className="lg:col-span-5 liquid-glass rounded-2xl p-4 md:p-5 space-y-3.5 flex flex-col justify-between">
          <div className="relative z-10 space-y-3">
            <div className="flex items-center justify-between border-b border-white/15 pb-2.5">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200/90">
                [01 // NHẬP ĐÁNH GIÁ ĐIỆN THOẠI]
              </span>
              <span className="font-mono text-xs text-slate-300/80 tabular-nums">
                {text.length} chars · max_len=128
              </span>
            </div>

            {/* 1-CLICK PRESETS */}
            <div className="space-y-1.5">
              <div className="text-xs text-slate-200/80 font-medium">
                Bấm thử ca thực tế trên sàn TMĐT:
              </div>
              <div className="flex flex-wrap gap-1.5">
                {PRESETS.map((p, idx) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => handlePresetClick(idx)}
                    disabled={loading}
                    className={`${
                      activePreset === idx
                        ? 'jewel-cyan font-semibold'
                        : 'glass-well text-slate-200/80 hover:text-white'
                    } px-2.5 py-1 rounded-lg text-xs font-mono cursor-pointer transition disabled:opacity-60`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {/* TEXTAREA */}
            <div>
              <textarea
                rows={4}
                value={text}
                onChange={(e) => {
                  setText(e.target.value);
                  setActivePreset(null);
                }}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                    e.preventDefault();
                    runPredict(text, starRating, forceFallback, mode);
                  }
                }}
                className="w-full rounded-xl glass-well p-3 text-sm leading-relaxed text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-sky-400/60 resize-none"
                placeholder="Nhập bình luận tiếng Việt về pin, màn hình, camera, hiệu năng, bảo hành..."
              />
            </div>

            {/* STAR RATING SELECTOR */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
              <span className="text-xs font-medium text-slate-200/85">Số sao khách chấm:</span>
              <div className="flex items-center gap-1.5">
                {[1, 2, 3, 4, 5].map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => setStarRating(s)}
                    className={`${
                      starRating === s
                        ? 'jewel-cyan font-bold'
                        : 'glass-well text-slate-200 hover:text-white'
                    } px-2.5 py-1 rounded-lg font-mono text-xs cursor-pointer transition`}
                  >
                    {s}★
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => setStarRating(null)}
                  className={`${
                    starRating === null
                      ? 'jewel-cyan font-bold'
                      : 'glass-well text-slate-300/80 hover:text-white'
                  } px-2 py-1 rounded-lg font-mono text-xs cursor-pointer transition`}
                  title="Không rõ số sao"
                >
                  N/A
                </button>
              </div>
            </div>

            {/* INFERENCE MODE TOGGLE (FAST vs ACCURATE) */}
            <div className="space-y-1.5 pt-0.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-200/85">Chế độ mô hình v4.4:</span>
                <div className="inline-flex gap-1.5" role="group" aria-label="Chọn chế độ suy diễn">
                  <button
                    type="button"
                    aria-pressed={mode === 'fast'}
                    disabled={loading}
                    onClick={() => handleModeSelect('fast')}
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
                    onClick={() => handleModeSelect('accurate')}
                    title={
                      accurateAvailable
                        ? 'Ghép thêm BAAI/bge-m3 đóng băng (F1 cao nhất, chạy chậm hơn trên CPU)'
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
              {mode === 'accurate' && !accurateLoaded && (
                <div className="font-mono text-[11px] text-amber-200/90 glass-well rounded-lg px-2.5 py-1.5">
                  Lần đầu dùng chế độ Chính xác sẽ mất thêm thời gian nạp model…
                </div>
              )}
            </div>

            {/* BASELINE COMPARISON TOGGLE */}
            <label className="flex items-center gap-2 text-xs font-mono text-slate-200/85 cursor-pointer select-none pt-0.5">
              <input
                type="checkbox"
                checked={forceFallback}
                onChange={(e) => handleFallbackToggle(e.target.checked)}
                className="accent-sky-400 w-3.5 h-3.5 rounded cursor-pointer"
              />
              <span>Chạy nhanh Baseline TF-IDF (so sánh trực tiếp)</span>
            </label>
          </div>

          {/* SEGMENTED TRACE + GLOSSY CTA */}
          <div className="relative z-10 space-y-3 pt-2.5 border-t border-white/15">
            <div className="glass-well rounded-xl p-2.5 font-mono text-xs space-y-1">
              <div className="flex items-center justify-between text-slate-300/80">
                <span>TIỀN XỬ LÝ (pyvi + teencode):</span>
                <span className={result?.is_no_content ? 'text-amber-300' : 'text-emerald-300'}>
                  {result?.is_no_content ? 'NO_CONTENT' : 'PII_SAFE'}
                </span>
              </div>
              <div className="text-sky-100/95 break-words leading-snug min-h-[2.25rem]">
                {loading && !result
                  ? 'Đang trích xuất Frozen PhoBERT & chạy ML Ensemble 5×4...'
                  : result?.segmented_text || result?.cleaned_text || '—'}
              </div>
            </div>

            <button
              type="button"
              disabled={loading}
              onClick={() => runPredict(text, starRating, forceFallback, mode)}
              className="glossy-cta w-full py-2.5 px-4 rounded-xl font-mono text-xs font-bold tracking-wider uppercase transition cursor-pointer flex items-center justify-center gap-2"
            >
              {loading ? (
                <>
                  <span className="w-3.5 h-3.5 border-2 border-white/40 border-t-white rounded-full animate-spin" />
                  <span>ĐANG SUY LUẬN 5×4 ABSA...</span>
                </>
              ) : (
                <span>⚡ PHÂN TÍCH MA TRẬN 5×4 // RUN ENGINE</span>
              )}
            </button>
          </div>
        </div>

        {/* TELEMETRY + SHAP SUMMARY (RIGHT 7 COLS) */}
        <div className="lg:col-span-7 space-y-4 flex flex-col justify-between">
          {/* 4 LIQUID GLASS KPI CARDS */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="liquid-glass rounded-2xl p-3.5 space-y-1">
              <div className="relative z-10 font-mono text-xs text-slate-300/85">TỔNG QUAN</div>
              <div
                className={`relative z-10 text-base font-bold font-mono ${
                  result ? overallColorClass(result.overall_sentiment) : 'text-slate-300'
                }`}
              >
                {result ? result.overall_sentiment : '—'}
              </div>
              <div className="relative z-10 text-xs text-slate-200/75">
                {result
                  ? `${result.neg_count} Tiêu cực · ${posCount} Tích cực${neuCount ? ` · ${neuCount} TB` : ''}`
                  : 'Đang chờ kết quả'}
              </div>
            </div>

            <div className="liquid-glass rounded-2xl p-3.5 space-y-1">
              <div className="relative z-10 font-mono text-xs text-slate-300/85">KHIẾU NẠI NGẦM</div>
              <div className={`relative z-10 text-base font-bold font-mono ${silent?.cls ?? 'text-slate-300'}`}>
                {silent?.label ?? '—'}
              </div>
              <div className="relative z-10 text-xs text-slate-200/75">
                {silent?.sub ?? 'Đang chờ kết quả'}
              </div>
            </div>

            <div className="liquid-glass rounded-2xl p-3.5 space-y-1">
              <div className="relative z-10 font-mono text-xs text-slate-300/85">KIỂM DUYỆT</div>
              <div
                className={`relative z-10 text-base font-bold font-mono ${
                  !result
                    ? 'text-slate-300'
                    : result.needs_review
                      ? 'text-amber-300'
                      : 'text-emerald-300'
                }`}
              >
                {!result ? '—' : result.needs_review ? 'NEEDS_REVIEW' : 'AUTO_PASS'}
              </div>
              <div className="relative z-10 text-xs text-slate-200/75 font-mono tabular-nums">
                {!result
                  ? '—'
                  : result.min_aspect_conf !== null
                    ? `min_conf = ${result.min_aspect_conf.toFixed(3)} ${result.needs_review ? '<' : '≥'} τ`
                    : 'Baseline (không xác suất)'}
              </div>
            </div>

            <div className="liquid-glass rounded-2xl p-3.5 space-y-1">
              <div className="relative z-10 font-mono text-xs text-slate-300/85">
                {result?.mode === 'accurate' ? '🎯 CHÍNH XÁC' : '⚡ NHANH / T-SCALE'}
              </div>
              <div className="relative z-10 text-base font-bold font-mono text-sky-200 tabular-nums">
                {result ? `${result.latency_ms.toFixed(1)} ms` : '—'}
              </div>
              <div className="relative z-10 text-xs text-slate-200/75 font-mono truncate" title={result?.model_used ?? tempsLabel}>
                {result ? result.model_used : tempsLabel}
              </div>
            </div>
          </div>

          {/* SHAP TOKEN INSPECTOR */}
          <div className="liquid-glass rounded-2xl p-4 md:p-5 space-y-3 flex-1 flex flex-col justify-between">
            <div className="relative z-10 flex flex-wrap items-center justify-between gap-2 border-b border-white/15 pb-2.5">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200/90">
                [GIẢI THÍCH TỪ KHÓA SHAP // CLASS_IDX=0 (NEGATIVE)]
              </span>
              <span className="font-mono text-xs text-slate-300/85">
                {result ? `Engine: ${result.model_used}` : tempsLabel}
              </span>
            </div>

            <div className="relative z-10 flex flex-wrap gap-2 py-1 min-h-[2.5rem] items-center">
              {loading && !result ? (
                <span className="font-mono text-xs text-slate-300/75">Đang tính trọng số SHAP...</span>
              ) : result?.shap_tokens?.length ? (
                result.shap_tokens.map((s, idx) => {
                  const isNeg = s.direction === 'negative';
                  return (
                    <span
                      key={`${s.token}-${idx}`}
                      className={`px-2.5 py-1 rounded-lg font-mono text-xs font-medium inline-flex items-center gap-1.5 ${
                        isNeg ? 'jewel-neg' : 'jewel-pos'
                      }`}
                    >
                      <span>{s.token}</span>
                      <span className="opacity-85 tabular-nums">
                        {s.weight > 0 ? `+${s.weight.toFixed(2)}` : s.weight.toFixed(2)}
                      </span>
                    </span>
                  );
                })
              ) : (
                <span className="font-mono text-xs text-slate-300/75">
                  Không có từ khóa SHAP nổi bật cho bình luận này.
                </span>
              )}
            </div>

            <div className="relative z-10 glass-well rounded-xl p-3 flex flex-wrap items-center justify-between gap-3 text-xs">
              <span className="text-slate-100/90 leading-relaxed flex-1">
                {result ? buildAuditMessage(result) : 'Chọn một mẫu thử hoặc nhập bình luận rồi nhấn Phân tích.'}
              </span>
              <span className="font-mono text-xs shrink-0 px-2.5 py-1 rounded-lg jewel-none tabular-nums">
                FEEDBACK_LOG: {feedbackCount} mục
              </span>
            </div>

            {feedbackError && (
              <div className="relative z-10 font-mono text-xs text-rose-300">{feedbackError}</div>
            )}
          </div>
        </div>
      </div>

      {/* 5x4 PROBABILITY MATRIX GLASS TABLE */}
      <div className="liquid-glass rounded-2xl overflow-hidden">
        <div className="relative z-10 px-5 py-3.5 border-b border-white/15 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-sky-200">
              [BẢNG MA TRẬN 5 KHÍA CẠNH × 4 TRẠNG THÁI]
            </span>
            <span className="font-mono text-xs text-slate-300/80">
              (P0: Không có · P1: Tiêu cực · P2: Trung lập · P3: Tích cực)
            </span>
          </div>
          <button
            type="button"
            onClick={() => setShowJson((v) => !v)}
            className="glass-well px-3 py-1.5 rounded-lg text-xs font-mono text-sky-200 hover:text-white transition cursor-pointer"
          >
            {showJson ? '{ } ẨN JSON TRẢ VỀ' : '{ } XEM JSON TRẢ VỀ'}
          </button>
        </div>

        <div className="relative z-10 overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-white/15 font-mono text-xs text-slate-300/85 uppercase bg-slate-950/25">
                <th className="py-3 px-5">Khía cạnh phần cứng / dịch vụ</th>
                <th className="py-3 px-3">Nhãn dự đoán</th>
                <th className="py-3 px-4">Xác suất hiệu chuẩn 4 lớp (P0..P3)</th>
                <th className="py-3 px-3 text-right">Độ tin cậy</th>
                <th className="py-3 px-5 text-right">Phản hồi Đúng/Sai</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10 text-sm">
              {!result ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center font-mono text-xs text-slate-300/75">
                    {loading ? 'Đang tải ma trận xác suất 5×4...' : 'Chưa có dữ liệu dự đoán.'}
                  </td>
                </tr>
              ) : (
                result.aspects.map((asp) => {
                  const st = STATE_META[asp.label_id] ?? STATE_META[0];
                  const vote = aspectVotes[asp.code];
                  return (
                    <tr key={asp.code} className="hover:bg-white/5 transition">
                      <td className="py-3.5 px-5">
                        <div className="font-medium text-white">{asp.name_vi}</div>
                        <div className="font-mono text-xs text-sky-200/75">{asp.code}</div>
                      </td>

                      <td className="py-3.5 px-3">
                        <span
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg font-mono text-xs font-semibold ${st.cls}`}
                        >
                          {asp.label_vi || st.label}
                        </span>
                        {asp.low_confidence && (
                          <div className="font-mono text-xs text-amber-300 mt-1">
                            ⚠ {asp.label_id === 0 ? 'nghi sót' : 'cần kiểm'} (&lt;{threshold.toFixed(4)})
                          </div>
                        )}
                      </td>

                      <td className="py-3.5 px-4 min-w-[280px]">
                        {asp.probs ? (
                          <div className="grid grid-cols-4 gap-2.5">
                            {asp.probs.map((p, i) => {
                              const pct = Math.round(p * 100);
                              const active = i === asp.label_id;
                              return (
                                <div key={i} className="space-y-1">
                                  <div
                                    className={`flex justify-between font-mono text-xs tabular-nums ${
                                      active ? 'font-bold text-white' : 'text-slate-300/75'
                                    }`}
                                  >
                                    <span>P{i}</span>
                                    <span>{p.toFixed(3)}</span>
                                  </div>
                                  <div className="h-1.5 rounded-full bg-slate-950/50 overflow-hidden border border-white/10">
                                    <div
                                      className="h-full rounded-full transition-all duration-300"
                                      style={{
                                        width: `${Math.max(pct, 4)}%`,
                                        background: STATE_META[i].bar,
                                        boxShadow: `0 0 8px ${STATE_META[i].bar}`,
                                      }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        ) : (
                          <span className="font-mono text-xs text-slate-300/75">
                            Baseline TF-IDF (chế độ đối chứng nhanh)
                          </span>
                        )}
                      </td>

                      <td className="py-3.5 px-3 text-right font-mono tabular-nums">
                        {asp.confidence !== null ? (
                          <span className={`font-bold ${asp.low_confidence ? 'text-amber-300' : 'text-sky-100'}`}>
                            {(asp.confidence * 100).toFixed(1)}%
                          </span>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>

                      <td className="py-3.5 px-5 text-right">
                        <div className="inline-flex gap-1.5">
                          <button
                            type="button"
                            onClick={() => handleFeedback(asp.code, asp.label_vi || st.label, true)}
                            className={`px-2.5 py-1 rounded-lg font-mono text-xs cursor-pointer transition ${
                              vote === 'ok'
                                ? 'jewel-pos font-semibold'
                                : vote === 'err'
                                  ? 'glass-well text-slate-400 opacity-60 hover:opacity-100'
                                  : 'glass-well text-slate-200 hover:text-emerald-200'
                            }`}
                          >
                            ✓ Đúng
                          </button>
                          <button
                            type="button"
                            onClick={() => handleFeedback(asp.code, asp.label_vi || st.label, false)}
                            className={`px-2.5 py-1 rounded-lg font-mono text-xs cursor-pointer transition ${
                              vote === 'err'
                                ? 'jewel-neg font-semibold'
                                : vote === 'ok'
                                  ? 'glass-well text-slate-400 opacity-60 hover:opacity-100'
                                  : 'glass-well text-slate-200 hover:text-rose-200'
                            }`}
                          >
                            ✕ Sai
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* COLLAPSIBLE RAW JSON */}
        {showJson && (
          <div className="relative z-10 border-t border-white/15 p-4 bg-slate-950/55">
            <div className="flex items-center justify-between mb-2">
              <span className="font-mono text-xs text-sky-300">POST /api/predict → 200 OK</span>
              <span className="font-mono text-xs text-emerald-300">JSON_SAFE (None, không chứa NaN)</span>
            </div>
            <pre className="font-mono text-xs overflow-x-auto leading-relaxed text-sky-100 max-h-96 overflow-y-auto">
              {result ? JSON.stringify(result, null, 2) : 'null'}
            </pre>
          </div>
        )}
      </div>
    </section>
  );
}
