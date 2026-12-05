import { useCallback, useEffect, useRef, useState } from 'react';
import {
  STATE_META,
  parseApiError,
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
    label: 'Khiếu nại ngầm 5★',
    stars: 5,
    text: 'Giao hàng nhanh đóng gói kỹ cho shop 5 sao, nhưng pin tụt khá nhanh còn máy chạy hơi nóng.',
  },
  {
    label: 'Đánh giá lẫn lộn 3★',
    stars: 3,
    text: 'Mới mua hôm qua chưa kịp test kỹ pin, thấy màn hình hơi ám vàng nhẹ còn bh chưa rõ sao.',
  },
  {
    label: 'Khen toàn diện 5★',
    stars: 5,
    text: 'Máy mượt chiến game ổn áp, màn AMOLED nét căng, pin trâu dùng cả ngày mới sạc.',
  },
];

function overallBadgeClass(sentiment: string): string {
  if (sentiment.includes('Tiêu cực')) return 'jewel-neg';
  if (sentiment.includes('Tích cực')) return 'jewel-pos';
  if (sentiment.includes('Hỗn hợp') || sentiment.includes('Trung lập')) return 'jewel-neu';
  return 'jewel-none';
}

function silentSummary(level: string, starRating: number | null) {
  if (level === 'Cao') {
    return {
      title: 'Có khiếu nại ngầm (Mức Cao)',
      cls: 'text-rose-200 bg-rose-500/20 border-rose-400/40',
      desc: `Khách chấm ${starRating ?? '4–5'} sao nhưng vẫn phàn nàn lỗi trong nội dung.`,
    };
  }
  if (level === 'Nhẹ') {
    return {
      title: 'Có góp ý nhẹ trong đánh giá cao',
      cls: 'text-amber-200 bg-amber-500/20 border-amber-400/40',
      desc: `Khách chấm ${starRating ?? '4–5'} sao, chủ yếu khen nhưng có nhắc một điểm trừ nhỏ.`,
    };
  }
  if (level === 'Không') {
    return {
      title: 'Không có khiếu nại ngầm',
      cls: 'text-emerald-200 bg-emerald-500/15 border-emerald-400/35',
      desc: 'Nội dung đánh giá đồng nhất với số sao khách chọn.',
    };
  }
  return null;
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

  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const runPredict = useCallback(
    async (inputText: string, stars: number | null, activeMode: InferenceMode) => {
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

      try {
        const payload: PredictRequest = {
          text: trimmed,
          star_rating: stars,
          force_fallback: false,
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
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Không thể kết nối máy chủ.');
      } finally {
        if (abortRef.current === ac) setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    runPredict(PRESETS[0].text, PRESETS[0].stars, 'fast');
    return () => abortRef.current?.abort();
  }, [runPredict]);

  const handlePresetClick = (idx: number) => {
    const p = PRESETS[idx];
    setActivePreset(idx);
    setText(p.text);
    setStarRating(p.stars);
    runPredict(p.text, p.stars, mode);
  };

  const handleModeSelect = (nextMode: InferenceMode) => {
    onModeChange(nextMode);
    if (text.trim()) {
      runPredict(text, starRating, nextMode);
    }
  };

  const accurateAvailable = health?.modes?.accurate?.available ?? false;
  const accurateLoaded = health?.modes?.accurate?.loaded ?? false;

  const posAspects = result ? result.aspects.filter((a) => a.label_id === 3) : [];
  const negAspects = result ? result.aspects.filter((a) => a.label_id === 1) : [];
  const neuAspects = result ? result.aspects.filter((a) => a.label_id === 2) : [];
  const noneAspects = result ? result.aspects.filter((a) => a.label_id === 0) : [];
  const silent = result ? silentSummary(result.silent_complaint_level, result.star_rating) : null;

  return (
    <section className="space-y-4">
      {error && (
        <div className="liquid-glass rounded-2xl p-4 border-rose-400/40 flex flex-wrap items-center justify-between gap-3">
          <div className="relative z-10 text-sm text-rose-200">⚠ {error}</div>
          <button
            type="button"
            onClick={() => runPredict(text, starRating, mode)}
            className="relative z-10 jewel-neg px-3 py-1 rounded-lg text-xs font-semibold cursor-pointer"
          >
            Thử lại
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* INPUT PANEL */}
        <div className="lg:col-span-5 liquid-glass rounded-2xl p-5 space-y-4 flex flex-col justify-between">
          <div className="relative z-10 space-y-3.5">
            <h2 className="text-sm font-semibold text-sky-200 border-b border-white/15 pb-2.5">
              Nhập nội dung đánh giá
            </h2>

            <div className="space-y-1.5">
              <div className="text-xs text-slate-200/80">Hoặc chọn nhanh câu mẫu:</div>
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
                        : 'glass-well text-slate-200/85 hover:text-white'
                    } px-2.5 py-1 rounded-lg text-xs cursor-pointer transition disabled:opacity-60`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              rows={5}
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                setActivePreset(null);
              }}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                  e.preventDefault();
                  runPredict(text, starRating, mode);
                }
              }}
              className="w-full rounded-xl glass-well p-3 text-sm leading-relaxed text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-sky-400/60 resize-none"
              placeholder="Nhập bình luận của khách hàng về pin, màn hình, camera, hiệu năng, giá cả, bảo hành..."
            />

            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs text-slate-200/85">Số sao (tùy chọn):</span>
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
                    } px-2.5 py-1 rounded-lg text-xs cursor-pointer transition`}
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
                  } px-2.5 py-1 rounded-lg text-xs cursor-pointer transition`}
                >
                  Không có
                </button>
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs text-slate-200/85">Chế độ phân tích:</span>
                <div className="inline-flex gap-1.5" role="group" aria-label="Chọn chế độ phân tích">
                  <button
                    type="button"
                    aria-pressed={mode === 'fast'}
                    disabled={loading}
                    onClick={() => handleModeSelect('fast')}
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
                    onClick={() => handleModeSelect('accurate')}
                    title={
                      accurateAvailable
                        ? 'Độ chính xác cao hơn (chạy chậm hơn một chút)'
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
              {mode === 'accurate' && !accurateLoaded && (
                <div className="text-xs text-amber-200/90 glass-well rounded-lg px-2.5 py-1.5">
                  Lần đầu bật chế độ Chính xác sẽ mất thêm chút thời gian khởi động…
                </div>
              )}
            </div>
          </div>

          <div className="relative z-10 pt-2">
            <button
              type="button"
              disabled={loading}
              onClick={() => runPredict(text, starRating, mode)}
              className="glossy-cta w-full py-2.5 px-4 rounded-xl text-sm font-semibold transition cursor-pointer flex items-center justify-center gap-2"
            >
              {loading ? (
                <>
                  <span className="w-4 h-4 border-2 border-white/40 border-t-white rounded-full animate-spin" />
                  <span>Đang phân tích...</span>
                </>
              ) : (
                <span>Phân tích đánh giá</span>
              )}
            </button>
          </div>
        </div>

        {/* CLEAN TEXT RESULT PANEL */}
        <div className="lg:col-span-7 liquid-glass rounded-2xl p-5 space-y-4 flex flex-col justify-between">
          <div className="relative z-10 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/15 pb-2.5">
              <h2 className="text-sm font-semibold text-sky-200">Kết quả phân tích</h2>
              {result && (
                <span
                  className={`px-3 py-1 rounded-full text-xs font-semibold ${overallBadgeClass(
                    result.overall_sentiment
                  )}`}
                >
                  Đánh giá chung: {result.overall_sentiment}
                </span>
              )}
            </div>

            {!result ? (
              <div className="py-10 text-center text-sm text-slate-300/80">
                {loading ? 'Đang đọc và phân tích nội dung đánh giá...' : 'Nhập câu đánh giá rồi bấm Phân tích.'}
              </div>
            ) : result.is_no_content ? (
              <div className="glass-well rounded-xl p-4 text-sm text-amber-200">
                Bình luận này không có nhận xét cụ thể về sản phẩm hay dịch vụ.
              </div>
            ) : (
              <>
                {/* HUMAN-READABLE SUMMARY BY POLARITY */}
                <div className="space-y-2.5">
                  {posAspects.length > 0 && (
                    <div className="glass-well rounded-xl p-3.5 border border-emerald-400/25 flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-emerald-300 shrink-0">
                        ✓ Tích cực về:
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {posAspects.map((a) => (
                          <span
                            key={a.code}
                            className="jewel-pos px-2.5 py-0.5 rounded-lg text-xs font-medium"
                          >
                            {a.name_vi}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {negAspects.length > 0 && (
                    <div className="glass-well rounded-xl p-3.5 border border-rose-400/25 flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-rose-300 shrink-0">
                        ✕ Tiêu cực về:
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {negAspects.map((a) => (
                          <span
                            key={a.code}
                            className="jewel-neg px-2.5 py-0.5 rounded-lg text-xs font-medium"
                          >
                            {a.name_vi}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {neuAspects.length > 0 && (
                    <div className="glass-well rounded-xl p-3.5 border border-amber-400/25 flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-amber-300 shrink-0">
                        • Trung lập về:
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {neuAspects.map((a) => (
                          <span
                            key={a.code}
                            className="jewel-neu px-2.5 py-0.5 rounded-lg text-xs font-medium"
                          >
                            {a.name_vi}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {posAspects.length === 0 && negAspects.length === 0 && neuAspects.length === 0 && (
                    <div className="glass-well rounded-xl p-3.5 text-sm text-slate-200/85">
                      Không phát hiện nhận xét rõ ràng cho 5 khía cạnh chính.
                    </div>
                  )}
                </div>

                {/* SILENT COMPLAINT NOTICE (ONLY FOR 4-5 STARS) */}
                {silent && (
                  <div className={`rounded-xl p-3.5 border text-sm space-y-0.5 ${silent.cls}`}>
                    <div className="font-semibold">{silent.title}</div>
                    <div className="text-xs opacity-90">{silent.desc}</div>
                  </div>
                )}

                {/* KEYWORDS WITHOUT NUMBERS */}
                {result.shap_tokens?.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-xs text-slate-300/85">Từ ngữ nổi bật trong câu:</div>
                    <div className="flex flex-wrap gap-1.5">
                      {result.shap_tokens.map((s, idx) => (
                        <span
                          key={`${s.token}-${idx}`}
                          className={`px-2.5 py-0.5 rounded-lg text-xs font-medium ${
                            s.direction === 'negative' ? 'jewel-neg' : 'jewel-pos'
                          }`}
                        >
                          {s.token.replace(/_/g, ' ')}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* ALL 5 ASPECTS COMPACT LIST */}
                <div className="space-y-1.5 pt-1 border-t border-white/10">
                  <div className="text-xs text-slate-300/80">Chi tiết 5 khía cạnh:</div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {result.aspects.map((asp) => {
                      const st = STATE_META[asp.label_id] ?? STATE_META[0];
                      const dim = asp.label_id === 0;
                      return (
                        <div
                          key={asp.code}
                          className={`glass-well rounded-xl px-3 py-2 flex items-center justify-between gap-2 ${
                            dim ? 'opacity-65' : ''
                          }`}
                        >
                          <span className="text-xs font-medium text-white">{asp.name_vi}</span>
                          <span
                            className={`px-2 py-0.5 rounded-md text-xs font-semibold shrink-0 ${st.cls}`}
                          >
                            {asp.label_vi || st.label}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {noneAspects.length === 5 ? null : result.needs_review ? (
                  <div className="glass-well rounded-xl px-3.5 py-2.5 text-xs text-amber-200/95">
                    ⚠ Lưu ý: Câu đánh giá này có ý diễn đạt hơi mơ hồ, bạn nên đọc lại để xác nhận.
                  </div>
                ) : null}
              </>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
