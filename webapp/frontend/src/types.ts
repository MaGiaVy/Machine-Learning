export type InferenceMode = 'fast' | 'accurate';

export interface ModeFastStatus {
  available: boolean;
  model: string;
  ms_per_row: number | null;
}

export interface ModeAccurateStatus {
  available: boolean;
  loaded: boolean;
  max_excel_rows: number;
  ms_per_row: number | null;
}

export interface HealthResponse {
  status: string;
  active_model: string;
  phobert_available: boolean;
  baseline_family: string;
  review_conf_threshold: number;
  temps: number[];
  modes?: {
    fast: ModeFastStatus;
    accurate: ModeAccurateStatus;
  };
}

export interface AspectPrediction {
  aspect_id: number;
  code: string;
  col_vi: string;
  name_vi: string;
  label_id: number; // 0=Không có, 1=Tiêu cực, 2=Trung lập, 3=Tích cực
  label_vi: string;
  confidence: number | null;
  low_confidence: boolean;
  probs: [number, number, number, number] | null;
}

export interface ShapToken {
  token: string;
  weight: number;
  direction: 'negative' | 'positive';
}

export interface PredictRequest {
  text: string;
  star_rating: number | null;
  force_fallback?: boolean;
  mode?: InferenceMode;
}

export interface PredictResponse {
  mode?: InferenceMode;
  model_used: string;
  latency_ms: number;
  star_rating: number | null;
  cleaned_text: string;
  segmented_text: string;
  is_no_content: boolean;
  overall_sentiment: string;
  neg_count: number;
  silent_complaint_level: string; // 'N/A' | 'Không' | 'Nhẹ' | 'Cao'
  is_hidden_high: boolean;
  needs_review: boolean;
  min_aspect_conf: number | null;
  aspects_to_review: string | null;
  review_conf_threshold: number;
  aspects: AspectPrediction[];
  shap_tokens: ShapToken[];
}

export interface FeedbackRequest {
  text_cleaned: string;
  star_rating: number | null;
  aspect_code: string;
  predicted_label: string;
  is_correct: boolean;
}

export interface ExcelSample {
  filename: string;
  size_bytes: number;
}

export interface ExcelSamplesResponse {
  samples: ExcelSample[];
}

export interface ExcelDiagnostics {
  format: string;
  sheet_name: string;
  header_row: number;
  text_columns: string[];
  star_column: string | null;
  pii_masked_columns: string[];
  total_rows: number;
  silent_high_count: number;
  silent_mild_count: number;
  needs_review_count: number;
}

export interface ExcelPreviewRow {
  row_index: number;
  review_text: string;
  star_rating: number | null;
  overall_sentiment: string;
  silent_complaint_level: string;
  needs_review: boolean;
  min_aspect_conf: number | null;
  aspects: Record<string, string>;
}

export interface ExcelAnalyzeResponse {
  mode?: InferenceMode;
  file_id: string;
  filename: string;
  download_url: string;
  model_used: string;
  latency_ms: number;
  diagnostics: ExcelDiagnostics;
  preview_rows: ExcelPreviewRow[];
}

export interface InsightsMetadata {
  dataset: string;
  calibration: {
    temps: number[];
    review_budget: number;
    review_conf_threshold: number;
  };
  needs_review_test: {
    test_flag_rate: number;
    test_precision: number;
    test_error_recall: number;
  };
  phobert_absa_v4: {
    absa_macro_f1: number;
    absa_micro_f1: number;
    mean_4cls_macro_f1: number;
    per_aspect_4cls_f1: number[];
    review_exact_match: number;
    paired_bootstrap_ci_vs_baseline: {
      diff_mean: number;
      diff_ci95: [number, number];
    };
    silent_complaint_dist_test: Record<string, number>;
  };
  baseline_absa_v4: {
    absa_macro_f1: number;
    mean_4cls_macro_f1: number;
    per_aspect_4cls_f1: number[];
    family: string;
  };
}

export interface InsightCluster {
  cluster_id: number;
  aspect_id: number;
  aspect_cluster: string;
  negative_count: number;
  pct_of_test_reviews: number;
  extracted_keywords: string;
  sample_reviews: string;
  recommended_action: string;
}

export interface ResearchFigure {
  filename: string;
  title: string;
  url: string;
}

export interface InsightsResponse {
  metadata: InsightsMetadata;
  clusters: InsightCluster[];
  figures: ResearchFigure[];
}

export const STATE_META = [
  { label: 'Không có', cls: 'jewel-none', bar: '#94a3b8' },
  { label: 'Tiêu cực', cls: 'jewel-neg', bar: '#fb7185' },
  { label: 'Trung lập', cls: 'jewel-neu', bar: '#fbbf24' },
  { label: 'Tích cực', cls: 'jewel-pos', bar: '#34d399' },
] as const;

export const ASPECT_ORDER = [
  { code: 'PERF_FEAT', label: 'PERF_FEAT (Hiệu năng & Vi xử lý)' },
  { code: 'SCREEN_CAM', label: 'SCREEN_CAM (Màn hình & Camera)' },
  { code: 'BATTERY', label: 'BATTERY (Thời lượng Pin & Sạc)' },
  { code: 'PRICE_SER', label: 'PRICE_SER (Giá cả & Hậu mãi)' },
  { code: 'DESIGN_GEN', label: 'DESIGN_GEN (Thiết kế & Tổng quan)' },
] as const;

export async function parseApiError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === 'string') return body.detail;
    if (body?.detail) return JSON.stringify(body.detail);
  } catch {
    // Non-JSON body fallback
  }
  return `HTTP ${res.status} ${res.statusText}`;
}
