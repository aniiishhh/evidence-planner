-- Logical schema / independent SQLite reference. This is not the RocksDB engine.
PRAGMA foreign_keys = ON;
CREATE TABLE corpus_generation (
  id TEXT PRIMARY KEY, created_date TEXT NOT NULL, status TEXT NOT NULL,
  description TEXT NOT NULL
);
CREATE TABLE paper (
  id TEXT PRIMARY KEY, generation_id TEXT NOT NULL REFERENCES corpus_generation(id),
  title TEXT NOT NULL, year INTEGER NOT NULL, pdf_path TEXT NOT NULL,
  pdf_sha256 TEXT NOT NULL, pdf_pages INTEGER NOT NULL CHECK(pdf_pages > 0),
  source_url TEXT NOT NULL
);
CREATE TABLE benchmark (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, version TEXT,
  version_status TEXT NOT NULL CHECK(version_status IN ('known','unknown'))
);
CREATE TABLE method (
  id TEXT PRIMARY KEY, name TEXT NOT NULL
);
CREATE TABLE method_configuration (
  id TEXT PRIMARY KEY, method_id TEXT NOT NULL REFERENCES method(id),
  base_model TEXT, agent_kind TEXT NOT NULL CHECK(agent_kind IN ('machine','human')),
  settings_json TEXT NOT NULL
);
CREATE TABLE evidence (
  id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES paper(id),
  page INTEGER NOT NULL CHECK(page > 0), label TEXT NOT NULL,
  evidence_type TEXT NOT NULL CHECK(evidence_type IN ('table','text','chart')),
  locator_json TEXT NOT NULL, bbox_json TEXT,
  review_status TEXT NOT NULL,
  review_method TEXT NOT NULL
);
CREATE TABLE configuration_evidence (
  configuration_id TEXT NOT NULL REFERENCES method_configuration(id),
  evidence_id TEXT NOT NULL REFERENCES evidence(id), relation TEXT NOT NULL,
  PRIMARY KEY(configuration_id,evidence_id,relation)
);
CREATE TABLE evaluation_context (
  id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES paper(id),
  benchmark_id TEXT NOT NULL REFERENCES benchmark(id),
  task_count INTEGER CHECK(task_count > 0), task_set_id TEXT,
  task_set_status TEXT NOT NULL, subset TEXT NOT NULL,
  evaluator_revision TEXT, protocol_json TEXT NOT NULL,
  compatibility_status TEXT NOT NULL
);
CREATE TABLE metric (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, normalized_unit TEXT NOT NULL,
  direction TEXT CHECK(direction IN ('higher','lower') OR direction IS NULL),
  definition_json TEXT NOT NULL
);
CREATE TABLE observation (
  id TEXT PRIMARY KEY, configuration_id TEXT NOT NULL REFERENCES method_configuration(id),
  context_id TEXT NOT NULL REFERENCES evaluation_context(id),
  metric_id TEXT NOT NULL REFERENCES metric(id),
  evidence_id TEXT NOT NULL REFERENCES evidence(id),
  raw_value TEXT NOT NULL, raw_unit TEXT NOT NULL,
  normalized_value TEXT NOT NULL, normalization_factor TEXT NOT NULL,
  printed_decimal_places INTEGER NOT NULL CHECK(printed_decimal_places >= 0),
  source_origin TEXT NOT NULL CHECK(source_origin IN ('measured_in_paper','reported_baseline','prose_claim','human_reference')),
  validation_status TEXT NOT NULL, conflict_group TEXT,
  result_identity_status TEXT NOT NULL, is_synthetic INTEGER NOT NULL CHECK(is_synthetic IN (0,1))
);
CREATE TABLE source_conflict (
  id TEXT PRIMARY KEY, description TEXT NOT NULL,
  resolution_status TEXT NOT NULL CHECK(resolution_status IN ('unresolved','resolved'))
);
CREATE TABLE conflict_member (
  conflict_id TEXT NOT NULL REFERENCES source_conflict(id),
  observation_id TEXT NOT NULL REFERENCES observation(id),
  PRIMARY KEY(conflict_id,observation_id)
);
CREATE TABLE text_chunk (
  id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES evidence(id),
  content TEXT NOT NULL, representation TEXT NOT NULL
);
CREATE TABLE configuration_text (
  configuration_id TEXT NOT NULL REFERENCES method_configuration(id),
  chunk_id TEXT NOT NULL REFERENCES text_chunk(id), relation TEXT NOT NULL,
  PRIMARY KEY(configuration_id,chunk_id,relation)
);
CREATE TABLE capability_annotation (
  configuration_id TEXT NOT NULL REFERENCES method_configuration(id),
  predicate_id TEXT NOT NULL, value TEXT NOT NULL CHECK(value IN ('true','false','unknown')),
  evidence_id TEXT NOT NULL REFERENCES evidence(id),
  annotation_policy TEXT NOT NULL, review_status TEXT NOT NULL,
  PRIMARY KEY(configuration_id,predicate_id,annotation_policy)
);
CREATE TABLE extraction_manifest (
  paper_id TEXT PRIMARY KEY REFERENCES paper(id),
  selected_regions_json TEXT NOT NULL, extraction_method TEXT NOT NULL,
  coverage_scope TEXT NOT NULL, original_pdf_recall REAL,
  review_note TEXT NOT NULL
);
-- Contracts for later ingestion. No embeddings or digitized charts exist yet.
CREATE TABLE embedding_reference (
  id TEXT PRIMARY KEY, generation_id TEXT NOT NULL REFERENCES corpus_generation(id),
  chunk_id TEXT REFERENCES text_chunk(id), observation_id TEXT REFERENCES observation(id),
  model_id TEXT NOT NULL, resolved_model_version TEXT, template_hash TEXT NOT NULL,
  dimensions INTEGER NOT NULL CHECK(dimensions > 0), normalization TEXT NOT NULL,
  index_generation TEXT NOT NULL, vector_position INTEGER NOT NULL,
  CHECK((chunk_id IS NOT NULL) != (observation_id IS NOT NULL)),
  UNIQUE(index_generation,vector_position)
);
CREATE TABLE chart_series (
  id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES evidence(id),
  label TEXT NOT NULL, x_unit TEXT, y_unit TEXT, x_scale TEXT, y_scale TEXT,
  approximation_policy TEXT NOT NULL
);
CREATE TABLE chart_point (
  series_id TEXT NOT NULL REFERENCES chart_series(id), ordinal INTEGER NOT NULL,
  x_raw TEXT NOT NULL, y_raw TEXT, y_lower TEXT, y_upper TEXT,
  PRIMARY KEY(series_id,ordinal)
);
-- Reference indexes only. Production RocksDB equivalents are specified in docs/pilot/schema.md.
CREATE INDEX observation_context_metric ON observation(context_id,metric_id);
CREATE INDEX observation_configuration ON observation(configuration_id);
CREATE INDEX evaluation_benchmark ON evaluation_context(benchmark_id);
CREATE INDEX capability_predicate ON capability_annotation(predicate_id,value);
