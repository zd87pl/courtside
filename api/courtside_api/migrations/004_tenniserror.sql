-- TennisError extension: dual worker-kind routing, source retention override,
-- and immutable-substitution clip QA audit reviews.
-- Every statement is idempotent so bootstrap() can run cleanly on existing DBs.

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS job_type text NOT NULL DEFAULT 'vlm_analyze';
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS worker_kind text NOT NULL DEFAULT 'cpu';
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS retain_source_after_job boolean NOT NULL DEFAULT false;

CREATE INDEX IF NOT EXISTS jobs_queue_kind_idx ON jobs (worker_kind, queued_at)
    WHERE status = 'queued' AND cancel_requested = false;

CREATE TABLE IF NOT EXISTS clip_qa_reviews (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id       uuid NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    clip_id      text NOT NULL,
    status       text NOT NULL CHECK (status IN ('pending', 'attached', 'needs_review', 'flagged')),
    reasons      jsonb NOT NULL DEFAULT '[]'::jsonb,
    notes        text NOT NULL DEFAULT '',
    reviewed_by  text,
    reviewed_at  timestamptz NOT NULL DEFAULT now(),
    substituted  boolean NOT NULL DEFAULT false CHECK (substituted = false)
);

CREATE INDEX IF NOT EXISTS clip_qa_reviews_job_clip_idx
    ON clip_qa_reviews (job_id, clip_id, reviewed_at DESC);
