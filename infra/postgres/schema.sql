-- Investigation cases (AI-07). Runs once, when the compose Postgres initialises an empty data directory.
--
-- One case per transaction. The unique transaction id is what makes opening a case idempotent: the scorer delivers its
-- outcomes at least once, and an outcome delivered twice must still open a single case.
CREATE TABLE cases (
    id             bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_id text        NOT NULL UNIQUE,
    score          smallint    NOT NULL CHECK (score BETWEEN 0 AND 100),
    decision       text        NOT NULL CHECK (decision IN ('APPROVE', 'DECLINE')),
    -- The reasons the model's outcome gave, kept with the case so an analyst starts from why it exists.
    reasons        jsonb       NOT NULL,
    status         text        NOT NULL DEFAULT 'OPEN',
    opened_at      timestamptz NOT NULL DEFAULT now()
);

-- The analyst's queue: open cases, highest score first.
CREATE INDEX cases_open_by_score ON cases (score DESC, opened_at) WHERE status = 'OPEN';
