-- Investigation cases (AI-07) and their review (AI-15). Runs once, when the compose Postgres initialises an empty data
-- directory.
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
    status         text        NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'ESCALATED', 'APPROVED', 'REJECTED')),
    opened_at      timestamptz NOT NULL DEFAULT now()
);

-- The analyst's queue: open cases, highest score first.
CREATE INDEX cases_open_by_score ON cases (score DESC, opened_at) WHERE status = 'OPEN';

-- Human review (AI-15): every decision on a case - who made it, why, and the move it made - added and never changed. The
-- case's status moves in the same transaction, and only along the paths POST /cases/{id}/review allows.
CREATE TABLE case_reviews (
    id          bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    case_id     bigint      NOT NULL REFERENCES cases (id),
    action      text        NOT NULL CHECK (action IN ('APPROVE', 'REJECT', 'ESCALATE')),
    from_status text        NOT NULL,
    to_status   text        NOT NULL,
    reviewer    text        NOT NULL CHECK (reviewer <> ''),
    -- A decision nobody can explain is not a review.
    reason      text        NOT NULL CHECK (length(trim(reason)) > 0),
    reviewed_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX case_reviews_by_case ON case_reviews (case_id, reviewed_at);

-- Every scored transaction (AI-13), kept as the evidence an investigation looks things up in: what arrived, for which
-- customer, and what the model made of it. Written together with its case, when it earns one.
CREATE TABLE transactions (
    transaction_id text        PRIMARY KEY,
    customer_id    text,
    features       jsonb       NOT NULL,
    score          smallint    NOT NULL CHECK (score BETWEEN 0 AND 100),
    decision       text        NOT NULL CHECK (decision IN ('APPROVE', 'DECLINE')),
    reasons        jsonb       NOT NULL,
    scored_at      timestamptz NOT NULL DEFAULT now()
);

-- A customer's history, newest first.
CREATE INDEX transactions_by_customer ON transactions (customer_id, scored_at DESC);
