CREATE TABLE IF NOT EXISTS decisions (
    transaction_id       BIGINT PRIMARY KEY,
    event_ts             TIMESTAMPTZ NOT NULL,
    channel              TEXT NOT NULL,
    payer_account_id     TEXT NOT NULL,
    payee_id             TEXT NOT NULL,
    payee_type           TEXT NOT NULL,
    amount               NUMERIC(12, 2) NOT NULL,
    payer_balance_before NUMERIC(15, 2) NOT NULL,
    device_id            TEXT,
    ip_subnet_24         TEXT,
    mcc                  TEXT NOT NULL,
    auth_method          TEXT NOT NULL,
    decision             TEXT NOT NULL CHECK (decision IN ('APPROVE', 'REVIEW', 'BLOCK')),
    fraud_probability    DOUBLE PRECISION NOT NULL,
    raw_score            DOUBLE PRECISION NOT NULL,
    expected_cost_egp    DOUBLE PRECISION NOT NULL,
    review_value_egp     DOUBLE PRECISION NOT NULL,  -- what a review would save over the alternatives
    review_price_egp     DOUBLE PRECISION NOT NULL,  -- what it had to save to be chosen
    model_version        TEXT NOT NULL,
    reasons              JSONB,  -- the features that raised the score most; only REVIEW and BLOCK
    scored_at            TIMESTAMPTZ NOT NULL,
    stored_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS decisions_by_time ON decisions (event_ts);
CREATE INDEX IF NOT EXISTS decisions_worth_review ON decisions (event_ts) WHERE review_value_egp > 0;
CREATE INDEX IF NOT EXISTS decisions_by_payer ON decisions (payer_account_id, event_ts);
CREATE INDEX IF NOT EXISTS decisions_by_payee ON decisions (payee_id, event_ts);
