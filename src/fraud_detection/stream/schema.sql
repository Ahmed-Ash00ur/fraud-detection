-- Several programs run this when they start. One at a time.
SELECT pg_advisory_xact_lock(20261224);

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
    frozen               TEXT CHECK (frozen IN ('payer', 'payee', 'device')),  -- by an analyst, before
    fraud_probability    DOUBLE PRECISION NOT NULL,
    raw_score            DOUBLE PRECISION NOT NULL,
    expected_cost_egp    DOUBLE PRECISION NOT NULL,
    review_value_egp     DOUBLE PRECISION NOT NULL,  -- what a review would save over the alternatives
    review_price_egp     DOUBLE PRECISION NOT NULL,  -- what it had to save to be chosen
    model_version        TEXT NOT NULL,
    reasons              JSONB,  -- the features that raised the score most; only REVIEW and BLOCK
    features             JSONB,  -- what the model saw; only REVIEW and BLOCK
    scored_at            TIMESTAMPTZ NOT NULL,
    stored_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS decisions_by_time ON decisions (event_ts);
CREATE INDEX IF NOT EXISTS decisions_worth_review ON decisions (event_ts) WHERE review_value_egp > 0;
CREATE INDEX IF NOT EXISTS decisions_by_payer ON decisions (payer_account_id, event_ts);
CREATE INDEX IF NOT EXISTS decisions_by_payee ON decisions (payee_id, event_ts);
CREATE INDEX IF NOT EXISTS decisions_by_device ON decisions (device_id, event_ts);
CREATE INDEX IF NOT EXISTS decisions_alerts ON decisions (decision, event_ts) WHERE decision <> 'APPROVE';

-- Verdicts are only added. The newest one of a payment counts, and `replaces` names the one before it,
-- so two analysts can never both answer the same one.
--
-- These labels are not a fair sample: a payment was chosen by its review value and price, which stay in
-- `decisions`. Retraining has to take that into account.
CREATE TABLE IF NOT EXISTS fraud_labels (
    label_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_id BIGINT NOT NULL REFERENCES decisions,
    replaces       BIGINT REFERENCES fraud_labels,
    is_fraud       BOOLEAN NOT NULL,
    typology       TEXT,
    label_source   TEXT NOT NULL DEFAULT 'ANALYST_REVIEW',
    analyst        TEXT NOT NULL,
    note           TEXT NOT NULL DEFAULT '',
    reported_at    TIMESTAMPTZ NOT NULL,  -- when it became known, on the clock of the payments
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_at   TIMESTAMPTZ,
    CHECK (is_fraud = (typology IS NOT NULL)),
    UNIQUE NULLS NOT DISTINCT (transaction_id, replaces)
);
CREATE INDEX IF NOT EXISTS labels_by_payment ON fraud_labels (transaction_id, label_id);
CREATE INDEX IF NOT EXISTS labels_unpublished ON fraud_labels (label_id) WHERE published_at IS NULL;

CREATE OR REPLACE VIEW current_labels AS
SELECT DISTINCT ON (transaction_id) * FROM fraud_labels ORDER BY transaction_id, label_id DESC;

-- What verdicts froze. Something frozen by two cases stays frozen until both lift it.
CREATE TABLE IF NOT EXISTS freezes (
    label_id    BIGINT NOT NULL REFERENCES fraud_labels,
    kind        TEXT NOT NULL CHECK (kind IN ('account', 'device')),
    entity_id   TEXT NOT NULL,
    live_at     TIMESTAMPTZ,  -- when scoring first saw it
    released_at TIMESTAMPTZ,
    PRIMARY KEY (label_id, kind, entity_id)
);
CREATE INDEX IF NOT EXISTS freezes_active ON freezes (kind, entity_id) WHERE released_at IS NULL;
