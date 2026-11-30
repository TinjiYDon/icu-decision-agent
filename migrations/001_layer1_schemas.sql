-- Layer 1 schema (P0) for icu_decision
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS feat;
CREATE SCHEMA IF NOT EXISTS label;
CREATE SCHEMA IF NOT EXISTS model;
CREATE SCHEMA IF NOT EXISTS app;

GRANT USAGE ON SCHEMA staging, feat, label, model, app TO icu_dev;
GRANT ALL ON ALL TABLES IN SCHEMA staging, feat, label, model, app TO icu_dev;
ALTER DEFAULT PRIVILEGES IN SCHEMA staging GRANT ALL ON TABLES TO icu_dev;
ALTER DEFAULT PRIVILEGES IN SCHEMA feat GRANT ALL ON TABLES TO icu_dev;
ALTER DEFAULT PRIVILEGES IN SCHEMA label GRANT ALL ON TABLES TO icu_dev;
ALTER DEFAULT PRIVILEGES IN SCHEMA model GRANT ALL ON TABLES TO icu_dev;
ALTER DEFAULT PRIVILEGES IN SCHEMA app GRANT ALL ON TABLES TO icu_dev;

-- P0/V3 特征与标签表（显式保留患者与时间因果元数据列）
CREATE TABLE IF NOT EXISTS feat.sample_matrix (
    stay_id      BIGINT NOT NULL,
    hour_index   INT NOT NULL,
    subject_id   BIGINT,
    intime       TIMESTAMP,
    outtime      TIMESTAMP,
    deathtime    TIMESTAMP,
    feature_json JSONB,
    PRIMARY KEY (stay_id, hour_index)
);

ALTER TABLE feat.sample_matrix ADD COLUMN IF NOT EXISTS subject_id BIGINT;
ALTER TABLE feat.sample_matrix ADD COLUMN IF NOT EXISTS intime TIMESTAMP;
ALTER TABLE feat.sample_matrix ADD COLUMN IF NOT EXISTS outtime TIMESTAMP;
ALTER TABLE feat.sample_matrix ADD COLUMN IF NOT EXISTS deathtime TIMESTAMP;

CREATE TABLE IF NOT EXISTS label.mortality_12h (
    stay_id     BIGINT NOT NULL,
    hour_index  INT NOT NULL,
    subject_id  BIGINT,
    intime      TIMESTAMP,
    outtime     TIMESTAMP,
    deathtime   TIMESTAMP,
    label       SMALLINT NOT NULL,
    PRIMARY KEY (stay_id, hour_index)
);

ALTER TABLE label.mortality_12h ADD COLUMN IF NOT EXISTS subject_id BIGINT;
ALTER TABLE label.mortality_12h ADD COLUMN IF NOT EXISTS intime TIMESTAMP;
ALTER TABLE label.mortality_12h ADD COLUMN IF NOT EXISTS outtime TIMESTAMP;
ALTER TABLE label.mortality_12h ADD COLUMN IF NOT EXISTS deathtime TIMESTAMP;

CREATE TABLE IF NOT EXISTS model.registry (
    id          SERIAL PRIMARY KEY,
    name        TEXT NOT NULL,
    version     TEXT NOT NULL,
    path        TEXT NOT NULL,
    metrics     JSONB,
    created_at  TIMESTAMPTZ DEFAULT now()
);
