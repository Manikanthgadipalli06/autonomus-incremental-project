-- AegisLake™ – backend/schema.sql
-- MySQL 8.0 DDL for aegislake_db
-- Team ID: DEAI-09
--
-- Usage:
--   mysql -u root -p < backend/schema.sql
-- Or via MySQL Workbench / DBeaver.

CREATE DATABASE IF NOT EXISTS aegislake_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE aegislake_db;

-- ─────────────────────────── Users / Grants ───────────────────────────────
-- Create the application user (skip if already exists)
CREATE USER IF NOT EXISTS 'aegislake'@'%' IDENTIFIED BY 'aegislake_pw';
GRANT ALL PRIVILEGES ON aegislake_db.* TO 'aegislake'@'%';
FLUSH PRIVILEGES;

-- ─────────────────────────── FSM Audit Ledger ─────────────────────────────
-- Append-only log of every FSM state transition.
-- Never UPDATE or DELETE from this table.
CREATE TABLE IF NOT EXISTS fsm_audit_ledger (
    id          BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    from_state  VARCHAR(32)  NOT NULL,
    to_state    VARCHAR(32)  NOT NULL,
    event       VARCHAR(64)  NOT NULL,
    ts          DATETIME(6)  NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    fault_flags JSON         NOT NULL DEFAULT ('{}'),
    INDEX idx_to_state (to_state),
    INDEX idx_ts       (ts)
) ENGINE=InnoDB
  CHARACTER SET utf8mb4
  COMMENT='Immutable FSM transition audit trail – DEAI-09';


-- ─────────────────────────── High-Water Mark Registry ─────────────────────
-- Records every watermark advancement. Enables crash-recovery bootstrap.
CREATE TABLE IF NOT EXISTS system_watermark_registry (
    id          BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    watermark   DOUBLE       NOT NULL,
    source      VARCHAR(128) DEFAULT 'fsm',
    recorded_at DATETIME(6)  NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    INDEX idx_recorded_at (recorded_at)
) ENGINE=InnoDB
  CHARACTER SET utf8mb4
  COMMENT='High-water mark history for incremental ingestion – DEAI-09';


-- ─────────────────────────── Credit Transactions ──────────────────────────
-- Ingested rows from the lakehouse pipeline.
-- source_id + event_timestamp forms a natural dedup key.
CREATE TABLE IF NOT EXISTS credit_transactions (
    id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    source_id       VARCHAR(128) NOT NULL,
    event_timestamp DOUBLE       NOT NULL,
    amount          DOUBLE       NOT NULL DEFAULT 0.0,
    label           TINYINT(1)   NOT NULL DEFAULT 0,
    ingested_at     DATETIME(6)  NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    -- Dedup constraint: one row per (source_id, event_timestamp)
    UNIQUE KEY uq_source_event (source_id, event_timestamp),
    INDEX idx_event_timestamp (event_timestamp),
    INDEX idx_label           (label),
    INDEX idx_ingested_at     (ingested_at)
) ENGINE=InnoDB
  CHARACTER SET utf8mb4
  COMMENT='Ingested credit transaction events – DEAI-09';


-- ─────────────────────────── Ingestion Run Summary ────────────────────────
-- One row per ingestion cycle (populated by DBSync.batch_sync / reconcile).
CREATE TABLE IF NOT EXISTS ingestion_run_summary (
    id               BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    run_id           CHAR(36)     NOT NULL COMMENT 'UUID',
    started_at       DATETIME(6)  NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    completed_at     DATETIME(6)  NULL,
    rows_extracted   INT UNSIGNED NOT NULL DEFAULT 0,
    rows_loaded      INT UNSIGNED NOT NULL DEFAULT 0,
    rows_quarantined INT UNSIGNED NOT NULL DEFAULT 0,
    watermark_before DOUBLE       NULL,
    watermark_after  DOUBLE       NULL,
    mttr_seconds     DOUBLE       NULL,
    success          TINYINT(1)   NOT NULL DEFAULT 0,
    fault_triggered  VARCHAR(64)  NULL,
    INDEX idx_started_at (started_at)
) ENGINE=InnoDB
  CHARACTER SET utf8mb4
  COMMENT='Per-cycle ingestion metrics – DEAI-09';


-- ─────────────────────────── Quarantine Log ───────────────────────────────
CREATE TABLE IF NOT EXISTS quarantine_log (
    id          BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    source_id   VARCHAR(128) NULL,
    reason      VARCHAR(256) NOT NULL,
    raw_ts      DOUBLE       NULL,
    quarantined_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    replay_at   DATETIME(6)  NULL,
    replayed    TINYINT(1)   NOT NULL DEFAULT 0,
    INDEX idx_quarantined_at (quarantined_at)
) ENGINE=InnoDB
  CHARACTER SET utf8mb4
  COMMENT='Corrupt-row quarantine log – DEAI-09';


-- ─────────────────────────── Useful Views ─────────────────────────────────

CREATE OR REPLACE VIEW v_latest_watermark AS
    SELECT watermark, recorded_at
    FROM   system_watermark_registry
    ORDER  BY id DESC
    LIMIT  1;

CREATE OR REPLACE VIEW v_ingestion_kpis AS
    SELECT
        COUNT(*)                             AS total_runs,
        SUM(rows_loaded)                     AS total_rows_loaded,
        SUM(rows_quarantined)                AS total_quarantined,
        AVG(mttr_seconds)                    AS avg_mttr_s,
        MAX(watermark_after)                 AS max_watermark,
        SUM(success = 0)                     AS failed_runs
    FROM ingestion_run_summary;

CREATE OR REPLACE VIEW v_fsm_state_counts AS
    SELECT to_state, COUNT(*) AS transitions
    FROM   fsm_audit_ledger
    GROUP  BY to_state
    ORDER  BY transitions DESC;

