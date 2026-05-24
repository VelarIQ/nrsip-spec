"""VLT PostgreSQL backend — durable storage for L2/L3 layers and service data.

Provides:
  - Auto-schema creation on first connect
  - VLT item persistence (L2 session, L3 persistent)
  - User, conversation, message, preference tables
  - Wallet and billing tables
  - Per-user isolation via user_id columns
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("nrsip.vlt_postgres")

_pool = None
_pool_lock = threading.Lock()

SCHEMA_SQL = """
-- VLT memory items (L2 session + L3 persistent)
CREATE TABLE IF NOT EXISTS vlt_items (
    id              BIGSERIAL PRIMARY KEY,
    layer           SMALLINT NOT NULL,           -- 2=L2_SESSION, 3=L3_PERSISTENT
    key             TEXT NOT NULL,
    user_id         TEXT,                         -- NULL for global knowledge
    value           JSONB NOT NULL,
    confidence      REAL NOT NULL DEFAULT 0.0,
    domain          TEXT,
    source          TEXT,
    tags            JSONB DEFAULT '[]'::jsonb,
    immutable       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      DOUBLE PRECISION NOT NULL,
    accessed_at     DOUBLE PRECISION NOT NULL,
    ttl_seconds     INTEGER,
    CHECK (layer IN (2, 3))
);
-- Two partial unique indexes handle NULL user_id correctly (PG treats NULLs as distinct)
CREATE UNIQUE INDEX IF NOT EXISTS idx_vlt_items_layer_key_user
    ON vlt_items (layer, key, user_id) WHERE user_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_vlt_items_layer_key_global
    ON vlt_items (layer, key) WHERE user_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_vlt_items_user ON vlt_items (user_id) WHERE user_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_vlt_items_domain ON vlt_items (domain) WHERE domain IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_vlt_items_layer_user ON vlt_items (layer, user_id);

-- Users (durable identity store)
CREATE TABLE IF NOT EXISTS users (
    user_id         TEXT PRIMARY KEY,
    email           TEXT UNIQUE,
    name            TEXT,
    password_hash   TEXT,
    salt            TEXT,
    provider        TEXT,                         -- 'local', 'google', 'apple', 'microsoft'
    provider_sub    TEXT,
    roles           JSONB DEFAULT '["user"]'::jsonb,
    org_id          TEXT,
    tenant_id       TEXT,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_users_email ON users (email) WHERE email IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_users_provider ON users (provider, provider_sub) WHERE provider IS NOT NULL;

-- Conversations (durable, per-user)
CREATE TABLE IF NOT EXISTS conversations (
    id              TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    title           TEXT NOT NULL DEFAULT 'New Chat',
    archived        BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations (user_id, updated_at DESC);

-- Messages (durable, per-conversation)
CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    user_id         TEXT NOT NULL,
    role            TEXT NOT NULL,                 -- 'user', 'assistant', 'system'
    content         TEXT NOT NULL,
    attachments     JSONB DEFAULT '[]'::jsonb,
    nrs_meta        JSONB DEFAULT NULL,
    model           TEXT,
    tokens_prompt   INTEGER DEFAULT 0,
    tokens_completion INTEGER DEFAULT 0,
    created_at      DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages (conversation_id, created_at);

-- Migrations
ALTER TABLE messages ADD COLUMN IF NOT EXISTS nrs_meta JSONB DEFAULT NULL;

-- User preferences (per-user, cross-device)
CREATE TABLE IF NOT EXISTS user_preferences (
    user_id         TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    theme           TEXT DEFAULT 'system',
    default_model   TEXT DEFAULT 'nrs-auto',
    language        TEXT DEFAULT 'en',
    preferences     JSONB DEFAULT '{}'::jsonb,
    updated_at      DOUBLE PRECISION NOT NULL
);

-- Wallets (durable per-user financial records)
CREATE TABLE IF NOT EXISTS wallets (
    user_id         TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    balance_cents   BIGINT NOT NULL DEFAULT 0,
    currency        TEXT NOT NULL DEFAULT 'USD',
    tier            TEXT NOT NULL DEFAULT 'free',
    total_deposited_cents BIGINT NOT NULL DEFAULT 0,
    total_spent_cents     BIGINT NOT NULL DEFAULT 0,
    version         INTEGER NOT NULL DEFAULT 1,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL
);

-- Billing events (append-only audit trail)
CREATE TABLE IF NOT EXISTS billing_events (
    id              BIGSERIAL PRIMARY KEY,
    user_id         TEXT NOT NULL,
    event_type      TEXT NOT NULL,                 -- 'charge', 'deposit', 'refund', 'subscription'
    amount_cents    BIGINT NOT NULL,
    currency        TEXT NOT NULL DEFAULT 'USD',
    stripe_event_id TEXT,
    metadata        JSONB DEFAULT '{}'::jsonb,
    created_at      DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_billing_user ON billing_events (user_id, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_billing_stripe_event ON billing_events (stripe_event_id)
    WHERE stripe_event_id IS NOT NULL;

-- Audit log (append-only)
CREATE TABLE IF NOT EXISTS audit_log (
    id              BIGSERIAL PRIMARY KEY,
    user_id         TEXT,
    action          TEXT NOT NULL,
    resource        TEXT,
    detail          JSONB DEFAULT '{}'::jsonb,
    ip_address      TEXT,
    created_at      DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_log (user_id, created_at DESC);

-- P2P transfers (Stripe Connect, Apple/Google Pay, and Web3 crypto)
-- Each transfer rides an NRSIP signed envelope; once both sides accept,
-- it is settled on either Stripe (fiat) or on-chain (crypto). The
-- POVI proof_hash optionally anchors the AI's authorisation decision.
CREATE TABLE IF NOT EXISTS transfers (
    id              TEXT PRIMARY KEY,
    initiator_id    TEXT NOT NULL,                     -- proposer (the one who builds the envelope)
    recipient_id    TEXT NOT NULL,                     -- counter-party
    conversation_id TEXT,                              -- nullable: transfers can also be triggered outside chat
    direction       TEXT NOT NULL,                     -- 'send' (initiator pays recipient) or 'request' (initiator asks recipient to pay)
    rail            TEXT NOT NULL,                     -- 'fiat' or 'crypto'
    amount_cents    BIGINT NOT NULL,                   -- in *minor* units (USD cents, USDC base units, gwei * scale, etc.)
    currency        TEXT NOT NULL,                     -- 'USD', 'EUR', 'ETH', 'USDC', 'BTC', ...
    network         TEXT,                              -- crypto only: 'ethereum', 'polygon', 'base', 'bitcoin'
    note            TEXT,                              -- short memo from the proposer
    status          TEXT NOT NULL,                     -- 'proposed' | 'accepted' | 'settling' | 'completed' | 'declined' | 'failed' | 'cancelled' | 'expired'
    failure_reason  TEXT,
    expires_at      DOUBLE PRECISION,                  -- proposals auto-expire after N hours

    -- NRSIP / POVI cryptographic anchors
    proposal_envelope JSONB,                           -- raw signed NRSIP envelope (full proposal)
    acceptance_envelope JSONB,                         -- raw signed NRSIP envelope (recipient's signed acceptance)
    povi_proof_hash TEXT,                              -- optional: AI authorisation receipt
    povi_round_id   TEXT,

    -- Settlement-side identifiers
    stripe_payment_intent_id TEXT,                     -- fiat: the PaymentIntent that funds the transfer
    stripe_transfer_id       TEXT,                     -- fiat: Stripe Connect transfer ID after destination charge clears
    stripe_destination_account TEXT,                   -- fiat: recipient's connected account ID
    crypto_tx_hash           TEXT,                     -- crypto: on-chain tx hash
    crypto_from_address      TEXT,
    crypto_to_address        TEXT,

    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL,
    completed_at    DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_transfers_initiator ON transfers (initiator_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_transfers_recipient ON transfers (recipient_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_transfers_conversation ON transfers (conversation_id, created_at DESC) WHERE conversation_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_transfers_status ON transfers (status, updated_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_transfers_stripe_pi ON transfers (stripe_payment_intent_id) WHERE stripe_payment_intent_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_transfers_crypto_tx ON transfers (crypto_tx_hash) WHERE crypto_tx_hash IS NOT NULL;

-- Per-user payment-rail accounts (Stripe Connect, Web3 wallets, Apple/Google
-- pay surfaces are derived from Stripe so don't need their own row).
CREATE TABLE IF NOT EXISTS payment_accounts (
    id              BIGSERIAL PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    rail            TEXT NOT NULL,                     -- 'stripe_connect' | 'web3_wallet'
    handle          TEXT NOT NULL,                     -- Stripe acct id, or 0x... wallet address
    network         TEXT,                              -- crypto only
    label           TEXT,                              -- user-friendly nickname
    verified        BOOLEAN NOT NULL DEFAULT FALSE,    -- Stripe: payouts_enabled; Web3: signed challenge ok
    metadata        JSONB DEFAULT '{}'::jsonb,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL,
    UNIQUE (user_id, rail, handle)
);
CREATE INDEX IF NOT EXISTS idx_payacct_user ON payment_accounts (user_id, rail);

-- Migrations for existing deployments
ALTER TABLE transfers ADD COLUMN IF NOT EXISTS povi_proof_hash TEXT;
ALTER TABLE transfers ADD COLUMN IF NOT EXISTS povi_round_id TEXT;

-- ── Ironclad-sealed transaction ledger ────────────────────────────────
-- Append-only. Every entry is hash-chained to its predecessor and sealed
-- with an Ironclad HMAC. Closes the residual-risk gap from NRSIP Part II
-- §12 and Part III §Failure-5 (production-grade durable audit trail).
CREATE TABLE IF NOT EXISTS ledger_entries (
    account_id          TEXT NOT NULL,
    seq                 BIGINT NOT NULL,
    prev_hash           CHAR(64) NOT NULL,
    entry_hash          CHAR(64) NOT NULL,
    ironclad_seal       CHAR(64) NOT NULL,
    kind                TEXT NOT NULL,
    amount_minor        BIGINT NOT NULL,
    currency            TEXT NOT NULL,
    balance_after_minor BIGINT NOT NULL,
    ref_type            TEXT,
    ref_id              TEXT,
    counterparty_id     TEXT,
    nrsip_envelope_hash CHAR(64),
    povi_proof_hash     TEXT,
    rail                TEXT,
    description         TEXT,
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (account_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_ledger_acct_created
    ON ledger_entries (account_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ledger_ref
    ON ledger_entries (ref_type, ref_id) WHERE ref_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_ledger_acct_kind
    ON ledger_entries (account_id, kind, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ledger_acct_currency
    ON ledger_entries (account_id, currency, created_at DESC);

-- Append-only enforcement: refuse UPDATE/DELETE at the row level so even
-- a compromised app role cannot rewrite history without superuser+DDL.
CREATE OR REPLACE FUNCTION ledger_block_mutation() RETURNS trigger AS $f$
BEGIN
    RAISE EXCEPTION 'ledger_entries is append-only (op=% account=% seq=%)',
        TG_OP, OLD.account_id, OLD.seq
        USING ERRCODE = 'integrity_constraint_violation';
END;
$f$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS trg_ledger_no_update ON ledger_entries;
CREATE TRIGGER trg_ledger_no_update BEFORE UPDATE ON ledger_entries
    FOR EACH ROW EXECUTE FUNCTION ledger_block_mutation();
DROP TRIGGER IF EXISTS trg_ledger_no_delete ON ledger_entries;
CREATE TRIGGER trg_ledger_no_delete BEFORE DELETE ON ledger_entries
    FOR EACH ROW EXECUTE FUNCTION ledger_block_mutation();

-- Chain-integrity enforcement: reject any insert whose prev_hash does not
-- match the entry_hash of the immediately preceding seq.
CREATE OR REPLACE FUNCTION ledger_validate_chain() RETURNS trigger AS $f$
DECLARE
    expected_prev CHAR(64);
BEGIN
    IF NEW.seq < 1 THEN
        RAISE EXCEPTION 'ledger seq must be >= 1';
    END IF;
    IF NEW.seq = 1 THEN
        IF NEW.prev_hash <> repeat('0', 64) THEN
            RAISE EXCEPTION 'genesis entry (seq=1) must have all-zero prev_hash';
        END IF;
    ELSE
        SELECT entry_hash INTO expected_prev
            FROM ledger_entries
            WHERE account_id = NEW.account_id AND seq = NEW.seq - 1;
        IF expected_prev IS NULL THEN
            RAISE EXCEPTION 'gap in ledger chain: missing seq=% for account=%',
                NEW.seq - 1, NEW.account_id;
        END IF;
        IF NEW.prev_hash <> expected_prev THEN
            RAISE EXCEPTION 'prev_hash mismatch for account=% seq=%: stored=% candidate=%',
                NEW.account_id, NEW.seq, expected_prev, NEW.prev_hash;
        END IF;
    END IF;
    RETURN NEW;
END;
$f$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS trg_ledger_validate_chain ON ledger_entries;
CREATE TRIGGER trg_ledger_validate_chain BEFORE INSERT ON ledger_entries
    FOR EACH ROW EXECUTE FUNCTION ledger_validate_chain();

-- ── Native NRS Credit Line ────────────────────────────────────────────
-- One credit line per (user, currency). Limit is set by the IPCreditScore
-- engine (tier-based). `balance_minor` is positive when the user owes us.
CREATE TABLE IF NOT EXISTS credit_lines (
    user_id                  TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    currency                 TEXT NOT NULL DEFAULT 'USD',
    limit_minor              BIGINT NOT NULL DEFAULT 0,
    balance_minor            BIGINT NOT NULL DEFAULT 0,   -- positive = amount owed
    apr_bps                  INTEGER NOT NULL DEFAULT 1990,
    tier                     TEXT NOT NULL DEFAULT 'UNTRUSTED',
    score                    REAL NOT NULL DEFAULT 0.0,
    last_underwritten_at     DOUBLE PRECISION,
    last_interest_accrued_at DOUBLE PRECISION,
    created_at               DOUBLE PRECISION NOT NULL,
    updated_at               DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (user_id, currency)
);
CREATE INDEX IF NOT EXISTS idx_credit_lines_user ON credit_lines (user_id);

-- Anchors: published Merkle checkpoints over windows of the ledger
CREATE TABLE IF NOT EXISTS ledger_anchors (
    id              BIGSERIAL PRIMARY KEY,
    account_id      TEXT NOT NULL,
    from_seq        BIGINT NOT NULL,
    to_seq          BIGINT NOT NULL,
    merkle_root     CHAR(64) NOT NULL,
    head_entry_hash CHAR(64) NOT NULL,
    coordinator_sig TEXT,
    created_at      DOUBLE PRECISION NOT NULL,
    UNIQUE (account_id, from_seq, to_seq)
);

-- Disputes (immutable filings; resolution recorded as a separate ledger entry)
CREATE TABLE IF NOT EXISTS ledger_disputes (
    id              BIGSERIAL PRIMARY KEY,
    account_id      TEXT NOT NULL,
    seq             BIGINT NOT NULL,
    user_id         TEXT NOT NULL,
    reason          TEXT NOT NULL,
    detail          TEXT,
    status          TEXT NOT NULL DEFAULT 'open',  -- open | reviewing | upheld | rejected
    resolution      TEXT,
    created_at      DOUBLE PRECISION NOT NULL,
    resolved_at     DOUBLE PRECISION,
    FOREIGN KEY (account_id, seq) REFERENCES ledger_entries(account_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_ledger_disputes_user ON ledger_disputes(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ledger_disputes_status ON ledger_disputes(status);

-- Share tokens
CREATE TABLE IF NOT EXISTS share_tokens (
    token           TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    user_id         TEXT NOT NULL,
    created_at      DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_share_conversation ON share_tokens (conversation_id);
"""


def _dsn() -> str:
    """Build PostgreSQL DSN from environment variables."""
    url = (
        os.environ.get("DATABASE_URL")
        or os.environ.get("NRS_VLT_POSTGRES_DSN")
        or os.environ.get("NRS_VLT_POSTGRES_URL")
        or os.environ.get("VLT_POSTGRES_URL")
    )
    if url:
        return url
    host = (
        os.environ.get("VLT_PG_HOST")
        or os.environ.get("NRS_VLT_POSTGRES_HOST")
        or os.environ.get("VLT_POSTGRES_HOST")
        or "localhost"
    )
    port = (
        os.environ.get("VLT_PG_PORT")
        or os.environ.get("NRS_VLT_POSTGRES_PORT")
        or os.environ.get("VLT_POSTGRES_PORT")
        or "5432"
    )
    db = (
        os.environ.get("VLT_PG_DB")
        or os.environ.get("NRS_VLT_POSTGRES_DB")
        or os.environ.get("VLT_POSTGRES_DB")
        or "nrs_vlt"
    )
    user = (
        os.environ.get("VLT_PG_USER")
        or os.environ.get("NRS_VLT_POSTGRES_USER")
        or os.environ.get("VLT_POSTGRES_USER")
        or "nrs"
    )
    pw = (
        os.environ.get("VLT_PG_PASSWORD")
        or os.environ.get("NRS_VLT_POSTGRES_PASSWORD")
        or os.environ.get("VLT_POSTGRES_PASSWORD")
        or ""
    )
    return f"postgresql://{user}:{pw}@{host}:{port}/{db}"


def get_pool():
    """Return (and lazily create) a psycopg2 connection pool with auto-schema init.

    Thread-safe: uses a lock to prevent double initialization.
    """
    global _pool
    if os.environ.get("NRS_OFFLINE", "").lower() in ("1", "true", "yes") or os.environ.get(
        "NRS_DISABLE_POSTGRES", ""
    ).lower() in ("1", "true", "yes"):
        logger.debug("VLT PostgreSQL backend disabled by environment")
        return None

    if _pool is not None:
        return _pool

    with _pool_lock:
        if _pool is not None:
            return _pool

        try:
            import psycopg2
            from psycopg2 import pool as pg_pool
        except ImportError:
            logger.warning("psycopg2 not installed — PostgreSQL backend unavailable")
            return None

        dsn = _dsn()
        # Pool sizing — env-overridable so we can scale per-instance
        # for launch / sustained-load. Defaults stay conservative for
        # single-machine dev (2-20). For 60k users with multiple
        # platform-api replicas, set VLT_PG_POOL_MAX higher (e.g. 50)
        # AND scale Cloud SQL instance tier so total connections from
        # all replicas × pool_max stay below max_connections.
        pool_min = int(os.environ.get("VLT_PG_POOL_MIN", "2"))
        pool_max = int(os.environ.get("VLT_PG_POOL_MAX", "20"))
        try:
            new_pool = pg_pool.ThreadedConnectionPool(minconn=pool_min, maxconn=pool_max, dsn=dsn)
            conn = new_pool.getconn()
            try:
                conn.autocommit = True
                with conn.cursor() as cur:
                    cur.execute(SCHEMA_SQL)
                    cur.execute(
                        "ALTER TABLE messages ADD COLUMN IF NOT EXISTS attachments JSONB "
                        "DEFAULT '[]'::jsonb"
                    )
                conn.autocommit = False
                logger.info("VLT PostgreSQL schema initialized at %s", dsn.split("@")[-1])
            finally:
                new_pool.putconn(conn)
            _pool = new_pool
            return _pool
        except Exception as exc:
            logger.error("VLT PostgreSQL connection failed: %s", exc)
            return None


@contextmanager
def get_conn():
    """Context manager that checks out a connection from the pool."""
    pool = get_pool()
    if pool is None:
        yield None
        return
    conn = pool.getconn()
    try:
        yield conn
    finally:
        pool.putconn(conn)


def close_pool():
    """Shut down the pool (called from lifespan)."""
    global _pool
    if _pool is not None:
        _pool.closeall()
        _pool = None


# ── VLT item persistence ──────────────────────────────────────────────────

def save_vlt_item(
    layer: int,
    key: str,
    value: Any,
    confidence: float = 0.0,
    domain: str | None = None,
    source: str | None = None,
    tags: list | None = None,
    immutable: bool = False,
    created_at: float | None = None,
    accessed_at: float | None = None,
    ttl_seconds: int | None = None,
    user_id: str | None = None,
) -> bool:
    """Upsert a VLT item into PostgreSQL.

    Uses separate conflict targets for user-scoped vs global items
    because PostgreSQL partial unique indexes require matching WHERE clauses.
    """
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                if user_id is not None:
                    conflict_clause = "ON CONFLICT (layer, key, user_id) WHERE user_id IS NOT NULL"
                else:
                    conflict_clause = "ON CONFLICT (layer, key) WHERE user_id IS NULL"

                cur.execute(
                    f"""INSERT INTO vlt_items
                       (layer, key, user_id, value, confidence, domain, source, tags,
                        immutable, created_at, accessed_at, ttl_seconds)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       {conflict_clause} DO UPDATE SET
                         value = EXCLUDED.value,
                         confidence = EXCLUDED.confidence,
                         domain = EXCLUDED.domain,
                         source = EXCLUDED.source,
                         tags = EXCLUDED.tags,
                         accessed_at = EXCLUDED.accessed_at,
                         ttl_seconds = EXCLUDED.ttl_seconds
                       WHERE NOT vlt_items.immutable""",
                    (
                        layer, key, user_id,
                        json.dumps(value) if not isinstance(value, str) else value,
                        confidence, domain, source,
                        json.dumps(tags or []),
                        immutable,
                        created_at or now,
                        accessed_at or now,
                        ttl_seconds,
                    ),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("VLT PG save failed for %s:%s — %s", layer, key, exc)
            return False


def load_vlt_items(
    layer: int, user_id: str | None = None, limit: int = 50000,
) -> List[Dict[str, Any]]:
    """Load VLT items for a given layer (optionally filtered by user)."""
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                if user_id:
                    cur.execute(
                        "SELECT key, value, confidence, domain, source, tags, "
                        "immutable, created_at, accessed_at, ttl_seconds "
                        "FROM vlt_items WHERE layer = %s AND user_id = %s "
                        "ORDER BY accessed_at DESC LIMIT %s",
                        (layer, user_id, limit),
                    )
                else:
                    cur.execute(
                        "SELECT key, value, confidence, domain, source, tags, "
                        "immutable, created_at, accessed_at, ttl_seconds "
                        "FROM vlt_items WHERE layer = %s "
                        "ORDER BY accessed_at DESC LIMIT %s",
                        (layer, limit),
                    )
                rows = cur.fetchall()
                items = []
                for row in rows:
                    val = row[1]
                    if isinstance(val, str):
                        try:
                            val = json.loads(val)
                        except (ValueError, TypeError):
                            pass
                    items.append({
                        "key": row[0],
                        "value": val,
                        "confidence": row[2],
                        "domain": row[3],
                        "source": row[4],
                        "tags": row[5] if isinstance(row[5], list) else json.loads(row[5] or "[]"),
                        "immutable": row[6],
                        "created_at": row[7],
                        "accessed_at": row[8],
                        "ttl_seconds": row[9],
                    })
                return items
        except Exception as exc:
            logger.warning("VLT PG load failed for layer %s — %s", layer, exc)
            return []


# ── User persistence ──────────────────────────────────────────────────────

def upsert_user(
    user_id: str,
    email: str | None = None,
    name: str | None = None,
    password_hash: str | None = None,
    salt: str | None = None,
    provider: str = "local",
    provider_sub: str | None = None,
    roles: list | None = None,
    org_id: str | None = None,
    tenant_id: str | None = None,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO users
                       (user_id, email, name, password_hash, salt, provider, provider_sub,
                        roles, org_id, tenant_id, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (user_id) DO UPDATE SET
                         email = COALESCE(EXCLUDED.email, users.email),
                         name = COALESCE(EXCLUDED.name, users.name),
                         password_hash = COALESCE(EXCLUDED.password_hash, users.password_hash),
                         salt = COALESCE(EXCLUDED.salt, users.salt),
                         provider = EXCLUDED.provider,
                         provider_sub = EXCLUDED.provider_sub,
                         roles = COALESCE(EXCLUDED.roles, users.roles),
                         org_id = COALESCE(EXCLUDED.org_id, users.org_id),
                         tenant_id = COALESCE(EXCLUDED.tenant_id, users.tenant_id),
                         updated_at = EXCLUDED.updated_at""",
                    (
                        user_id, email, name, password_hash, salt, provider, provider_sub,
                        json.dumps(roles or ["user"]),
                        org_id, tenant_id, now, now,
                    ),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("User upsert failed for %s — %s", user_id, exc)
            return False


def get_user(user_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_id, email, name, provider, roles, org_id, tenant_id, "
                    "created_at, updated_at FROM users WHERE user_id = %s",
                    (user_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    "user_id": row[0], "email": row[1], "name": row[2],
                    "provider": row[3],
                    "roles": row[4] if isinstance(row[4], list) else json.loads(row[4] or '["user"]'),
                    "org_id": row[5], "tenant_id": row[6],
                    "created_at": row[7], "updated_at": row[8],
                }
        except Exception as exc:
            logger.warning("User get failed for %s — %s", user_id, exc)
            return None


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_id, email, name, password_hash, salt, provider, roles, "
                    "org_id, tenant_id, created_at, updated_at "
                    "FROM users WHERE email = %s",
                    (email,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    "user_id": row[0], "email": row[1], "name": row[2],
                    "password_hash": row[3], "salt": row[4],
                    "provider": row[5],
                    "roles": row[6] if isinstance(row[6], list) else json.loads(row[6] or '["user"]'),
                    "org_id": row[7], "tenant_id": row[8],
                    "created_at": row[9], "updated_at": row[10],
                }
        except Exception as exc:
            logger.warning("User lookup by email failed — %s", exc)
            return None


# ── Conversation persistence ──────────────────────────────────────────────

def save_conversation(
    conv_id: str, user_id: str, title: str = "New Chat",
    archived: bool = False,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO conversations (id, user_id, title, archived, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (id) DO UPDATE SET
                         title = EXCLUDED.title,
                         archived = EXCLUDED.archived,
                         updated_at = EXCLUDED.updated_at""",
                    (conv_id, user_id, title, archived, now, now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Conversation save failed — %s", exc)
            return False


def list_conversations(user_id: str, limit: int = 50, offset: int = 0) -> List[Dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, title, archived, created_at, updated_at "
                    "FROM conversations WHERE user_id = %s "
                    "ORDER BY updated_at DESC LIMIT %s OFFSET %s",
                    (user_id, limit, offset),
                )
                return [
                    {"id": r[0], "user_id": user_id, "title": r[1],
                     "archived": r[2], "created_at": r[3], "updated_at": r[4]}
                    for r in cur.fetchall()
                ]
        except Exception as exc:
            logger.warning("Conversation list failed — %s", exc)
            return []


def save_message(
    msg_id: str, conversation_id: str, user_id: str,
    role: str, content: str, model: str | None = None,
    tokens_prompt: int = 0, tokens_completion: int = 0,
    attachments: list | None = None,
    nrs_meta: dict | None = None,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO messages
                       (id, conversation_id, user_id, role, content, attachments, nrs_meta, model,
                        tokens_prompt, tokens_completion, created_at)
                       VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
                       ON CONFLICT (id) DO NOTHING""",
                    (msg_id, conversation_id, user_id, role, content,
                     json.dumps(attachments or []),
                     json.dumps(nrs_meta) if nrs_meta else None,
                     model,
                     tokens_prompt, tokens_completion, now),
                )
                cur.execute(
                    "UPDATE conversations SET updated_at = %s WHERE id = %s",
                    (now, conversation_id),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Message save failed — %s", exc)
            return False


def list_messages(conversation_id: str, limit: int = 200) -> List[Dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, user_id, role, content, attachments, nrs_meta, model, "
                    "tokens_prompt, tokens_completion, created_at "
                    "FROM messages WHERE conversation_id = %s "
                    "ORDER BY created_at ASC LIMIT %s",
                    (conversation_id, limit),
                )
                rows = []
                for r in cur.fetchall():
                    attachments_raw = r[4]
                    if isinstance(attachments_raw, str):
                        try:
                            attachments = json.loads(attachments_raw)
                        except json.JSONDecodeError:
                            attachments = []
                    else:
                        attachments = attachments_raw if isinstance(attachments_raw, list) else []

                    nrs_meta_raw = r[5]
                    if isinstance(nrs_meta_raw, str):
                        try:
                            nrs_meta = json.loads(nrs_meta_raw)
                        except json.JSONDecodeError:
                            nrs_meta = None
                    else:
                        nrs_meta = nrs_meta_raw if isinstance(nrs_meta_raw, dict) else None

                    rows.append({
                        "id": r[0], "conversation_id": conversation_id,
                        "user_id": r[1], "role": r[2], "content": r[3],
                        "attachments": attachments, "nrs_meta": nrs_meta,
                        "model": r[6], "tokens_prompt": r[7],
                        "tokens_completion": r[8], "created_at": r[9],
                    })
                return rows
        except Exception as exc:
            logger.warning("Message list failed — %s", exc)
            return []


# ── Wallet persistence ────────────────────────────────────────────────────

def ensure_user_row(user_id: str, *, provider: str = "system") -> bool:
    """Ensure a `users` row exists for `user_id` (idempotent).

    The `wallets`, `user_preferences`, etc. tables FK to `users.user_id`,
    so any code path that upserts a wallet for a user that was created
    out-of-band (API-key-only tenants, programmatic test users, …) must
    materialize the parent row first or it raises a 23503 FK violation
    on every chat call. See NRS-DATA-001.
    """
    if not user_id:
        return False
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO users (user_id, provider, created_at, updated_at)
                       VALUES (%s, %s, %s, %s)
                       ON CONFLICT (user_id) DO NOTHING""",
                    (user_id, provider, now, now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("ensure_user_row failed for %s — %s", user_id, exc)
            return False


def upsert_wallet(
    user_id: str, balance_cents: int, currency: str = "USD",
    tier: str = "free", total_deposited_cents: int = 0,
    total_spent_cents: int = 0, version: int = 1,
) -> bool:
    """Upsert wallet with optimistic locking — only updates if version matches."""
    # Materialize the parent users row first to prevent the 23503 FK
    # violation that previously fired on every chat call for API-key-only
    # tenants. ensure_user_row is idempotent and a no-op for existing
    # users, so this adds at most one extra round-trip on first use.
    ensure_user_row(user_id)
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO wallets
                       (user_id, balance_cents, currency, tier,
                        total_deposited_cents, total_spent_cents, version,
                        created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (user_id) DO UPDATE SET
                         balance_cents = EXCLUDED.balance_cents,
                         currency = EXCLUDED.currency,
                         tier = EXCLUDED.tier,
                         total_deposited_cents = EXCLUDED.total_deposited_cents,
                         total_spent_cents = EXCLUDED.total_spent_cents,
                         version = wallets.version + 1,
                         updated_at = EXCLUDED.updated_at
                       WHERE wallets.version <= EXCLUDED.version""",
                    (user_id, balance_cents, currency, tier,
                     total_deposited_cents, total_spent_cents, version, now, now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Wallet upsert failed for %s — %s", user_id, exc)
            return False


def get_wallet(user_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT balance_cents, currency, tier, total_deposited_cents, "
                    "total_spent_cents, version, created_at, updated_at "
                    "FROM wallets WHERE user_id = %s",
                    (user_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    "user_id": user_id, "balance_cents": row[0],
                    "currency": row[1], "tier": row[2],
                    "total_deposited_cents": row[3], "total_spent_cents": row[4],
                    "version": row[5], "created_at": row[6], "updated_at": row[7],
                }
        except Exception as exc:
            logger.warning("Wallet get failed for %s — %s", user_id, exc)
            return None


def record_billing_event(
    user_id: str, event_type: str, amount_cents: int,
    currency: str = "USD", stripe_event_id: str | None = None,
    metadata: dict | None = None,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO billing_events
                       (user_id, event_type, amount_cents, currency,
                        stripe_event_id, metadata, created_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    (user_id, event_type, amount_cents, currency,
                     stripe_event_id, json.dumps(metadata or {}), now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Billing event record failed — %s", exc)
            return False


# ── Conversation CRUD ────────────────────────────────────────────────

def update_conversation(
    conversation_id: str, user_id: str, **fields,
) -> bool:
    """Update mutable conversation fields (title, archived, model, etc.)."""
    allowed = {"title", "model", "archived"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return True
    updates["updated_at"] = time.time()
    set_clause = ", ".join(f"{k} = %s" for k in updates)
    values = list(updates.values()) + [conversation_id, user_id]
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE conversations SET {set_clause} "
                    "WHERE id = %s AND user_id = %s",
                    values,
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Conversation update failed %s — %s", conversation_id, exc)
            return False


def delete_conversation(conversation_id: str, user_id: str) -> bool:
    """Delete a conversation and its messages (CASCADE)."""
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM messages WHERE conversation_id = %s AND user_id = %s",
                    (conversation_id, user_id),
                )
                cur.execute(
                    "DELETE FROM conversations WHERE id = %s AND user_id = %s",
                    (conversation_id, user_id),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Conversation delete failed %s — %s", conversation_id, exc)
            return False


def get_conversation(conversation_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    """Load a single conversation from PG."""
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, user_id, title, model, created_at, updated_at, archived "
                    "FROM conversations WHERE id = %s AND user_id = %s",
                    (conversation_id, user_id),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    "id": row[0], "user_id": row[1], "title": row[2],
                    "model": row[3], "created_at": row[4], "updated_at": row[5],
                    "archived": bool(row[6]),
                }
        except Exception as exc:
            logger.warning("Conversation get failed %s — %s", conversation_id, exc)
            return None


# ── Share tokens ─────────────────────────────────────────────────────

def save_share_token(
    token: str, conversation_id: str, user_id: str,
    expires_at: float | None = None,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO share_tokens
                       (token, conversation_id, user_id, created_at, expires_at)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (token) DO UPDATE SET
                         expires_at = EXCLUDED.expires_at""",
                    (token, conversation_id, user_id, now, expires_at),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Share token save failed — %s", exc)
            return False


# ── Payment-rail accounts (Stripe Connect / Web3 wallets) ────────────

def upsert_payment_account(
    user_id: str, rail: str, handle: str,
    network: str | None = None, label: str | None = None,
    verified: bool = False, metadata: dict | None = None,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO payment_accounts
                       (user_id, rail, handle, network, label, verified,
                        metadata, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                       ON CONFLICT (user_id, rail, handle) DO UPDATE SET
                         network = EXCLUDED.network,
                         label = COALESCE(EXCLUDED.label, payment_accounts.label),
                         verified = EXCLUDED.verified,
                         metadata = EXCLUDED.metadata,
                         updated_at = EXCLUDED.updated_at""",
                    (user_id, rail, handle, network, label, verified,
                     json.dumps(metadata or {}), now, now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("payment_account upsert failed — %s", exc)
            return False


def user_id_for_stripe_connect_handle(handle: str) -> Optional[str]:
    """Return the Velar user id that owns this Stripe Connect account id, if any."""
    if not handle:
        return None
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_id FROM payment_accounts "
                    "WHERE rail = 'stripe_connect' AND handle = %s LIMIT 1",
                    (handle,),
                )
                row = cur.fetchone()
                return str(row[0]) if row else None
        except Exception as exc:
            logger.warning("payment_accounts stripe handle lookup failed — %s", exc)
            return None


def list_payment_accounts(user_id: str, rail: str | None = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                if rail:
                    cur.execute(
                        "SELECT id, rail, handle, network, label, verified, metadata, created_at, updated_at "
                        "FROM payment_accounts WHERE user_id = %s AND rail = %s "
                        "ORDER BY created_at DESC",
                        (user_id, rail),
                    )
                else:
                    cur.execute(
                        "SELECT id, rail, handle, network, label, verified, metadata, created_at, updated_at "
                        "FROM payment_accounts WHERE user_id = %s "
                        "ORDER BY created_at DESC",
                        (user_id,),
                    )
                rows = []
                for r in cur.fetchall():
                    md_raw = r[6]
                    if isinstance(md_raw, str):
                        try:
                            md = json.loads(md_raw)
                        except json.JSONDecodeError:
                            md = {}
                    else:
                        md = md_raw if isinstance(md_raw, dict) else {}
                    rows.append({
                        "id": r[0], "rail": r[1], "handle": r[2],
                        "network": r[3], "label": r[4], "verified": bool(r[5]),
                        "metadata": md, "created_at": r[7], "updated_at": r[8],
                    })
                return rows
        except Exception as exc:
            logger.warning("payment_accounts list failed — %s", exc)
            return []


def delete_payment_account(user_id: str, account_id: int) -> bool:
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM payment_accounts WHERE user_id = %s AND id = %s",
                    (user_id, account_id),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("payment_account delete failed — %s", exc)
            return False


# ── P2P transfers ────────────────────────────────────────────────────

_TRANSFER_COLS = (
    "id, initiator_id, recipient_id, conversation_id, direction, rail, "
    "amount_cents, currency, network, note, status, failure_reason, expires_at, "
    "proposal_envelope, acceptance_envelope, povi_proof_hash, povi_round_id, "
    "stripe_payment_intent_id, stripe_transfer_id, stripe_destination_account, "
    "crypto_tx_hash, crypto_from_address, crypto_to_address, "
    "created_at, updated_at, completed_at"
)


def _transfer_row_to_dict(r) -> Dict[str, Any]:
    def _maybe_json(v):
        if isinstance(v, str) and v:
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return None
        return v if isinstance(v, dict) else None
    return {
        "id": r[0], "initiator_id": r[1], "recipient_id": r[2],
        "conversation_id": r[3], "direction": r[4], "rail": r[5],
        "amount_cents": r[6], "currency": r[7], "network": r[8], "note": r[9],
        "status": r[10], "failure_reason": r[11], "expires_at": r[12],
        "proposal_envelope": _maybe_json(r[13]),
        "acceptance_envelope": _maybe_json(r[14]),
        "povi_proof_hash": r[15], "povi_round_id": r[16],
        "stripe_payment_intent_id": r[17], "stripe_transfer_id": r[18],
        "stripe_destination_account": r[19],
        "crypto_tx_hash": r[20], "crypto_from_address": r[21],
        "crypto_to_address": r[22],
        "created_at": r[23], "updated_at": r[24], "completed_at": r[25],
    }


def create_transfer(
    *, transfer_id: str, initiator_id: str, recipient_id: str,
    direction: str, rail: str, amount_cents: int, currency: str,
    conversation_id: str | None = None, network: str | None = None,
    note: str | None = None, expires_at: float | None = None,
    proposal_envelope: dict | None = None,
    crypto_from_address: str | None = None,
    crypto_to_address: str | None = None,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO transfers
                       (id, initiator_id, recipient_id, conversation_id, direction,
                        rail, amount_cents, currency, network, note, status,
                        expires_at, proposal_envelope, crypto_from_address,
                        crypto_to_address, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'proposed',
                               %s, %s::jsonb, %s, %s, %s, %s)""",
                    (transfer_id, initiator_id, recipient_id, conversation_id,
                     direction, rail, amount_cents, currency, network, note,
                     expires_at,
                     json.dumps(proposal_envelope) if proposal_envelope else None,
                     crypto_from_address, crypto_to_address, now, now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("transfer create failed — %s", exc)
            return False


def get_transfer(transfer_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_TRANSFER_COLS} FROM transfers WHERE id = %s",
                    (transfer_id,),
                )
                row = cur.fetchone()
                return _transfer_row_to_dict(row) if row else None
        except Exception as exc:
            logger.warning("transfer get failed — %s", exc)
            return None


def get_transfer_by_stripe_payment_intent(payment_intent_id: str) -> Optional[Dict[str, Any]]:
    """Resolve a transfer row from the Stripe PaymentIntent id (webhook path)."""
    if not payment_intent_id:
        return None
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_TRANSFER_COLS} FROM transfers "
                    "WHERE stripe_payment_intent_id = %s LIMIT 1",
                    (payment_intent_id,),
                )
                row = cur.fetchone()
                return _transfer_row_to_dict(row) if row else None
        except Exception as exc:
            logger.warning("transfer lookup by PI failed — %s", exc)
            return None


def list_transfers_for_user(
    user_id: str, *, limit: int = 50, status: str | None = None,
) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                if status:
                    cur.execute(
                        f"SELECT {_TRANSFER_COLS} FROM transfers "
                        "WHERE (initiator_id = %s OR recipient_id = %s) "
                        "AND status = %s "
                        "ORDER BY created_at DESC LIMIT %s",
                        (user_id, user_id, status, limit),
                    )
                else:
                    cur.execute(
                        f"SELECT {_TRANSFER_COLS} FROM transfers "
                        "WHERE initiator_id = %s OR recipient_id = %s "
                        "ORDER BY created_at DESC LIMIT %s",
                        (user_id, user_id, limit),
                    )
                return [_transfer_row_to_dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.warning("transfer list failed — %s", exc)
            return []


def list_settling_crypto_transfers(*, limit: int = 100, max_age_s: int = 7 * 24 * 3600) -> List[Dict[str, Any]]:
    """Return crypto transfers stuck in 'settling' that have a tx hash.

    Used by ``services/crypto-watcher`` to poll the chain for finality.
    Older than ``max_age_s`` rows are excluded so the watcher doesn't
    re-process abandoned transfers forever.
    """
    cutoff = time.time() - max_age_s
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_TRANSFER_COLS} FROM transfers "
                    "WHERE rail = 'crypto' AND status = 'settling' "
                    "AND crypto_tx_hash IS NOT NULL "
                    "AND updated_at >= %s "
                    "ORDER BY updated_at ASC LIMIT %s",
                    (cutoff, limit),
                )
                return [_transfer_row_to_dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.warning("settling-crypto list failed — %s", exc)
            return []


def crypto_watcher_stats(*, recent_limit: int = 25) -> Dict[str, Any]:
    """Aggregate counters + recent crypto transfer rows for the admin
    monitoring page.

    Returns ``{'counts': {status: int}, 'last_24h': {...}, 'recent': [...]}``
    or zeroed-out dict if Postgres is unavailable.
    """
    out: Dict[str, Any] = {
        "counts":   {"proposed": 0, "accepted": 0, "settling": 0,
                     "completed": 0, "failed": 0, "cancelled": 0, "expired": 0},
        "last_24h": {"completed": 0, "failed": 0, "volume_minor": 0},
        "last_7d":  {"completed": 0, "failed": 0, "volume_minor": 0},
        "settling_with_hash": 0,
        "recent":   [],
    }
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return out
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status, COUNT(*) FROM transfers "
                    "WHERE rail = 'crypto' GROUP BY status"
                )
                for status, n in cur.fetchall():
                    out["counts"][status] = int(n)

                cur.execute(
                    "SELECT COUNT(*) FROM transfers "
                    "WHERE rail = 'crypto' AND status = 'settling' "
                    "AND crypto_tx_hash IS NOT NULL"
                )
                out["settling_with_hash"] = int(cur.fetchone()[0])

                for window_key, window_s in (("last_24h", 86400),
                                             ("last_7d", 7 * 86400)):
                    cutoff = now - window_s
                    cur.execute(
                        "SELECT status, COUNT(*), COALESCE(SUM(amount_cents), 0) "
                        "FROM transfers WHERE rail='crypto' "
                        "AND status IN ('completed','failed') "
                        "AND updated_at >= %s GROUP BY status",
                        (cutoff,),
                    )
                    for status, n, vol in cur.fetchall():
                        out[window_key][status] = int(n)
                        if status == "completed":
                            out[window_key]["volume_minor"] = int(vol or 0)

                cur.execute(
                    f"SELECT {_TRANSFER_COLS} FROM transfers "
                    "WHERE rail = 'crypto' "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (recent_limit,),
                )
                out["recent"] = [_transfer_row_to_dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.warning("crypto-watcher stats failed — %s", exc)
    return out


def stripe_connect_stats(*, recent_limit: int = 25) -> Dict[str, Any]:
    """Aggregate counters for the Stripe Connect / fiat admin dashboard.

    Mirrors :func:`crypto_watcher_stats` but scoped to ``rail='fiat'``. Also
    includes connect-account counts (verified vs. pending).
    """
    out: Dict[str, Any] = {
        "counts":   {"proposed": 0, "accepted": 0, "settling": 0,
                     "completed": 0, "failed": 0, "cancelled": 0, "expired": 0},
        "last_24h": {"completed": 0, "failed": 0, "volume_minor": 0},
        "last_7d":  {"completed": 0, "failed": 0, "volume_minor": 0},
        "settling_with_pi": 0,
        "connect_accounts": {"total": 0, "verified": 0, "pending": 0},
        "recent":   [],
    }
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return out
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status, COUNT(*) FROM transfers "
                    "WHERE rail = 'fiat' GROUP BY status"
                )
                for status, n in cur.fetchall():
                    out["counts"][status] = int(n)

                cur.execute(
                    "SELECT COUNT(*) FROM transfers "
                    "WHERE rail = 'fiat' AND status = 'settling' "
                    "AND stripe_payment_intent_id IS NOT NULL"
                )
                out["settling_with_pi"] = int(cur.fetchone()[0])

                for window_key, window_s in (("last_24h", 86400),
                                             ("last_7d", 7 * 86400)):
                    cutoff = now - window_s
                    cur.execute(
                        "SELECT status, COUNT(*), COALESCE(SUM(amount_cents), 0) "
                        "FROM transfers WHERE rail='fiat' "
                        "AND status IN ('completed','failed') "
                        "AND updated_at >= %s GROUP BY status",
                        (cutoff,),
                    )
                    for status, n, vol in cur.fetchall():
                        out[window_key][status] = int(n)
                        if status == "completed":
                            out[window_key]["volume_minor"] = int(vol or 0)

                cur.execute(
                    "SELECT COUNT(*), "
                    "  COALESCE(SUM(CASE WHEN verified THEN 1 ELSE 0 END), 0) "
                    "FROM payment_accounts WHERE rail='stripe_connect'"
                )
                total, verified = cur.fetchone()
                out["connect_accounts"]["total"]    = int(total or 0)
                out["connect_accounts"]["verified"] = int(verified or 0)
                out["connect_accounts"]["pending"]  = int(total or 0) - int(verified or 0)

                cur.execute(
                    f"SELECT {_TRANSFER_COLS} FROM transfers "
                    "WHERE rail = 'fiat' "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (recent_limit,),
                )
                out["recent"] = [_transfer_row_to_dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.warning("stripe-connect stats failed — %s", exc)
    return out


def list_transfers_for_conversation(conversation_id: str, *, limit: int = 50) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_TRANSFER_COLS} FROM transfers "
                    "WHERE conversation_id = %s ORDER BY created_at DESC LIMIT %s",
                    (conversation_id, limit),
                )
                return [_transfer_row_to_dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.warning("transfer conv list failed — %s", exc)
            return []


def update_transfer(
    transfer_id: str, *,
    status: str | None = None, failure_reason: str | None = None,
    acceptance_envelope: dict | None = None,
    povi_proof_hash: str | None = None, povi_round_id: str | None = None,
    stripe_payment_intent_id: str | None = None,
    stripe_transfer_id: str | None = None,
    stripe_destination_account: str | None = None,
    crypto_tx_hash: str | None = None,
    crypto_from_address: str | None = None,
    crypto_to_address: str | None = None,
    completed: bool = False,
) -> bool:
    """Patch-update mutable fields on a transfer.

    All fields are optional; only the ones explicitly passed are touched.
    Setting ``completed=True`` stamps ``completed_at``.
    """
    fields: List[Tuple[str, Any]] = []
    if status is not None:
        fields.append(("status", status))
    if failure_reason is not None:
        fields.append(("failure_reason", failure_reason))
    if acceptance_envelope is not None:
        fields.append(("acceptance_envelope", json.dumps(acceptance_envelope)))
    if povi_proof_hash is not None:
        fields.append(("povi_proof_hash", povi_proof_hash))
    if povi_round_id is not None:
        fields.append(("povi_round_id", povi_round_id))
    if stripe_payment_intent_id is not None:
        fields.append(("stripe_payment_intent_id", stripe_payment_intent_id))
    if stripe_transfer_id is not None:
        fields.append(("stripe_transfer_id", stripe_transfer_id))
    if stripe_destination_account is not None:
        fields.append(("stripe_destination_account", stripe_destination_account))
    if crypto_tx_hash is not None:
        fields.append(("crypto_tx_hash", crypto_tx_hash))
    if crypto_from_address is not None:
        fields.append(("crypto_from_address", crypto_from_address))
    if crypto_to_address is not None:
        fields.append(("crypto_to_address", crypto_to_address))

    now = time.time()
    fields.append(("updated_at", now))
    if completed:
        fields.append(("completed_at", now))

    if not fields:
        return True

    set_clauses = []
    values = []
    for col, val in fields:
        if col == "acceptance_envelope":
            set_clauses.append(f"{col} = %s::jsonb")
        else:
            set_clauses.append(f"{col} = %s")
        values.append(val)
    values.append(transfer_id)

    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE transfers SET {', '.join(set_clauses)} WHERE id = %s",
                    values,
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("transfer update %s failed — %s", transfer_id, exc)
            return False


def get_share_token(token: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT token, conversation_id, user_id, created_at, expires_at "
                    "FROM share_tokens WHERE token = %s",
                    (token,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    "token": row[0], "conversation_id": row[1],
                    "user_id": row[2], "created_at": row[3],
                    "expires_at": row[4],
                }
        except Exception as exc:
            logger.warning("Share token get failed — %s", exc)
            return None


# ── Subscription persistence ─────────────────────────────────────────

# ── Ironclad ledger backend ─────────────────────────────────────────

_LEDGER_COLS = (
    "account_id, seq, prev_hash, entry_hash, ironclad_seal, kind, "
    "amount_minor, currency, balance_after_minor, ref_type, ref_id, "
    "counterparty_id, nrsip_envelope_hash, povi_proof_hash, rail, "
    "description, metadata, created_at"
)


def _ledger_row_to_entry(r):
    """Map a SELECT row into a transaction_ledger.LedgerEntry."""
    from nrsip.transaction_ledger import LedgerEntry
    metadata = r[16]
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = {}
    return LedgerEntry(
        account_id=r[0], seq=int(r[1]), prev_hash=r[2], entry_hash=r[3],
        ironclad_seal=r[4], kind=r[5],
        amount_minor=int(r[6]), currency=r[7],
        balance_after_minor=int(r[8]),
        ref_type=r[9], ref_id=r[10], counterparty_id=r[11],
        nrsip_envelope_hash=r[12], povi_proof_hash=r[13], rail=r[14],
        description=r[15], metadata=metadata or {}, created_at=float(r[17]),
    )


# Stable 63-bit hash of an account_id used for pg_advisory_xact_lock keys.
def _account_lock_key(account_id: str) -> int:
    import hashlib as _h
    digest = _h.sha256(account_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


class PostgresLedger:
    """Concrete LedgerBackend for the ledger_entries table.

    All writes go through pg_advisory_xact_lock per account so two
    concurrent appenders cannot pick the same seq. The chain-validate
    trigger then provides a defense-in-depth check at the row level.
    """

    def head(self, account_id: str):
        with get_conn() as conn:
            if conn is None:
                return None
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT {_LEDGER_COLS} FROM ledger_entries "
                        "WHERE account_id = %s ORDER BY seq DESC LIMIT 1",
                        (account_id,),
                    )
                    row = cur.fetchone()
                    return _ledger_row_to_entry(row) if row else None
            except Exception as exc:
                logger.warning("ledger.head failed for %s — %s", account_id, exc)
                return None

    def append(self, entry) -> bool:
        with get_conn() as conn:
            if conn is None:
                return False
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (_account_lock_key(entry.account_id),),
                    )
                    cur.execute(
                        f"INSERT INTO ledger_entries ({_LEDGER_COLS}) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                        "%s, %s, %s, %s, %s, %s, %s::jsonb, %s)",
                        (
                            entry.account_id, entry.seq, entry.prev_hash,
                            entry.entry_hash, entry.ironclad_seal, entry.kind,
                            entry.amount_minor, entry.currency,
                            entry.balance_after_minor, entry.ref_type,
                            entry.ref_id, entry.counterparty_id,
                            entry.nrsip_envelope_hash, entry.povi_proof_hash,
                            entry.rail, entry.description,
                            json.dumps(entry.metadata or {}),
                            entry.created_at,
                        ),
                    )
                conn.commit()
                return True
            except Exception as exc:
                conn.rollback()
                logger.warning(
                    "ledger.append failed for account=%s seq=%d — %s",
                    entry.account_id, entry.seq, exc,
                )
                return False

    def list(
        self,
        account_id: str,
        *,
        limit: int = 50,
        before_seq: Optional[int] = None,
        since_ts: Optional[float] = None,
        kinds: Optional[List[str]] = None,
        currency: Optional[str] = None,
    ):
        clauses = ["account_id = %s"]
        args: List[Any] = [account_id]
        if before_seq is not None:
            clauses.append("seq < %s")
            args.append(before_seq)
        if since_ts is not None:
            clauses.append("created_at >= %s")
            args.append(since_ts)
        if kinds:
            clauses.append("kind = ANY(%s)")
            args.append(list(kinds))
        if currency:
            clauses.append("currency = %s")
            args.append(currency)
        args.append(int(max(1, min(500, limit))))
        sql = (
            f"SELECT {_LEDGER_COLS} FROM ledger_entries "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY seq DESC LIMIT %s"
        )
        with get_conn() as conn:
            if conn is None:
                return []
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, args)
                    return [_ledger_row_to_entry(r) for r in cur.fetchall()]
            except Exception as exc:
                logger.warning("ledger.list failed for %s — %s", account_id, exc)
                return []

    def get(self, account_id: str, seq: int):
        with get_conn() as conn:
            if conn is None:
                return None
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT {_LEDGER_COLS} FROM ledger_entries "
                        "WHERE account_id = %s AND seq = %s",
                        (account_id, int(seq)),
                    )
                    row = cur.fetchone()
                    return _ledger_row_to_entry(row) if row else None
            except Exception as exc:
                logger.warning("ledger.get %s/%d failed — %s", account_id, seq, exc)
                return None

    def balances(self, account_id: str) -> Dict[str, int]:
        """Per-currency *latest* balance_after_minor (not a sum — the entry
        already carries the running balance, so we just take the most-recent
        entry per currency).
        """
        with get_conn() as conn:
            if conn is None:
                return {}
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT DISTINCT ON (currency) currency, balance_after_minor "
                        "FROM ledger_entries WHERE account_id = %s "
                        "ORDER BY currency, seq DESC",
                        (account_id,),
                    )
                    return {row[0]: int(row[1]) for row in cur.fetchall()}
            except Exception as exc:
                logger.warning("ledger.balances failed for %s — %s", account_id, exc)
                return {}

    def chain_for_verify(self, account_id: str, *, max_entries: int = 10000):
        """Yield entries for `account_id` in ascending seq for chain verification."""
        with get_conn() as conn:
            if conn is None:
                return
            try:
                with conn.cursor("ledger_chain_verify") as cur:
                    cur.itersize = 1000
                    cur.execute(
                        f"SELECT {_LEDGER_COLS} FROM ledger_entries "
                        "WHERE account_id = %s ORDER BY seq ASC",
                        (account_id,),
                    )
                    seen = 0
                    for row in cur:
                        seen += 1
                        if seen > max_entries:
                            return
                        yield _ledger_row_to_entry(row)
            except Exception as exc:
                logger.warning("ledger.chain_for_verify failed for %s — %s", account_id, exc)
                return


_ledger_singleton: Optional[PostgresLedger] = None


def get_ledger() -> "PostgresLedger":
    """Module-level singleton (cheap; PostgresLedger holds no state)."""
    global _ledger_singleton
    if _ledger_singleton is None:
        _ledger_singleton = PostgresLedger()
    return _ledger_singleton


# ── Disputes ─────────────────────────────────────────────────────────

def file_dispute(
    *, account_id: str, seq: int, user_id: str,
    reason: str, detail: str | None = None,
) -> Optional[int]:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO ledger_disputes "
                    "(account_id, seq, user_id, reason, detail, created_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                    (account_id, int(seq), user_id, reason, detail, now),
                )
                row = cur.fetchone()
            conn.commit()
            return int(row[0]) if row else None
        except Exception as exc:
            conn.rollback()
            logger.warning("dispute file failed — %s", exc)
            return None


def list_disputes_for_user(user_id: str, *, limit: int = 50) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, account_id, seq, reason, detail, status, "
                    "resolution, created_at, resolved_at "
                    "FROM ledger_disputes WHERE user_id = %s "
                    "ORDER BY created_at DESC LIMIT %s",
                    (user_id, limit),
                )
                return [
                    {
                        "id": int(r[0]), "account_id": r[1], "seq": int(r[2]),
                        "reason": r[3], "detail": r[4], "status": r[5],
                        "resolution": r[6], "created_at": float(r[7]),
                        "resolved_at": float(r[8]) if r[8] else None,
                    }
                    for r in cur.fetchall()
                ]
        except Exception as exc:
            logger.warning("dispute list failed — %s", exc)
            return []


# ── Native NRS Credit Line ──────────────────────────────────────────

def upsert_credit_line(
    *, user_id: str, currency: str = "USD",
    limit_minor: int, apr_bps: int, tier: str, score: float,
) -> bool:
    """Idempotent upsert of underwriting result."""
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO credit_lines
                       (user_id, currency, limit_minor, balance_minor, apr_bps,
                        tier, score, last_underwritten_at, created_at, updated_at)
                       VALUES (%s, %s, %s, 0, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (user_id, currency) DO UPDATE SET
                         limit_minor = EXCLUDED.limit_minor,
                         apr_bps = EXCLUDED.apr_bps,
                         tier = EXCLUDED.tier,
                         score = EXCLUDED.score,
                         last_underwritten_at = EXCLUDED.last_underwritten_at,
                         updated_at = EXCLUDED.updated_at""",
                    (user_id, currency, int(limit_minor), int(apr_bps),
                     tier, float(score), now, now, now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("credit_line upsert failed — %s", exc)
            return False


def get_credit_line(user_id: str, currency: str = "USD") -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_id, currency, limit_minor, balance_minor, apr_bps, "
                    "tier, score, last_underwritten_at, last_interest_accrued_at, "
                    "created_at, updated_at "
                    "FROM credit_lines WHERE user_id = %s AND currency = %s",
                    (user_id, currency),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    "user_id": row[0], "currency": row[1],
                    "limit_minor": int(row[2]), "balance_minor": int(row[3]),
                    "apr_bps": int(row[4]), "tier": row[5],
                    "score": float(row[6]),
                    "last_underwritten_at": float(row[7]) if row[7] else None,
                    "last_interest_accrued_at": float(row[8]) if row[8] else None,
                    "created_at": float(row[9]), "updated_at": float(row[10]),
                    "available_minor": max(0, int(row[2]) - int(row[3])),
                }
        except Exception as exc:
            logger.warning("credit_line get failed — %s", exc)
            return None


def adjust_credit_balance(
    *, user_id: str, currency: str, delta_minor: int,
) -> Optional[int]:
    """Atomically add ``delta_minor`` to the outstanding balance.

    Positive delta = draw (user borrows more); negative delta = repay.
    Returns the new balance, or None on failure / insufficient credit.
    """
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT limit_minor, balance_minor FROM credit_lines "
                    "WHERE user_id = %s AND currency = %s FOR UPDATE",
                    (user_id, currency),
                )
                row = cur.fetchone()
                if not row:
                    conn.rollback()
                    return None
                limit_minor, current_balance = int(row[0]), int(row[1])
                new_balance = current_balance + int(delta_minor)
                if new_balance < 0:
                    new_balance = 0
                if new_balance > limit_minor:
                    conn.rollback()
                    return None
                cur.execute(
                    "UPDATE credit_lines SET balance_minor = %s, updated_at = %s "
                    "WHERE user_id = %s AND currency = %s",
                    (new_balance, now, user_id, currency),
                )
            conn.commit()
            return new_balance
        except Exception as exc:
            conn.rollback()
            logger.warning("credit_line adjust failed — %s", exc)
            return None


# ── Subscriptions ───────────────────────────────────────────────────

def upsert_subscription(
    user_id: str, plan: str, status: str = "active",
    stripe_sub_id: str | None = None, metadata: dict | None = None,
) -> bool:
    now = time.time()
    with get_conn() as conn:
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO billing_events
                       (user_id, event_type, amount_cents, currency,
                        stripe_event_id, metadata, created_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    (user_id, f"subscription.{status}", 0, "USD",
                     stripe_sub_id, json.dumps({
                         "plan": plan, "status": status,
                         **(metadata or {}),
                     }), now),
                )
            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            logger.warning("Subscription upsert failed — %s", exc)
            return False
