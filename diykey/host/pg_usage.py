# SPDX-License-Identifier: AGPL-3.0-or-later
"""How full the key's PostgreSQL is, sampled in the background for systemMetrics' storage."""
import logging
import os
import subprocess
import threading
from diykey.core import config
from diykey.host import pg_access


log = logging.getLogger("diykey.pg")


# Protect reads systemMetrics every 5 minutes, so sampling more often only adds load. The
# timeout bounds the sampler thread, never an RPC.
PSQL_USAGE_INTERVAL = 300.0


PSQL_USAGE_TIMEOUT = 30


# Setup creates the extension (deploy/postgres/init.sql, diykey_pg_init.sh); the sampler also creates it
# once, for a database set up without it.
PSQL_EXTENSION_SQL = "CREATE EXTENSION IF NOT EXISTS pg_freespacemap;\n"


# Not pg_database_size alone: VACUUM keeps freed pages, so it would never drop after Protect's
# clean-up at 0.8 and Protect would keep deleting.
PSQL_USED_BYTES_SQL = (
    "SELECT pg_database_size(current_database()) - COALESCE((SELECT sum(f.avail) FROM pg_class c "
    "CROSS JOIN LATERAL pg_freespace(c.oid) f WHERE c.relkind IN ('r', 't', 'm', 'i') "
    "AND c.relpersistence <> 't'), 0);\n")


_psql_usage_lock = threading.Lock()


_psql_usage_state = {"value": None, "extension": False, "thread": None}


PSQL_BUDGET_MAX = 32e9


def _psql_budget_bytes():
    """Protect already trims to recording retention and 1.2M rows; this only has to stop a
    small disk from filling first."""
    raw = os.environ.get("DIYKEY_PSQL_BUDGET_GB", "").strip()
    if raw:
        try:
            return float(raw) * 1e9
        except ValueError:
            log.warning("DIYKEY_PSQL_BUDGET_GB=%r is not a number; using the default", raw)
    try:
        st = os.statvfs(_psql_usage_state.get("disk") or config.LEGACY_STATE_DIR)
        return min(PSQL_BUDGET_MAX, st.f_frsize * st.f_blocks / 4)
    except OSError:
        return PSQL_BUDGET_MAX


def _sample_psql_usage():
    """Used fraction of the budget from one psql query, or None when PostgreSQL can't say."""
    budget = _psql_budget_bytes()
    cmd, _ = pg_access.psql_cmd("unifi-protect")
    if cmd is None or budget <= 0:
        return None
    sql = ("" if _psql_usage_state["extension"] else PSQL_EXTENSION_SQL) + PSQL_USED_BYTES_SQL
    try:
        r = subprocess.run(cmd + ["-At"], input=sql, capture_output=True, text=True,
                           timeout=PSQL_USAGE_TIMEOUT)
        if r.returncode != 0:
            log.debug("PsqlUsage: psql exited %d: %s", r.returncode, r.stderr.strip())
            return None
        used = int(r.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        log.debug("PsqlUsage: %r", e)
        return None
    _psql_usage_state["extension"] = True
    return round(max(0.0, min(1.0, used / budget)), 4)


def _psql_usage_loop(stop, interval=PSQL_USAGE_INTERVAL):
    while True:
        value = _sample_psql_usage()
        with _psql_usage_lock:
            _psql_usage_state["value"] = value
        if stop.wait(interval):
            return


def start_psql_usage_sampler(stop=None, interval=PSQL_USAGE_INTERVAL, state_dir=None):
    """Sample PsqlUsage in the background: psql can hang on a slow or missing PostgreSQL,
    and systemMetrics is answered on the ucp4 reader thread, which also carries keepalives.
    `state_dir` names the disk the default budget is a quarter of."""
    with _psql_usage_lock:
        if state_dir:
            _psql_usage_state["disk"] = state_dir
        thread = _psql_usage_state["thread"]
        if thread is not None and thread.is_alive():
            return thread
        thread = threading.Thread(target=_psql_usage_loop,
                                  args=(stop or threading.Event(), interval),
                                  daemon=True, name="diykey-psql-usage")
        _psql_usage_state["thread"] = thread
        thread.start()
        return thread


def _psql_usage():
    """The last sample: None before the first one and while PostgreSQL can't answer."""
    with _psql_usage_lock:
        return _psql_usage_state["value"]
