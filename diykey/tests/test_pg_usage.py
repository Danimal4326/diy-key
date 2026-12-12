# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""How full the key's PostgreSQL is (host/pg_usage.py)."""
import os
import subprocess
import threading
import time
import unittest
from unittest import mock


from diykey.host import pg_usage
from diykey.protocol.ucp4 import actions
from diykey.host import pg_access

# The service environment must not leak into tests; each test sets what it needs.
for _key in [k for k in os.environ if k.startswith("DIYKEY_")]:
    os.environ.pop(_key, None)


class TestPsqlUsage(unittest.TestCase):
    """systemMetrics PsqlUsage: Protect trims the key's ramDetections at >= 0.8."""

    def setUp(self):
        self._reset()
        self.addCleanup(self._reset)

    @staticmethod
    def _reset():
        pg_usage._psql_usage_state.update(value=None, extension=False, thread=None)

    def _usage(self, stdout="32000000000\n", rc=0, budget="64", cmd=(["psql"], None)):
        run = mock.Mock(return_value=mock.Mock(returncode=rc, stdout=stdout, stderr="x"))
        with mock.patch.dict(os.environ, {"DIYKEY_PSQL_BUDGET_GB": budget}), \
                mock.patch.object(pg_access, "psql_cmd", return_value=cmd), \
                mock.patch.object(subprocess, "run", run):
            return pg_usage._sample_psql_usage(), run

    def test_used_bytes_over_budget(self):
        value, run = self._usage()
        self.assertEqual(value, 0.5)
        # Asked in Protect's database, size minus reusable free space (falls after VACUUM).
        sql = run.call_args.kwargs["input"]
        self.assertIn("pg_freespace", sql)
        self.assertIn("pg_database_size(current_database())", sql)
        self.assertEqual(run.call_args.kwargs["timeout"], pg_usage.PSQL_USAGE_TIMEOUT)

    def test_extension_created_until_a_sample_succeeds(self):
        _, run = self._usage(rc=2)
        self.assertIn("CREATE EXTENSION", run.call_args.kwargs["input"])
        _, run = self._usage()
        self.assertIn("CREATE EXTENSION", run.call_args.kwargs["input"])
        _, run = self._usage()
        self.assertNotIn("CREATE EXTENSION", run.call_args.kwargs["input"])

    def test_runs_in_protects_database(self):
        cmd = mock.Mock(return_value=(["psql"], None))
        with mock.patch.object(pg_access, "psql_cmd", cmd), \
                mock.patch.object(subprocess, "run",
                                  return_value=mock.Mock(returncode=0, stdout="1\n", stderr="")):
            pg_usage._sample_psql_usage()
        cmd.assert_called_once_with("unifi-protect")

    def test_last_line_is_the_value(self):
        # psql -q still prints nothing for CREATE EXTENSION, but tolerate a leading line.
        self.assertEqual(self._usage(stdout="CREATE EXTENSION\n16000000000\n")[0], 0.25)

    def test_capped_at_one(self):
        self.assertEqual(self._usage(stdout="900000000000\n")[0], 1.0)

    def test_none_without_postgres_or_budget(self):
        self.assertIsNone(self._usage(cmd=(None, "no DIYKEY_PG_SOCKET"))[0])
        self.assertIsNone(self._usage(budget="0")[0])
        self.assertIsNone(self._usage(rc=2)[0])
        self.assertIsNone(self._usage(stdout="")[0])

    def test_timeout_is_none(self):
        run = mock.Mock(side_effect=subprocess.TimeoutExpired("psql", 30))
        with mock.patch.object(pg_access, "psql_cmd", return_value=(["psql"], None)), \
                mock.patch.object(subprocess, "run", run):
            self.assertIsNone(pg_usage._sample_psql_usage())

    def _run_sampler(self, sample, interval=0.01):
        """Start the sampler with ``sample`` patched in for its whole life."""
        patcher = mock.patch.object(pg_usage, "_sample_psql_usage", sample)
        patcher.start()
        self.addCleanup(patcher.stop)
        stop = threading.Event()
        thread = pg_usage.start_psql_usage_sampler(stop=stop, interval=interval)
        self.addCleanup(thread.join, 5)
        self.addCleanup(stop.set)
        return stop, thread

    def test_sampler_updates_the_cache(self):
        values = iter([0.3, None, 0.4])
        seen = []
        done = threading.Event()

        def sample():
            try:
                return next(values)
            except StopIteration:
                done.set()
                return 0.4
            finally:
                seen.append(pg_usage._psql_usage())

        stop, thread = self._run_sampler(sample)
        self.assertTrue(done.wait(5))
        stop.set()
        thread.join(5)
        # Each sample replaces the last, a failed one included.
        self.assertEqual(seen[:3], [None, 0.3, None])
        self.assertEqual(pg_usage._psql_usage(), 0.4)

    def test_sampler_starts_once(self):
        stop, first = self._run_sampler(mock.Mock(return_value=None), interval=60)
        self.assertIs(pg_usage.start_psql_usage_sampler(stop=stop, interval=60), first)

    def test_system_metrics_never_runs_psql(self):
        run = mock.Mock(side_effect=AssertionError("psql on the reader thread"))
        with mock.patch.object(subprocess, "run", run), \
                mock.patch.object(pg_access, "psql_cmd", return_value=(["psql"], None)):
            reply = actions.handle_action({"action": "systemMetrics"}, {}, {})
        run.assert_not_called()
        self.assertNotIn("PsqlUsage", [m["name"] for m in reply["systemMetrics"]])

    def test_hanging_psql_does_not_block_the_reply(self):
        release = threading.Event()
        started = threading.Event()

        def hang():
            started.set()
            release.wait(10)
            return 0.5

        self._run_sampler(hang, interval=60)
        self.addCleanup(release.set)
        self.assertTrue(started.wait(5))
        t0 = time.monotonic()
        reply = actions.handle_action({"action": "systemMetrics"}, {}, {})
        self.assertLess(time.monotonic() - t0, 2)
        self.assertNotIn("PsqlUsage", [m["name"] for m in reply["systemMetrics"]])

    def _budget(self, env, disk_bytes=None):
        st = mock.Mock(f_frsize=4096, f_blocks=(disk_bytes or 0) // 4096)
        statvfs = (mock.Mock(return_value=st) if disk_bytes
                   else mock.Mock(side_effect=OSError("no disk")))
        clean = {k: v for k, v in os.environ.items() if k != "DIYKEY_PSQL_BUDGET_GB"}
        clean.update(env)
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(os, "statvfs", statvfs):
            return pg_usage._psql_budget_bytes()

    def test_default_budget_is_a_quarter_of_the_disk(self):
        self.assertEqual(self._budget({}, disk_bytes=32 * 2**30), 8 * 2**30)

    def test_budget_measures_the_state_folders_disk(self):
        statvfs = mock.Mock(side_effect=OSError("no disk"))
        with mock.patch.dict(pg_usage._psql_usage_state, {"disk": "/state"}), \
                mock.patch.object(os, "statvfs", statvfs):
            pg_usage._psql_budget_bytes()
        statvfs.assert_called_once_with("/state")

    def test_default_budget_is_capped(self):
        self.assertEqual(self._budget({}, disk_bytes=2 * 10**12), 32e9)
        self.assertEqual(self._budget({}), 32e9)  # disk size unknown

    def test_env_budget_wins(self):
        self.assertEqual(self._budget({"DIYKEY_PSQL_BUDGET_GB": "10"}, disk_bytes=32 * 2**30), 10e9)
        self.assertEqual(self._budget({"DIYKEY_PSQL_BUDGET_GB": "0"}, disk_bytes=32 * 2**30), 0)
        with self.assertLogs("diykey.pg", "WARNING"):
            self.assertEqual(self._budget({"DIYKEY_PSQL_BUDGET_GB": "lots"},
                                          disk_bytes=32 * 2**30), 8 * 2**30)

    def test_system_metrics_reports_it(self):
        with mock.patch.object(pg_usage, "_psql_usage", return_value=0.81):
            reply = actions.handle_action({"action": "systemMetrics"}, {}, {})
        self.assertIn({"name": "PsqlUsage", "value": 0.81}, reply["systemMetrics"])


if __name__ == "__main__":
    unittest.main()
