"""Tests for exact mid-history retraction, generation isolation, and optimistic-lock staleness."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from niobate_pull_bal.boule_feed.service import synthesize_furnace_stream
from niobate_pull_bal.crystal_journal.contracts import StaleOperationError
from niobate_pull_bal.crystal_journal.service import CrystalJournalStore
from niobate_pull_bal.pipeline import NiobatePullPipeline
from niobate_pull_bal.pull_update.service import apply_weight_delta


def _frames(seed: int, boules: int = 24) -> list[dict]:
    return [f.to_dict() for f in synthesize_furnace_stream(boules=boules, seed=seed)]


def _max_weight_diff(a: dict, b: dict) -> float:
    diffs = [
        abs(a["pull_bias"] - b["pull_bias"]),
        abs(a["convexity_bias"] - b["convexity_bias"]),
        *(abs(x - y) for x, y in zip(a["pull_weights"], b["pull_weights"])),
        *(abs(x - y) for x, y in zip(a["convexity_weights"], b["convexity_weights"])),
    ]
    return max(diffs)


class TestRetractionReplay(unittest.TestCase):
    def test_mid_shard_retraction_matches_never_ingested_history(self) -> None:
        frames = _frames(1403, 60)
        a, b, c, d = frames[:15], frames[15:30], frames[30:45], frames[45:60]

        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            ra = pipe.ingest_and_align(a, "ck-a", "sh-a", 0, chunk_size=8, verify_equivalence=False)
            rb = pipe.ingest_and_align(b, "ck-b", "sh-b", ra["occ_version"], chunk_size=8, verify_equivalence=False)
            rc = pipe.ingest_and_align(c, "ck-c", "sh-c", rb["occ_version"], chunk_size=8, verify_equivalence=False)
            rd = pipe.ingest_and_align(d, "ck-d", "sh-d", rc["occ_version"], chunk_size=8, verify_equivalence=False)
            ret = pipe.retract_shard("sh-b", expected_occ_version=rd["occ_version"])
            self.assertTrue(ret["replayed"])

            clean = NiobatePullPipeline(db_path=":memory:")
            try:
                ca = clean.ingest_and_align(a, "ck-a", "sh-a", 0, chunk_size=8, verify_equivalence=False)
                cc = clean.ingest_and_align(c, "ck-c", "sh-c", ca["occ_version"], chunk_size=8, verify_equivalence=False)
                cd = clean.ingest_and_align(d, "ck-d", "sh-d", cc["occ_version"], chunk_size=8, verify_equivalence=False)
                self.assertEqual(_max_weight_diff(ret["weights"], cd["weights"]), 0.0)
            finally:
                clean.close()
        finally:
            pipe.close()

    def test_latest_shard_retraction_restores_prior_checkpoint(self) -> None:
        frames = _frames(7, 30)
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            ra = pipe.ingest_and_align(frames[:15], "ck-a", "sh-a", 0, chunk_size=6, verify_equivalence=False)
            rb = pipe.ingest_and_align(frames[15:], "ck-b", "sh-b", ra["occ_version"], chunk_size=6, verify_equivalence=False)
            ret = pipe.retract_shard("sh-b", expected_occ_version=rb["occ_version"])
            self.assertEqual(_max_weight_diff(ret["weights"], ra["weights"]), 0.0)
        finally:
            pipe.close()

    def test_repeated_retraction_is_idempotent_and_does_not_move_weights(self) -> None:
        frames = _frames(11, 20)
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            ra = pipe.ingest_and_align(frames[:10], "ck-a", "sh-a", 0, verify_equivalence=False)
            rb = pipe.ingest_and_align(frames[10:], "ck-b", "sh-b", ra["occ_version"], verify_equivalence=False)
            first = pipe.retract_shard("sh-b", expected_occ_version=rb["occ_version"])
            again = pipe.retract_shard("sh-b", reason="repeat")
            self.assertTrue(again["already_retracted"])
            self.assertEqual(again["occ_version"], first["occ_version"])
            self.assertEqual(_max_weight_diff(again["weights"], first["weights"]), 0.0)
        finally:
            pipe.close()

    def test_reset_rollover_shields_new_weights_from_old_shard_retraction(self) -> None:
        frames = _frames(3, 24)
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            ra = pipe.ingest_and_align(frames, "ck-old", "sh-old", 0, verify_equivalence=False)
            roll = pipe.publish_rule(
                "cz-ln-2026.09", 0.1, 0.1, 4.0, reset_weights=True, expected_occ_version=ra["occ_version"],
            )
            before = pipe.journal.get_checkpoint().state.to_dict()
            ret = pipe.retract_shard("sh-old", expected_occ_version=roll["occ_version"])
            after = pipe.journal.get_checkpoint().state
            self.assertTrue(ret["cross_generation"])
            self.assertEqual(after.recipe_version, "cz-ln-2026.09")
            self.assertEqual(_max_weight_diff(before, after.to_dict()), 0.0)
            self.assertEqual(after.rollover_count, 1)
            # The audit row is still marked retracted.
            self.assertEqual(pipe.journal.get_shard("sh-old").status, "retracted")
        finally:
            pipe.close()

    def test_commit_after_rollover_is_not_affected_by_old_retraction(self) -> None:
        old_frames = _frames(5, 20)
        new_frames = [f.to_dict() for f in synthesize_furnace_stream(boules=12, seed=99, recipe_version="cz-ln-2026.09")]
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            ra = pipe.ingest_and_align(old_frames, "ck-old", "sh-old", 0, verify_equivalence=False)
            roll = pipe.publish_rule("cz-ln-2026.09", 0.1, 0.1, 4.0, reset_weights=True, expected_occ_version=ra["occ_version"])
            ret = pipe.retract_shard("sh-old", expected_occ_version=roll["occ_version"])
            rn = pipe.ingest_and_align(new_frames, "ck-new", "sh-new", ret["occ_version"], verify_equivalence=False)

            clean = NiobatePullPipeline(db_path=":memory:")
            try:
                clean.publish_rule("cz-ln-2026.09", 0.1, 0.1, 4.0, reset_weights=True)
                cn = clean.ingest_and_align(new_frames, "ck-new", "sh-new", 1, verify_equivalence=False)
                self.assertEqual(_max_weight_diff(rn["weights"], cn["weights"]), 0.0)
            finally:
                clean.close()
        finally:
            pipe.close()

    def test_stale_retract_and_publish_requests_are_rejected(self) -> None:
        frames = _frames(13, 20)
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            ra = pipe.ingest_and_align(frames[:10], "ck-a", "sh-a", 0, verify_equivalence=False)
            rb = pipe.ingest_and_align(frames[10:], "ck-b", "sh-b", ra["occ_version"], verify_equivalence=False)
            with self.assertRaises(StaleOperationError) as ctx:
                pipe.retract_shard("sh-a", expected_occ_version=ra["occ_version"])
            self.assertEqual(ctx.exception.actual, rb["occ_version"])
            with self.assertRaises(StaleOperationError):
                pipe.publish_rule("cz-ln-2026.10", expected_occ_version=0)
            # Journal and weights untouched after rejected requests.
            self.assertEqual(pipe.journal.get_checkpoint().occ_version, rb["occ_version"])
            self.assertEqual(pipe.journal.get_shard("sh-a").status, "committed")
        finally:
            pipe.close()

    def test_concurrent_retractions_only_one_mutates_checkpoint(self) -> None:
        frames = _frames(17, 30)
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            ra = pipe.ingest_and_align(frames[:10], "ck-a", "sh-a", 0, verify_equivalence=False)
            rb = pipe.ingest_and_align(frames[10:20], "ck-b", "sh-b", ra["occ_version"], verify_equivalence=False)
            pipe.ingest_and_align(frames[20:], "ck-c", "sh-c", rb["occ_version"], verify_equivalence=False)
            base_occ = pipe.journal.get_checkpoint().occ_version

            errors: list[Exception] = []

            def retract(shard: str) -> None:
                try:
                    pipe.retract_shard(shard, expected_occ_version=base_occ)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            t1 = threading.Thread(target=retract, args=("sh-a",))
            t2 = threading.Thread(target=retract, args=("sh-b",))
            t1.start(); t2.start(); t1.join(); t2.join()
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], StaleOperationError)
            statuses = {s.shard_id: s.status for s in pipe.journal.list_shards()}
            self.assertEqual(len([s for s in statuses.values() if s == "retracted"]), 1)
        finally:
            pipe.close()

    def test_replay_state_persists_across_database_reopen(self) -> None:
        frames = _frames(23, 30)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "replay.sqlite3"
            pipe = NiobatePullPipeline(db_path=db_file)
            try:
                ra = pipe.ingest_and_align(frames[:10], "ck-a", "sh-a", 0, verify_equivalence=False)
                rb = pipe.ingest_and_align(frames[10:20], "ck-b", "sh-b", ra["occ_version"], verify_equivalence=False)
                pipe.ingest_and_align(frames[20:], "ck-c", "sh-c", rb["occ_version"], verify_equivalence=False)
                occ = pipe.journal.get_checkpoint().occ_version
                ret = pipe.retract_shard("sh-b", expected_occ_version=occ)
                expected_weights = ret["weights"]
            finally:
                pipe.close()

            reopened = CrystalJournalStore(db_path=db_file)
            try:
                ckpt = reopened.get_checkpoint()
                self.assertEqual(ckpt.state.to_dict()["pull_weights"], expected_weights["pull_weights"])
                self.assertEqual(reopened.get_shard("sh-b").status, "retracted")
                # Stored replay frames survived the restart.
                self.assertTrue(reopened.get_shard("sh-a").frames_payload)
            finally:
                reopened.close()

    def test_legacy_store_delta_retraction_still_supported(self) -> None:
        # Direct store usage (no replay frames) keeps the additive-delta fallback available.
        store = CrystalJournalStore(db_path=":memory:")
        try:
            base = store.get_checkpoint().state
            from niobate_pull_bal.pull_update.contracts import PullModelDelta

            delta = PullModelDelta((0.05, 0.0, 0.0, 0.0, 0.0), 0.01, (0.02, 0.0, 0.0, 0.0, 0.0), 0.0)
            updated = apply_weight_delta(base, delta, sign=1.0)
            store.commit_shard_update("ck-1", "sh-1", 0, updated, delta, "dig", 4, {})
            out = store.retract_shard("sh-1")
            self.assertEqual(out.occ_version, 2)
            self.assertEqual(out.rolled_back_state.pull_weights, base.pull_weights)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
