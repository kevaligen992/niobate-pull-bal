"""End-to-end orchestration pipeline for lithium niobate thermal reduction and model updates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame, IngestReport, StageWindow
from niobate_pull_bal.boule_feed.service import (
    build_stage_windows, ingest_and_clip, load_recipe_config, parse_furnace_frames,
    split_into_microbatches, synthesize_furnace_stream,
)
from niobate_pull_bal.crucible_sum.service import merge_reduction_states, reduce_frames
from niobate_pull_bal.crystal_journal.contracts import ShardContributionRecord, ShardNotFoundError
from niobate_pull_bal.crystal_journal.service import CrystalJournalStore
from niobate_pull_bal.facet_verify.service import reconcile_convexity_residuals, verify_five_state_equivalence
from niobate_pull_bal.melt_zscore.service import fit_thermal_scaler, transform_frames
from niobate_pull_bal.meniscus_veto.service import evaluate_batch_veto, load_thermal_envelope
from niobate_pull_bal.pull_update.contracts import PullModelState, RecipeVersionLockError, RidgeHyperparams
from niobate_pull_bal.pull_update.service import MicroBatchGradientAccumulator, merge_accumulators


class NiobatePullPipeline:
    """Stateful coordinator linking telemetry ingestion, deterministic reduction, ridge stepping, and WAL journal."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        recipe_config_path: str | Path | None = None,
        envelope_config_path: str | Path | None = None,
    ) -> None:
        self.recipe_cfg = load_recipe_config(recipe_config_path)
        self.envelope = load_thermal_envelope(envelope_config_path)
        self.stage_windows = build_stage_windows(self.recipe_cfg["stage_windows_ms"])
        default_recipe = str(self.recipe_cfg["recipe_version"])
        default_hp = RidgeHyperparams.from_dict(self.recipe_cfg["ridge_hyperparams"])
        self.sentinels = tuple(float(s) for s in self.recipe_cfg.get("missing_sentinels", (-9999.0, -999.0)))
        self.journal = CrystalJournalStore(db_path=db_path, default_recipe=default_recipe, default_hyperparams=default_hp)

    def close(self) -> None:
        self.journal.close()

    def health_status(self) -> dict[str, Any]:
        ckpt, rule = self.journal.get_checkpoint(), self.journal.get_active_rule()
        return {
            "status": "ok", "service": "niobate_pull_bal", "active_recipe": rule.recipe_version,
            "occ_version": ckpt.occ_version, "journal_mode": self.journal.journal_mode(),
        }

    def _clip_frames(
        self,
        raw_frames: Sequence[dict[str, Any] | FurnaceFrame],
        target_recipe: str,
        window_start_ms: int | None,
        window_end_ms: int | None,
    ) -> IngestReport:
        parsed = parse_furnace_frames(raw_frames, default_recipe=target_recipe)
        explicit_win = StageWindow("custom", window_start_ms, window_end_ms) if (window_start_ms is not None and window_end_ms is not None) else None
        ingest_report = ingest_and_clip(parsed, window=explicit_win, stage_windows=None if explicit_win else self.stage_windows)
        for frame in ingest_report.accepted:
            if frame.recipe_version != target_recipe:
                raise RecipeVersionLockError(f"Frame recipe {frame.recipe_version} violates active {target_recipe}")
        return ingest_report

    def _step_clean_frames(
        self,
        clean_frames: Sequence[FurnaceFrame],
        base_state: PullModelState,
        hyperparams: RidgeHyperparams,
        chunk_size: int,
    ) -> tuple[PullModelState, str]:
        """Deterministically reduce and ridge-step one shard; shared by ingestion and retraction replay."""
        scaler = fit_thermal_scaler(clean_frames, base_state.recipe_version, sentinels=self.sentinels)
        partial_reds, accumulators = [], []
        for sl in split_into_microbatches(list(clean_frames), max(1, chunk_size)):
            partial_reds.append(reduce_frames(sl.frames, base_state.recipe_version, sentinels=self.sentinels))
            veto_summary = evaluate_batch_veto(transform_frames(sl.frames, scaler), self.envelope)
            acc = MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams)
            acc.accumulate_verdicts(veto_summary.verdicts)
            accumulators.append(acc)

        merged_red = merge_reduction_states(partial_reds)
        if accumulators:
            step_report = merge_accumulators(accumulators).apply_step()
        else:
            step_report = MicroBatchGradientAccumulator(base_state, hyperparams).apply_step()
        return step_report.updated_state, merged_red.canonical_digest

    def publish_rule(
        self,
        recipe_version: str,
        l2_lambda: float = 0.08,
        learning_rate: float = 0.12,
        max_grad_norm: float = 4.5,
        reset_weights: bool = False,
        expected_occ_version: int | None = None,
    ) -> dict[str, Any]:
        rule, ckpt = self.journal.publish_rule(
            recipe_version, RidgeHyperparams(l2_lambda, learning_rate, max_grad_norm),
            reset_weights=reset_weights, expected_occ_version=expected_occ_version,
        )
        return {
            "recipe_version": rule.recipe_version, "hyperparams": rule.hyperparams.to_dict(),
            "occ_version": ckpt.occ_version, "rollover_count": ckpt.state.rollover_count, "accumulator_reset": True,
        }

    def ingest_and_align(
        self,
        raw_frames: Sequence[dict[str, Any] | FurnaceFrame],
        commit_key: str,
        shard_id: str,
        expected_occ_version: int,
        recipe_version: str | None = None,
        window_start_ms: int | None = None,
        window_end_ms: int | None = None,
        chunk_size: int = 16,
        verify_equivalence: bool = True,
    ) -> dict[str, Any]:
        """Run full micro-batch reduction, veto, ridge step, reconciliation, and journal commit."""
        active_rule, ckpt = self.journal.get_active_rule(), self.journal.get_checkpoint()
        target_recipe = recipe_version or active_rule.recipe_version

        existing = self.journal.get_commit(commit_key)
        if existing is not None:
            return {**existing["response_json"], "replayed": True}

        if target_recipe != active_rule.recipe_version:
            raise RecipeVersionLockError(f"Active recipe is {active_rule.recipe_version}, cannot ingest {target_recipe}")

        ingest_report = self._clip_frames(raw_frames, active_rule.recipe_version, window_start_ms, window_end_ms)
        clean_frames = list(ingest_report.accepted)

        scaler = fit_thermal_scaler(clean_frames, active_rule.recipe_version, sentinels=self.sentinels)
        partial_reds, accumulators, all_verdicts = [], [], []
        for sl in split_into_microbatches(clean_frames, max(1, chunk_size)):
            partial_reds.append(reduce_frames(sl.frames, active_rule.recipe_version, sentinels=self.sentinels))
            veto_summary = evaluate_batch_veto(transform_frames(sl.frames, scaler), self.envelope)
            acc = MicroBatchGradientAccumulator(ckpt.state, hyperparams=active_rule.hyperparams)
            acc.accumulate_verdicts(veto_summary.verdicts)
            accumulators.append(acc)
            all_verdicts.extend(veto_summary.verdicts)

        merged_red = merge_reduction_states(partial_reds)
        step_report = merge_accumulators(accumulators).apply_step() if accumulators else MicroBatchGradientAccumulator(ckpt.state, active_rule.hyperparams).apply_step()
        if verify_equivalence and clean_frames:
            rec_payload = verify_five_state_equivalence(clean_frames, ckpt.state, active_rule.hyperparams, self.envelope, max(1, chunk_size)).to_dict()
        else:
            rec_payload = {"all_equivalent": True, "residual_reconciliation": reconcile_convexity_residuals(ckpt.state, step_report.updated_state, all_verdicts).to_dict()}

        veto_totals = evaluate_batch_veto(transform_frames(clean_frames, scaler), self.envelope)
        response_payload: dict[str, Any] = {
            "recipe_version": active_rule.recipe_version,
            "accepted_frames": len(clean_frames),
            "padded_dropped": ingest_report.padded_dropped,
            "out_of_window_dropped": ingest_report.out_of_window_dropped,
            "duplicates_dropped": ingest_report.duplicates_dropped,
            "reduction_digest": merged_red.canonical_digest,
            "reduction": merged_red.to_dict(),
            "veto_summary": veto_totals.to_dict(),
            "step_report": step_report.to_dict(),
            "weights": step_report.updated_state.to_dict(),
            "reconciliation": rec_payload,
        }
        stored_frames = tuple(frame.to_dict() for frame in clean_frames)
        outcome = self.journal.commit_shard_update(
            commit_key, shard_id, expected_occ_version, step_report.updated_state,
            step_report.delta, merged_red.canonical_digest, len(clean_frames), response_payload,
            frames_payload=stored_frames, chunk_size=max(1, chunk_size),
            window_start_ms=window_start_ms, window_end_ms=window_end_ms,
        )
        return {**outcome.response_payload, "replayed": outcome.replayed}

    def _replay_generation(
        self,
        recipe_version: str,
        surviving_shards: Sequence[ShardContributionRecord],
    ) -> PullModelState:
        """Replay the surviving shard chain of one generation from its rollover baseline."""
        baseline = self.journal.get_generation_baseline(recipe_version).baseline_state
        rule = self.journal.get_rule(recipe_version)
        state = baseline
        for shard in surviving_shards:
            frames = parse_furnace_frames(shard.frames_payload, default_recipe=recipe_version)
            state, _ = self._step_clean_frames(
                frames, state, rule.hyperparams, shard.chunk_size,
            )
        return state

    def retract_shard(
        self,
        shard_id: str,
        reason: str = "late_furnace_retraction",
        expected_occ_version: int | None = None,
    ) -> dict[str, Any]:
        """Retract a furnace shard and restore the exact never-ingested weight baseline.

        Same-generation retraction replays every surviving shard from the generation baseline so the
        resulting weights are bit-identical to a history that never received the retracted shard.
        Cross-generation retraction only audits the old shard; current-generation weights stay untouched.
        The whole correction runs under the store exclusive lock so concurrent writers cannot observe
        the interim pending-repair state.
        """
        with self.journal.exclusive_lock():
            self.journal.check_occ_version(expected_occ_version)
            shard = self.journal.get_shard(shard_id)
            if shard is None:
                raise ShardNotFoundError(f"Unknown shard_id: {shard_id}")

            checkpoint = self.journal.get_checkpoint()

            if shard.status == "retracted":
                return {
                    "shard_id": shard.shard_id, "retracted": True, "already_retracted": True,
                    "occ_version": checkpoint.occ_version, "reason": shard.retracted_reason or reason,
                    "weights": checkpoint.state.to_dict(),
                    "cross_generation": shard.recipe_version != checkpoint.recipe_version,
                    "replayed": False,
                }

            cross_generation = shard.recipe_version != checkpoint.recipe_version
            replayed = False

            if cross_generation:
                # A reset/rollover isolated the new generation; retracting an old shard must not move new weights.
                self.journal.mark_shard_retracted(shard_id, reason)
                next_occ = self.journal.advance_checkpoint_version()
                rolled_state = self.journal.get_checkpoint().state
            elif not shard.frames_payload:
                # Legacy shard without replay frames: fall back to the additive-delta reversal.
                legacy = self.journal.retract_shard(shard_id, reason=reason)
                next_occ = legacy.occ_version
                rolled_state = legacy.rolled_back_state
            else:
                surviving = [s for s in self.journal.list_active_shards_for_recipe(shard.recipe_version) if s.shard_id != shard_id]
                rolled_state = self._replay_generation(shard.recipe_version, surviving)
                # Mark first (audit) then install the replayed checkpoint, both inside one lock-held sequence.
                self.journal.mark_shard_retracted(shard_id, reason)
                next_occ = self.journal.replace_checkpoint_state(rolled_state)
                replayed = True

            return {
                "shard_id": shard_id, "retracted": True, "already_retracted": False,
                "occ_version": next_occ, "reason": reason, "weights": rolled_state.to_dict(),
                "cross_generation": cross_generation, "replayed": replayed,
            }

    def journal_snapshot(self, limit: int = 50) -> dict[str, Any]:
        return self.journal.inspect_journal(limit=limit)

    def run_demo(self, boules: int = 48, chunk_size: int = 12) -> dict[str, Any]:
        frames = synthesize_furnace_stream(boules=boules, seed=1403, include_shoulder_tail=True, pad_every=12)
        return self.ingest_and_align(frames, "demo-commit-001", "shard-demo-001", self.journal.get_checkpoint().occ_version, chunk_size=chunk_size, verify_equivalence=True)

    def run_fault_replay(self) -> dict[str, Any]:
        base = synthesize_furnace_stream(boules=30, seed=2611, include_shoulder_tail=True, pad_every=10)
        faulty_osc = FurnaceFrame("CZ-04", "LN2604-FAULT", "body", 9001, 20_000_000, 1256.0, 36.0, 29.0, 12.1, 2.4, 3.8, 1.65, 0.2, 1.6)
        sentinel_f = FurnaceFrame("CZ-02", "LN2604-MASK", "shoulder", 9002, 10_000_000, 1255.0, 61.0, -9999.0, 13.0, 1.95, 4.0, 0.12, 0.35, 1.75)
        batch_a, batch_b = [*base[:20], faulty_osc, sentinel_f], base[20:]
        occ0 = self.journal.get_checkpoint().occ_version
        res_a = self.ingest_and_align(batch_a, "fault-replay-a", "shard-replay-a", occ0, chunk_size=8, verify_equivalence=True)
        rep_a = self.ingest_and_align(batch_a, "fault-replay-a", "shard-replay-a", occ0, chunk_size=8, verify_equivalence=False)
        res_b = self.ingest_and_align(batch_b, "fault-replay-b", "shard-replay-b", res_a["occ_version"], chunk_size=5, verify_equivalence=False)
        ret_b = self.retract_shard("shard-replay-b", reason="late_thermocouple_drift_retraction")
        roll = self.publish_rule("cz-ln-2026.05", l2_lambda=0.1, learning_rate=0.1, max_grad_norm=4.0, expected_occ_version=ret_b["occ_version"])
        return {
            "batch_a_occ": res_a["occ_version"], "batch_a_vetoed": res_a["veto_summary"]["vetoed_count"],
            "batch_a_shoulder_preserved": res_a["veto_summary"]["shoulder_preserved_count"],
            "batch_a_five_state_ok": res_a["reconciliation"]["all_equivalent"],
            "idempotent_replay_flag": rep_a["replayed"], "batch_b_occ": res_b["occ_version"],
            "retract_b_occ": ret_b["occ_version"],
            "weights_restored_after_retract": all(abs(x - y) <= 1e-12 for x, y in zip(res_a["weights"]["convexity_weights"], ret_b["weights"]["convexity_weights"])),
            "rollover_recipe": roll["recipe_version"], "rollover_occ": roll["occ_version"],
        }
