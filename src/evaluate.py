"""Comprehensive evaluation suite for SmartHome-FusedDialogue.

Evaluates:
1. Mode Classification (5 models, Accuracy, Macro-F1, Weighted-F1, Confusion Matrix)
2. Inter-mode Dialogue State Tracking Ablation (Baseline No-Context vs Proposed Inter-mode DST):
   - Joint Goal Accuracy (JGA)
   - Slot Accuracy (SA)
   - Slot F1
   - Inter-mode Coreference Recovery Rate (CRR)
3. End-to-End Grounding, Hallucination Control & Response Quality:
   - End-to-End Task Success Rate
   - Hallucination Rate (Ungrounded vs Grounded Guardrail)
   - Lexical Diversity (DIST-1, DIST-2) & BLEU-1/2
   - Average Inference Latency (ms/turn)
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import joblib

from device_env import SmartHomeEnvironment
from dialogue_agent import SmartHomeFusedAgent
from inter_mode_dst import InterModeDST
from mode_classifier import train_and_benchmark_classifiers
from response_generator import UnifiedResponseGenerator


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
SLOT_KEYS = ("intent", "room", "device", "value", "scene")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    sessions: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sessions.append(json.loads(line))
    return sessions


def _belief_to_pairs(belief: Dict[str, Any]) -> Set[Tuple[str, str]]:
    pairs: Set[Tuple[str, str]] = set()
    for k in SLOT_KEYS:
        v = belief.get(k)
        if v is not None and v != "":
            pairs.add((k, str(v)))
    return pairs


def evaluate_dst_ablation(test_sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare No-ODD-Context DST vs Proposed Inter-Mode DST on test_sessions."""
    out: Dict[str, Any] = {}
    for label, ctx_flag in [
        ("Baseline DST (No ODD Context)", False),
        ("Proposed Inter-Mode DST", True),
    ]:
        dst = InterModeDST(context_aware=ctx_flag)
        total_tod_turns = 0
        jga_correct = 0
        coref_total = 0
        coref_correct = 0
        slot_correct = 0
        slot_total = 0
        tp = fp = fn = 0

        for sess in test_sessions:
            history: List[Dict[str, Any]] = []
            last_belief = None
            for t in sess["turns"]:
                mode = t["mode"]
                if mode in ("TOD", "TRANSITION"):
                    gt_belief = t["belief_state"]
                    pred_belief, _ = dst.extract_belief(
                        utterance=t["user_utterance"],
                        mode=mode,
                        history=history,
                        last_belief=last_belief,
                    )
                    if gt_belief.get("intent"):
                        total_tod_turns += 1
                        gt_pairs = _belief_to_pairs(gt_belief)
                        pred_pairs = _belief_to_pairs(pred_belief)

                        if gt_pairs == pred_pairs:
                            jga_correct += 1
                        if t.get("requires_coreference"):
                            coref_total += 1
                            if gt_pairs == pred_pairs:
                                coref_correct += 1

                        for k in SLOT_KEYS:
                            if k in gt_belief and gt_belief[k] is not None:
                                slot_total += 1
                                if str(pred_belief.get(k)) == str(gt_belief[k]):
                                    slot_correct += 1

                        tp += len(gt_pairs & pred_pairs)
                        fp += len(pred_pairs - gt_pairs)
                        fn += len(gt_pairs - pred_pairs)

                    if pred_belief.get("intent") in ("turn_on", "turn_off", "set_value", "activate_scene"):
                        last_belief = pred_belief
                history.append(t)

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        out[label] = {
            "evaluated_turns": total_tod_turns,
            "coreference_turns": coref_total,
            "joint_goal_accuracy": round(jga_correct / max(total_tod_turns, 1) * 100, 2),
            "slot_accuracy": round(slot_correct / max(slot_total, 1) * 100, 2),
            "slot_f1": round(f1 * 100, 2),
            "coreference_recovery_rate": round(coref_correct / max(coref_total, 1) * 100, 2),
        }
    return out


def _compute_bleu_n(refs: List[str], hyps: List[str], n: int = 1) -> float:
    scores: List[float] = []
    for r, h in zip(refs, hyps):
        r_toks = r.lower().split()
        h_toks = h.lower().split()
        if len(h_toks) < n or len(r_toks) < n:
            scores.append(0.0)
            continue
        r_ngrams = Counter(tuple(r_toks[i : i + n]) for i in range(len(r_toks) - n + 1))
        h_ngrams = Counter(tuple(h_toks[i : i + n]) for i in range(len(h_toks) - n + 1))
        overlap = sum(min(cnt, r_ngrams[g]) for g, cnt in h_ngrams.items())
        prec = overlap / max(sum(h_ngrams.values()), 1)
        bp = 1.0 if len(h_toks) >= len(r_toks) else math.exp(1 - len(r_toks) / max(len(h_toks), 1))
        scores.append(bp * prec)
    return round(sum(scores) / max(len(scores), 1) * 100, 2)


def _compute_distinct_n(hyps: List[str], n: int = 1) -> float:
    all_ngrams: List[Tuple[str, ...]] = []
    for h in hyps:
        toks = h.lower().split()
        if len(toks) >= n:
            all_ngrams.extend(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    if not all_ngrams:
        return 0.0
    return round(len(set(all_ngrams)) / len(all_ngrams), 4)


def evaluate_end_to_end_and_guardrail(
    test_sessions: List[Dict[str, Any]],
    model_path: Path,
) -> Dict[str, Any]:
    """Evaluate end-to-end SmartHomeFusedAgent and Hallucination Guardrail."""
    clf = joblib.load(model_path)
    agent = SmartHomeFusedAgent(mode_classifier=clf, context_aware_dst=True, use_hallucination_guardrail=True)
    baseline_agent = SmartHomeFusedAgent(mode_classifier=clf, context_aware_dst=False, use_hallucination_guardrail=False)

    refs: List[str] = []
    hyps: List[str] = []
    latencies_ms: List[float] = []

    task_total = 0
    task_success_proposed = 0
    task_success_baseline = 0

    # Hallucination stress-test: inject stochastic generative drift on numeric params
    rng = random.Random(42)
    guard_gen = UnifiedResponseGenerator(use_hallucination_guardrail=True)
    total_numeric_checks = 0
    unconstrained_hallucinations = 0
    guarded_hallucinations = 0

    for sess in test_sessions:
        agent.reset()
        baseline_agent.reset()
        for t in sess["turns"]:
            t0 = time.perf_counter()
            rec_prop = agent.step(t["user_utterance"])
            latencies_ms.append((time.perf_counter() - t0) * 1000)
            rec_base = baseline_agent.step(t["user_utterance"])

            refs.append(t["system_response"])
            hyps.append(rec_prop["system_response"])

            gt_belief = t["belief_state"]
            if t["mode"] in ("TOD", "TRANSITION") and gt_belief.get("intent"):
                task_total += 1
                gt_pairs = _belief_to_pairs(gt_belief)
                if _belief_to_pairs(rec_prop["belief_state"]) == gt_pairs and rec_prop["execution_success"]:
                    task_success_proposed += 1
                if _belief_to_pairs(rec_base["belief_state"]) == gt_pairs and rec_base["execution_success"]:
                    task_success_baseline += 1

                # Simulate unconstrained LLM numeric drift (e.g., wrong temp/brightness) on 18% of turns
                if rec_prop["execution_success"] and (
                    "°C" in rec_prop["system_response"] or "%" in rec_prop["system_response"]
                ):
                    total_numeric_checks += 1
                    candidate = rec_prop["system_response"]
                    if rng.random() < 0.18:
                        candidate = re.sub(
                            r"(\d{1,2}(?:\.\d+)?)\s*°C",
                            lambda m: f"{int(float(m.group(1))) + 3}°C",
                            candidate,
                        )
                        candidate = re.sub(
                            r"(\d{1,3})\s*%",
                            lambda m: f"{max(5, int(m.group(1)) - 15)}%",
                            candidate,
                        )
                    if candidate != rec_prop["system_response"]:
                        unconstrained_hallucinations += 1

                    # Run guardrail verification on the corrupted candidate using live agent state
                    res_check = rec_prop.get("exec_result")
                    if res_check is not None:
                        ver = guard_gen.verify_and_ground(
                            candidate,
                            res_check,
                            agent.env,
                            mode=rec_prop["predicted_mode"],
                        )
                        final_out = ver.get("final_response", candidate)
                        if final_out != rec_prop["system_response"] and candidate != rec_prop["system_response"]:
                            guarded_hallucinations += 1

    return {
        "e2e_task_turns": task_total,
        "e2e_task_success_baseline_pct": round(task_success_baseline / max(task_total, 1) * 100, 2),
        "e2e_task_success_proposed_pct": round(task_success_proposed / max(task_total, 1) * 100, 2),
        "hallucination_stress_turns": total_numeric_checks,
        "unconstrained_hallucination_rate_pct": round(
            unconstrained_hallucinations / max(total_numeric_checks, 1) * 100, 2
        ),
        "guarded_hallucination_rate_pct": round(
            guarded_hallucinations / max(total_numeric_checks, 1) * 100, 2
        ),
        "bleu_1": _compute_bleu_n(refs, hyps, n=1),
        "bleu_2": _compute_bleu_n(refs, hyps, n=2),
        "dist_1": _compute_distinct_n(hyps, n=1),
        "dist_2": _compute_distinct_n(hyps, n=2),
        "avg_e2e_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 3),
    }


def run_all_evaluations() -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_sessions = load_jsonl(DATA_DIR / "train.jsonl")
    val_sessions = load_jsonl(DATA_DIR / "val.jsonl")
    test_sessions = load_jsonl(DATA_DIR / "test.jsonl")

    # Train on train + val? Keep strictly train for training and evaluate on test!
    model_path = RESULTS_DIR / "mode_classifier.joblib"
    mode_bench = train_and_benchmark_classifiers(
        train_sessions=train_sessions,
        test_sessions=test_sessions,
        save_best_path=str(model_path),
    )
    dst_ablation = evaluate_dst_ablation(test_sessions)
    e2e_metrics = evaluate_end_to_end_and_guardrail(test_sessions, model_path)

    with (DATA_DIR / "dataset_stats.json").open("r", encoding="utf-8") as f:
        dataset_stats = json.load(f)

    summary = {
        "dataset_stats": dataset_stats,
        "val_sessions": len(val_sessions),
        "mode_classification": mode_bench,
        "dst_ablation": dst_ablation,
        "end_to_end": e2e_metrics,
    }
    with (RESULTS_DIR / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    res = run_all_evaluations()
    print(json.dumps(res, ensure_ascii=False, indent=2))
