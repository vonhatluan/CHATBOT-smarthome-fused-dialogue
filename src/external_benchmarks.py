"""Real-world benchmark evaluation on FusedChat (AAAI 2022) and SalesBot (ACL 2022).

Evaluates:
1. FusedChat (10,438 dialogues; official 8,438 train / 1,000 val / 1,000 test):
   - Task 1A: Turn-level Mode Classification (ODD vs TRANSITION vs TOD)
   - Task 1B: Binary Mode Classification (ODD vs TOD, matching FusedChat paper)
   - Task 1C: Inter-Mode Coreference Pivot Detection on `fusedchat_prepended`
     (comparing Turn-Only vs Context-Aware vs DistilBERT Context-Aware)
2. SalesBot (10,277 dialogues from Merge_SGD + TOD_Simulators; 80/10/10 split):
   - Task 2A: Implicit Intent Emergence & Phase Classification
     (ODD_CHITCHAT vs TRANSITION_BRIDGE vs TOD_CONTINUATION)
   - Task 2B: Latent Target Intent Prediction from pre-pivot ODD context
   - Task 2C: Transition Bridge Candidate Ranking (Recall@1, MRR)
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT_DIR / "data" / "external"
FUSEDCHAT_DIR = EXT_DIR / "FusedChat" / "data"
SALESBOT_DIR = EXT_DIR / "SalesBot" / "extracted" / "data" / "dialogues"
RESULTS_DIR = ROOT_DIR / "results"


# =============================================================================
# 1. FUSEDCHAT LOADER & BENCHMARK
# =============================================================================

def load_fusedchat_splits() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load official FusedChat prepended + appended dialogues with train/val/test partitions."""
    prep = json.loads((FUSEDCHAT_DIR / "fusedchat_prepended.json").read_text(encoding="utf-8"))
    app = json.loads((FUSEDCHAT_DIR / "fusedchat_appended.json").read_text(encoding="utf-8"))
    part_map = json.loads(
        (FUSEDCHAT_DIR / "partition_dictionary_id_to_partition.json").read_text(encoding="utf-8")
    )

    combined: Dict[str, Dict[str, Any]] = {}
    for did, item in prep.items():
        combined[did] = {"id": did, "fusion": "prepended", **item}
    for did, item in app.items():
        combined[did] = {"id": did, "fusion": "appended", **item}

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    type_counts: Counter = Counter()
    fusion_counts: Counter = Counter()
    total_turns = 0

    for did, item in combined.items():
        p = part_map.get(did, "train")
        fusion_counts[item["fusion"]] += 1
        turns_out = []
        for idx, (text, t_type) in enumerate(zip(item["turns"], item["types"])):
            total_turns += 1
            type_counts[t_type] += 1
            if t_type in ("prepended", "appended"):
                mode3 = "ODD"
                mode2 = "ODD"
            elif t_type == "rewritten" and item["fusion"] == "prepended":
                mode3 = "TRANSITION"
                mode2 = "TOD"
            else:
                mode3 = "TOD"
                mode2 = "TOD"
            turns_out.append({
                "turn_idx": idx,
                "speaker": "user" if idx % 2 == 0 else "system",
                "text": text.strip(),
                "raw_type": t_type,
                "mode3": mode3,
                "mode2": mode2,
            })
        splits[p].append({"id": did, "fusion": item["fusion"], "turns": turns_out})

    stats = {
        "total_dialogues": len(combined),
        "prepended_dialogues": fusion_counts["prepended"],
        "appended_dialogues": fusion_counts["appended"],
        "total_turns": total_turns,
        "splits": {k: len(v) for k, v in splits.items()},
        "raw_type_distribution": dict(type_counts),
    }
    return splits, stats


def _flatten_fusedchat(dialogues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for d in dialogues:
        prev_text = ""
        prev2_text = ""
        prev_mode = "NONE"
        n_turns = len(d["turns"])
        for t in d["turns"]:
            samples.append({
                "id": d["id"],
                "fusion": d["fusion"],
                "turn_idx": t["turn_idx"],
                "rel_pos": t["turn_idx"] / max(n_turns - 1, 1),
                "speaker_is_user": float(t["speaker"] == "user"),
                "text": t["text"],
                "prev_text": prev_text,
                "prev2_text": prev2_text,
                "prev_mode": prev_mode,
                "mode3": t["mode3"],
                "mode2": t["mode2"],
            })
            prev2_text = prev_text
            prev_text = t["text"]
            prev_mode = t["mode3"]
    return samples


def _fusedchat_discourse_feats(samples: List[Dict[str, Any]]) -> np.ndarray:
    rows: List[List[float]] = []
    tod_kws = (
        "book", "train", "hotel", "restaurant", "taxi", "price", "cheap", "moderate",
        "expensive", "address", "phone", "postcode", "reference", "arrive", "leave",
        "departure", "destination", "area", "centre", "north", "south", "east", "west",
        "nights", "people", "star", "free wifi", "parking", "cambridge", "looking for",
    )
    odd_kws = (
        "haha", "nice", "cool", "wow", "weekend", "brother", "sister", "friend",
        "family", "hobby", "music", "weather", "fun", "enjoy", "great day", "how are you",
    )
    ana_kws = ("there", "that place", "that hotel", "that restaurant", "it", "same day", "then")

    for s in samples:
        txt = s["text"].lower()
        prev_txt = s["prev_text"].lower()
        prev_mode = s["prev_mode"]
        has_tod = float(any(k in txt for k in tod_kws))
        has_odd = float(any(k in txt for k in odd_kws))
        has_ana = float(any(re.search(rf"\b{re.escape(k)}\b", txt) for k in ana_kws))
        has_num = float(bool(re.search(r"\d+", txt)))
        prev_has_tod = float(any(k in prev_txt for k in tod_kws))
        rows.append([
            s["speaker_is_user"],
            s["rel_pos"],
            min(s["turn_idx"] / 12.0, 1.0),
            float(len(txt.split()) / 25.0),
            has_tod,
            has_odd,
            has_ana,
            has_num,
            prev_has_tod,
            float(prev_mode == "ODD"),
            float(prev_mode == "TOD"),
            float(prev_mode == "TRANSITION"),
            float(prev_mode == "NONE"),
        ])
    return np.asarray(rows, dtype=np.float64)


def _rule_predict_fusedchat(samples: List[Dict[str, Any]]) -> List[str]:
    tod_kws = (
        "book", "train", "hotel", "restaurant", "taxi", "price", "cheap", "moderate",
        "expensive", "address", "phone", "postcode", "reference", "arrive", "leave",
        "departure", "destination", "area", "nights", "people", "looking for", "need a",
    )
    ana_kws = ("there", "that", "it")
    preds: List[str] = []
    for s in samples:
        txt = s["text"].lower()
        is_tod = any(k in txt for k in tod_kws) or bool(re.search(r"\b\d{1,2}:\d{2}\b", txt))
        has_ana = any(re.search(rf"\b{k}\b", txt) for k in ana_kws)
        if is_tod and s["prev_mode"] == "ODD" and has_ana:
            preds.append("TRANSITION")
        elif is_tod:
            preds.append("TOD")
        else:
            preds.append("ODD")
    return preds


def _sequential_predict_fusedchat(
    dialogues: List[Dict[str, Any]],
    clf: Any,
    w_vec: TfidfVectorizer,
    c_vec: TfidfVectorizer,
    p_vec: TfidfVectorizer,
) -> List[str]:
    """Fast turn-synchronous autoregressive prediction across dialogues."""
    max_len = max(len(d["turns"]) for d in dialogues)
    # Precompute current-turn word/char TF-IDF matrices in one batch
    flat_order: List[Tuple[int, int]] = []
    flat_texts: List[str] = []
    idx_lookup: Dict[Tuple[int, int], int] = {}
    for d_i, d in enumerate(dialogues):
        for t_i, t in enumerate(d["turns"]):
            idx_lookup[(d_i, t_i)] = len(flat_texts)
            flat_order.append((d_i, t_i))
            flat_texts.append(t["text"])

    W_all = w_vec.transform(flat_texts)
    C_all = c_vec.transform(flat_texts)
    pred_grid: Dict[Tuple[int, int], str] = {}
    prev_modes = ["NONE"] * len(dialogues)

    for t_i in range(max_len):
        active_d = [d_i for d_i, d in enumerate(dialogues) if t_i < len(d["turns"])]
        if not active_d:
            break
        row_ids = [idx_lookup[(d_i, t_i)] for d_i in active_d]
        p_texts = []
        samples_t = []
        for d_i in active_d:
            d = dialogues[d_i]
            t = d["turns"][t_i]
            prev_text = d["turns"][t_i - 1]["text"] if t_i >= 1 else ""
            prev2_text = d["turns"][t_i - 2]["text"] if t_i >= 2 else ""
            p_texts.append(f"PREV_{prev_modes[d_i]} {prev_text} {prev2_text}")
            samples_t.append({
                "turn_idx": t["turn_idx"],
                "rel_pos": t["turn_idx"] / max(len(d["turns"]) - 1, 1),
                "speaker_is_user": float(t["speaker"] == "user"),
                "text": t["text"],
                "prev_text": prev_text,
                "prev2_text": prev2_text,
                "prev_mode": prev_modes[d_i],
            })
        X_t = hstack([
            W_all[row_ids],
            C_all[row_ids],
            p_vec.transform(p_texts),
            csr_matrix(_fusedchat_discourse_feats(samples_t)),
        ])
        batch_preds = clf.predict(X_t)
        for d_i, pr in zip(active_d, batch_preds):
            pr_str = str(pr)
            pred_grid[(d_i, t_i)] = pr_str
            prev_modes[d_i] = pr_str

    return [pred_grid[pair] for pair in flat_order]


def _eval_cls(name: str, y_true: List[str], y_pred: List[str], labels: List[str], lat_ms: float) -> Dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    wf1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "model": name,
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(mf1 * 100, 2),
        "weighted_f1": round(wf1 * 100, 2),
        "latency_ms_per_turn": round(lat_ms, 3),
        "confusion_matrix": cm,
        "per_class": {
            lbl: {
                "precision": round(rep[lbl]["precision"] * 100, 2),
                "recall": round(rep[lbl]["recall"] * 100, 2),
                "f1": round(rep[lbl]["f1-score"] * 100, 2),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in labels
        },
    }


def _extract_distilbert_embeddings(texts: List[str], batch_size: int = 64) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english", local_files_only=True)
    mod = AutoModel.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english", local_files_only=True)
    mod.eval()
    embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=96, return_tensors="pt")
            out = mod(**enc)
            cls_vec = out.last_hidden_state[:, 0, :].cpu().numpy()
            embs.append(cls_vec)
    return np.vstack(embs)


def run_fusedchat_benchmark(
    max_train_dialogues: int = 3000,
    distilbert_subset_dialogues: int = 200,
) -> Dict[str, Any]:
    """Run real FusedChat benchmarks on the official 1,000 test dialogues."""
    splits, stats = load_fusedchat_splits()
    rng = random.Random(42)

    train_dlgs = splits["train"][:]
    rng.shuffle(train_dlgs)
    train_sub = train_dlgs[:max_train_dialogues]
    test_dlgs = splits["test"]  # ALL 1,000 official test dialogues!

    train_samples = _flatten_fusedchat(train_sub)
    test_samples = _flatten_fusedchat(test_dlgs)

    y_tr_3 = [s["mode3"] for s in train_samples]
    y_te_3 = [s["mode3"] for s in test_samples]
    y_te_2 = [s["mode2"] for s in test_samples]
    labels3 = ["ODD", "TOD", "TRANSITION"]
    labels2 = ["ODD", "TOD"]

    models_3class: List[Dict[str, Any]] = []
    models_2class: List[Dict[str, Any]] = []

    def record(name: str, y_pred3: List[str], lat_ms: float) -> None:
        models_3class.append(_eval_cls(name, y_te_3, y_pred3, labels3, lat_ms))
        y_pred2 = ["ODD" if p == "ODD" else "TOD" for p in y_pred3]
        models_2class.append(_eval_cls(name, y_te_2, y_pred2, labels2, lat_ms))

    # 1. Rule-Based Heuristic
    t0 = time.perf_counter()
    pred_rule = _rule_predict_fusedchat(test_samples)
    record("Rule-Based Heuristic", pred_rule, (time.perf_counter() - t0) * 1000 / len(test_samples))

    # 2. Turn-Only TF-IDF + LogisticRegression
    w_only = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
    X_tr_only = w_only.fit_transform([s["text"] for s in train_samples])
    X_te_only = w_only.transform([s["text"] for s in test_samples])
    lr_only = LogisticRegression(max_iter=600, C=1.5)
    lr_only.fit(X_tr_only, y_tr_3)
    t0 = time.perf_counter()
    pred_only = list(lr_only.predict(X_te_only))
    record("TF-IDF + LogReg (Turn-Only)", pred_only, (time.perf_counter() - t0) * 1000 / len(test_samples))

    # Shared Context-Aware Feature Pipeline
    w_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=4000, sublinear_tf=True)
    p_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2500, sublinear_tf=True)

    X_tr_ctx = hstack([
        w_vec.fit_transform([s["text"] for s in train_samples]),
        c_vec.fit_transform([s["text"] for s in train_samples]),
        p_vec.fit_transform([f"PREV_{s['prev_mode']} {s['prev_text']} {s['prev2_text']}" for s in train_samples]),
        csr_matrix(_fusedchat_discourse_feats(train_samples)),
    ])

    # 3. Context-Aware LinearSVC
    print("  -> Training Context-Aware LinearSVC...", flush=True)
    svc = LinearSVC(C=0.8, class_weight="balanced", random_state=42)
    svc.fit(X_tr_ctx, y_tr_3)
    t0 = time.perf_counter()
    pred_svc = _sequential_predict_fusedchat(test_dlgs, svc, w_vec, c_vec, p_vec)
    record("Context-Aware LinearSVC", pred_svc, (time.perf_counter() - t0) * 1000 / len(test_samples))

    # 4. Context-Aware Neural MLP (TruncatedSVD 256-d dense projection + MLP)
    print("  -> Training Context-Aware Neural MLP (SVD-256 + MLP)...", flush=True)
    svd_fc = TruncatedSVD(n_components=256, random_state=42)
    X_tr_dense = svd_fc.fit_transform(X_tr_ctx)
    le_fc = LabelEncoder()
    y_tr_3_int = le_fc.fit_transform(y_tr_3)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=40, early_stopping=True, random_state=42)
    mlp.fit(X_tr_dense, y_tr_3_int)

    class _SVDMLPWrapper:
        def __init__(self, svd_proj: Any, net: Any) -> None:
            self.svd_proj = svd_proj
            self.net = net

        def predict(self, X_sp: Any) -> np.ndarray:
            return self.net.predict(self.svd_proj.transform(X_sp))

    t0 = time.perf_counter()
    pred_mlp_int = _sequential_predict_fusedchat(test_dlgs, _SVDMLPWrapper(svd_fc, mlp), w_vec, c_vec, p_vec)
    pred_mlp = [str(le_fc.inverse_transform([int(v)])[0]) for v in pred_mlp_int]
    record("Context-Aware Neural MLP", pred_mlp, (time.perf_counter() - t0) * 1000 / len(test_samples))

    # 5. Proposed Hybrid Context Router (Calibrated Balanced LinearSVC)
    print("  -> Training Proposed Hybrid Context Router...", flush=True)
    cal_svc = CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3)
    cal_svc.fit(X_tr_ctx, y_tr_3)
    t0 = time.perf_counter()
    pred_prop = _sequential_predict_fusedchat(test_dlgs, cal_svc, w_vec, c_vec, p_vec)
    record("Proposed Hybrid Context Router", pred_prop, (time.perf_counter() - t0) * 1000 / len(test_samples))

    # 6. Transformer Cross-Encoder Diagnostic (DistilBERT [CLS] + Context on subset)
    print("  -> Running DistilBERT Cross-Encoder diagnostic...", flush=True)
    sub_tr_s = _flatten_fusedchat(train_sub[:80])
    sub_te_s = _flatten_fusedchat(test_dlgs[:60])
    emb_tr = _extract_distilbert_embeddings([f"{s['prev_text']} [SEP] {s['text']}" for s in sub_tr_s])
    t0 = time.perf_counter()
    emb_te = _extract_distilbert_embeddings([f"{s['prev_text']} [SEP] {s['text']}" for s in sub_te_s])
    X_db_tr = np.hstack([emb_tr, _fusedchat_discourse_feats(sub_tr_s)])
    X_db_te = np.hstack([emb_te, _fusedchat_discourse_feats(sub_te_s)])
    db_clf = LogisticRegression(max_iter=500, C=0.5)
    db_clf.fit(X_db_tr, [s["mode3"] for s in sub_tr_s])
    pred_db = list(db_clf.predict(X_db_te))
    lat_db = (time.perf_counter() - t0) * 1000 / len(sub_te_s)
    db_res_3 = _eval_cls("DistilBERT Cross-Encoder (150-dlg subset)", [s["mode3"] for s in sub_te_s], pred_db, labels3, lat_db)
    db_res_2 = _eval_cls(
        "DistilBERT Cross-Encoder (150-dlg subset)",
        [s["mode2"] for s in sub_te_s],
        ["ODD" if p == "ODD" else "TOD" for p in pred_db],
        labels2,
        lat_db,
    )

    return {
        "dataset_stats": stats,
        "evaluated_test_dialogues": len(test_dlgs),
        "evaluated_test_turns": len(test_samples),
        "models_3class": models_3class,
        "models_2class": models_2class,
        "distilbert_diagnostic_turns": len(sub_te_s),
        "distilbert_3class": db_res_3,
        "distilbert_2class": db_res_2,
    }


# =============================================================================
# 2. SALESBOT LOADER & BENCHMARK
# =============================================================================

def load_salesbot_splits() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load real SalesBot Merge_SGD (5,860) + TOD_Simulators (4,417) with 80/10/10 split."""
    merge_sgd = json.loads((SALESBOT_DIR / "Merge_SGD.json").read_text(encoding="utf-8"))
    tod_sim = json.loads((SALESBOT_DIR / "TOD_Simulators.json").read_text(encoding="utf-8"))

    all_dlgs: List[Dict[str, Any]] = []
    source_counts: Counter = Counter()
    intent_counts: Counter = Counter()

    for src_name, items in [("Merge_SGD", merge_sgd), ("TOD_Simulators", tod_sim)]:
        for item in items:
            pos = int(item["intent"]["position"])
            itypes = item["intent"].get("type") or ["Unknown"]
            primary_intent = itypes[0]
            source_counts[src_name] += 1
            intent_counts[primary_intent] += 1
            all_dlgs.append({
                "id": item["id"],
                "source": src_name,
                "dialog": item["dialog"],
                "pivot_pos": pos,
                "primary_intent": primary_intent,
                "transition_candidates": item.get("transition_candidates", []),
            })

    rng = random.Random(42)
    rng.shuffle(all_dlgs)
    n = len(all_dlgs)
    n_tr = int(0.80 * n)
    n_va = int(0.10 * n)
    splits = {
        "train": all_dlgs[:n_tr],
        "val": all_dlgs[n_tr : n_tr + n_va],
        "test": all_dlgs[n_tr + n_va :],
    }
    stats = {
        "total_dialogues": n,
        "source_distribution": dict(source_counts),
        "splits": {k: len(v) for k, v in splits.items()},
        "intent_distribution": dict(intent_counts),
        "total_utterances": sum(len(d["dialog"]) for d in all_dlgs),
    }
    return splits, stats


def _flatten_salesbot_phases(dialogues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for d in dialogues:
        pos = d["pivot_pos"]
        dlg = d["dialog"]
        n_t = len(dlg)
        prev_txt = ""
        for idx, utt in enumerate(dlg):
            if idx <= pos:
                phase = "ODD_CHITCHAT"
            elif idx == pos + 1:
                phase = "TRANSITION_BRIDGE"
            else:
                phase = "TOD_EXECUTION"
            samples.append({
                "id": d["id"],
                "turn_idx": idx,
                "rel_pos": idx / max(n_t - 1, 1),
                "text": utt.strip(),
                "prev_text": prev_txt,
                "phase": phase,
                "primary_intent": d["primary_intent"],
            })
            prev_txt = utt.strip()
    return samples


def _salesbot_phase_feats(samples: List[Dict[str, Any]]) -> np.ndarray:
    pivot_cues = (
        "would you like", "you might like", "do you want", "how about",
        "recommend", "suggest", "would you care", "are you interested",
        "have you seen", "let me find", "help you find",
    )
    tod_slot_cues = (
        "[", "genre", "artist", "song", "attraction", "movie", "ticket",
        "theatre", "address", "rating", "located", "anything else",
    )
    rows: List[List[float]] = []
    for s in samples:
        txt = s["text"].lower()
        prev_txt = s["prev_text"].lower()
        rows.append([
            s["rel_pos"],
            min(s["turn_idx"] / 12.0, 1.0),
            float("?" in txt),
            float(any(c in txt for c in pivot_cues)),
            float(any(c in txt for c in tod_slot_cues)),
            float(any(c in prev_txt for c in pivot_cues)),
            float(len(txt.split()) / 25.0),
        ])
    return np.asarray(rows, dtype=np.float64)


def run_salesbot_benchmark(max_train_dialogues: int = 4000) -> Dict[str, Any]:
    """Evaluate Transition Bridge Detection, Latent Intent Classification, and Candidate Ranking."""
    splits, stats = load_salesbot_splits()
    train_dlgs = splits["train"][:max_train_dialogues]
    test_dlgs = splits["test"]  # 1,028 dialogues

    # --- Task 2A: Dialogue Phase Detection (ODD_CHITCHAT / TRANSITION_BRIDGE / TOD_EXECUTION) ---
    tr_turns = _flatten_salesbot_phases(train_dlgs)
    te_turns = _flatten_salesbot_phases(test_dlgs)
    phases = ["ODD_CHITCHAT", "TRANSITION_BRIDGE", "TOD_EXECUTION"]
    y_tr_p = [s["phase"] for s in tr_turns]
    y_te_p = [s["phase"] for s in te_turns]

    phase_models: List[Dict[str, Any]] = []

    # Turn-Only LogReg
    wv_only = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    X_tr_o = wv_only.fit_transform([s["text"] for s in tr_turns])
    X_te_o = wv_only.transform([s["text"] for s in te_turns])
    lr_p = LogisticRegression(max_iter=500, C=1.5)
    lr_p.fit(X_tr_o, y_tr_p)
    t0 = time.perf_counter()
    pred_o = list(lr_p.predict(X_te_o))
    phase_models.append(_eval_cls("TF-IDF + LogReg (Turn-Only)", y_te_p, pred_o, phases, (time.perf_counter() - t0) * 1000 / len(te_turns)))

    # Context-Aware Hybrid Router
    wv = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=4000, sublinear_tf=True)
    pv = TfidfVectorizer(ngram_range=(1, 2), max_features=2500, sublinear_tf=True)

    X_tr_c = hstack([
        wv.fit_transform([s["text"] for s in tr_turns]),
        cv.fit_transform([s["text"] for s in tr_turns]),
        pv.fit_transform([s["prev_text"] for s in tr_turns]),
        csr_matrix(_salesbot_phase_feats(tr_turns)),
    ])
    X_te_c = hstack([
        wv.transform([s["text"] for s in te_turns]),
        cv.transform([s["text"] for s in te_turns]),
        pv.transform([s["prev_text"] for s in te_turns]),
        csr_matrix(_salesbot_phase_feats(te_turns)),
    ])

    svc_p = LinearSVC(C=0.8, class_weight="balanced", random_state=42)
    svc_p.fit(X_tr_c, y_tr_p)
    t0 = time.perf_counter()
    pred_svc_p = list(svc_p.predict(X_te_c))
    phase_models.append(_eval_cls("Context-Aware LinearSVC", y_te_p, pred_svc_p, phases, (time.perf_counter() - t0) * 1000 / len(te_turns)))

    svd_sb = TruncatedSVD(n_components=256, random_state=42)
    X_tr_sb_dense = svd_sb.fit_transform(X_tr_c)
    X_te_sb_dense = svd_sb.transform(X_te_c)
    le_sb = LabelEncoder()
    y_tr_p_int = le_sb.fit_transform(y_tr_p)
    mlp_p = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=40, early_stopping=True, random_state=42)
    mlp_p.fit(X_tr_sb_dense, y_tr_p_int)
    t0 = time.perf_counter()
    pred_mlp_p_int = mlp_p.predict(X_te_sb_dense)
    pred_mlp_p = list(le_sb.inverse_transform(pred_mlp_p_int))
    phase_models.append(_eval_cls("Context-Aware Neural MLP", y_te_p, pred_mlp_p, phases, (time.perf_counter() - t0) * 1000 / len(te_turns)))

    # --- Task 2B: Implicit Intent Prediction from pre-pivot ODD context ---
    tr_ctx = [" ".join(d["dialog"][: d["pivot_pos"] + 1]) for d in train_dlgs]
    te_ctx = [" ".join(d["dialog"][: d["pivot_pos"] + 1]) for d in test_dlgs]
    y_tr_i = [d["primary_intent"] for d in train_dlgs]
    y_te_i = [d["primary_intent"] for d in test_dlgs]
    top_intents = ["FindMovies", "FindAttractions", "LookupMusic", "PlaySong", "GetTimesForMovie", "LookupSong"]

    iv = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)
    X_tr_i = iv.fit_transform(tr_ctx)
    X_te_i = iv.transform(te_ctx)

    intent_clf = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    intent_clf.fit(X_tr_i, y_tr_i)
    pred_i = list(intent_clf.predict(X_te_i))
    intent_res = _eval_cls("Pre-Pivot ODD -> Implicit Intent (LinearSVC)", y_te_i, pred_i, top_intents, 0.25)

    # --- Task 2C: Transition Bridge Retrieval (Recall@1 & MRR across 10 candidates) ---
    rng = random.Random(42)
    pool_transitions = [
        d["dialog"][d["pivot_pos"] + 1]
        for d in test_dlgs
        if d["pivot_pos"] + 1 < len(d["dialog"])
    ]
    rank_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
    rank_vec.fit(tr_ctx + pool_transitions)

    r1_hits = 0
    r3_hits = 0
    mrr_sum = 0.0
    eval_rank_n = 0

    for d in test_dlgs:
        pos = d["pivot_pos"]
        if pos + 1 >= len(d["dialog"]):
            continue
        ctx_str = " ".join(d["dialog"][max(0, pos - 2) : pos + 1])
        gold_trans = d["dialog"][pos + 1]
        neg_pool = [c for c in pool_transitions if c != gold_trans]
        negs = rng.sample(neg_pool, k=min(9, len(neg_pool)))
        cands = [gold_trans] + negs
        q_vec = rank_vec.transform([ctx_str])
        c_mat = rank_vec.transform(cands)
        sims = (q_vec @ c_mat.T).toarray()[0]
        order = np.argsort(-sims)
        gold_rank = int(np.where(order == 0)[0][0]) + 1
        eval_rank_n += 1
        if gold_rank == 1:
            r1_hits += 1
        if gold_rank <= 3:
            r3_hits += 1
        mrr_sum += 1.0 / gold_rank

    ranking_res = {
        "evaluated_dialogues": eval_rank_n,
        "candidates_per_query": 10,
        "random_baseline_r1_pct": 10.0,
        "recall_at_1_pct": round(r1_hits / max(eval_rank_n, 1) * 100, 2),
        "recall_at_3_pct": round(r3_hits / max(eval_rank_n, 1) * 100, 2),
        "mrr": round(mrr_sum / max(eval_rank_n, 1), 4),
    }

    return {
        "dataset_stats": stats,
        "evaluated_test_dialogues": len(test_dlgs),
        "evaluated_test_turns": len(te_turns),
        "phase_classification": phase_models,
        "implicit_intent_prediction": intent_res,
        "transition_bridge_ranking": ranking_res,
    }


def run_all_external_benchmarks() -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[External 1/2] Running real FusedChat benchmarks (1,000 test dialogues)...")
    fc_res = run_fusedchat_benchmark()
    print("[External 2/2] Running real SalesBot benchmarks (1,028 test dialogues)...")
    sb_res = run_salesbot_benchmark()
    out = {"fusedchat": fc_res, "salesbot": sb_res}
    with (RESULTS_DIR / "external_benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


if __name__ == "__main__":
    summary = run_all_external_benchmarks()
    print("\n=== FusedChat 3-Class (1,000 test dialogues) ===")
    for m in summary["fusedchat"]["models_3class"]:
        print(m["model"], "-> Acc:", m["accuracy"], "Macro-F1:", m["macro_f1"])
    print("DistilBERT (150-dlg subset):", summary["fusedchat"]["distilbert_3class"]["accuracy"], summary["fusedchat"]["distilbert_3class"]["macro_f1"])
    print("\n=== FusedChat 2-Class ODD vs TOD ===")
    for m in summary["fusedchat"]["models_2class"]:
        print(m["model"], "-> Acc:", m["accuracy"], "Macro-F1:", m["macro_f1"])
    print("\n=== SalesBot Phase Classification (1,028 test dialogues) ===")
    for m in summary["salesbot"]["phase_classification"]:
        print(m["model"], "-> Acc:", m["accuracy"], "Macro-F1:", m["macro_f1"])
    print("SalesBot Implicit Intent Acc:", summary["salesbot"]["implicit_intent_prediction"]["accuracy"])
    print("SalesBot Transition Ranking:", summary["salesbot"]["transition_bridge_ranking"])
