"""Dialogue Mode Classification (ODD / TOD / TRANSITION) for SmartHome-FusedVN.

Compares multiple approaches:
1. RuleHeuristicBaseline (keyword-based)
2. TF-IDF + LogisticRegression (turn-only, no dialogue context)
3. TF-IDF + LinearSVC (context-aware)
4. TF-IDF + MLPClassifier (context-aware neural baseline)
5. Proposed Context-Aware Hybrid Router (word+char n-grams + discourse features)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC


MODES = ["ODD", "TOD", "TRANSITION"]

COMMAND_VERBS = (
    "bật", "mở", "tắt", "đóng", "chỉnh", "giảm", "hạ", "tăng", "nâng",
    "đặt", "set", "khóa", "kéo", "vén", "đẩy", "kích hoạt", "kiểm tra",
    "xem", "khởi động", "chuyển", "đổi",
)

ANAPHORA_MARKERS = (
    "cái đó", "nó", "thiết bị đó", "phòng đó", "chỗ đó", "chỗ vừa nói",
    "phòng vừa nhắc", "ở đó", "trong đó", "ở đây", "trong này",
    "kịch bản đó", "chế độ đó", "mức đó", "vừa bật", "lúc nãy",
    "giảm thêm", "tăng thêm", "hạ thêm", "nâng lên", "như bạn nói",
)

PROACTIVE_OFFER_MARKERS = (
    "bạn có muốn mình", "có muốn mình", "không ạ?", "không?",
)

POST_TASK_ODD_MARKERS = (
    "tốt quá", "yên tâm", "sáng sủa hẳn", "có bị lạnh", "hợp lý không",
    "ngủ ngon", "nghe nhạc gì", "dễ chịu hơn",
)


class RuleHeuristicModeClassifier:
    """Simple keyword heuristic baseline without statistical learning."""

    name = "Rule-Based Heuristic"

    def predict_sessions_sequential(self, sessions: List[Dict[str, Any]]) -> List[str]:
        preds: List[str] = []
        for sess in sessions:
            prev_mode = "NONE"
            for t in sess["turns"]:
                pred = self.predict([{"user_utterance": t["user_utterance"], "prev_mode": prev_mode}])[0]
                preds.append(pred)
                prev_mode = pred
        return preds

    def predict(self, samples: List[Dict[str, Any]]) -> List[str]:
        preds: List[str] = []
        for s in samples:
            utt = s["user_utterance"].lower()
            has_cmd = any(v in utt for v in COMMAND_VERBS) or "bao nhiêu độ" in utt or "thế nào" in utt
            has_ana = any(m in utt for m in ANAPHORA_MARKERS)
            prev_mode = s.get("prev_mode", "NONE")

            if has_cmd and (has_ana or prev_mode == "ODD"):
                preds.append("TRANSITION")
            elif has_cmd:
                preds.append("TOD")
            elif prev_mode == "TOD" and any(m in utt for m in POST_TASK_ODD_MARKERS):
                preds.append("TRANSITION")
            else:
                preds.append("ODD")
        return preds


def flatten_session_turns(sessions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert session list into turn-level feature dictionaries with dialogue context."""
    samples: List[Dict[str, Any]] = []
    for sess in sessions:
        prev_mode = "NONE"
        prev_user = ""
        prev_sys = ""
        for t in sess["turns"]:
            samples.append({
                "session_id": sess["session_id"],
                "fusion_type": sess["fusion_type"],
                "turn_idx": t["turn_idx"],
                "user_utterance": t["user_utterance"],
                "prev_user": prev_user,
                "prev_sys": prev_sys,
                "prev_mode": prev_mode,
                "mode": t["mode"],
            })
            prev_mode = t["mode"]
            prev_user = t["user_utterance"]
            prev_sys = t["system_response"]
    return samples


def _extract_discourse_features(samples: List[Dict[str, Any]]) -> np.ndarray:
    """Extract lightweight discourse & transition features from turn context."""
    rows: List[List[float]] = []
    for s in samples:
        utt = s["user_utterance"].lower()
        prev_sys = s.get("prev_sys", "").lower()
        prev_mode = s.get("prev_mode", "NONE")
        turn_idx = float(s.get("turn_idx", 0))

        has_cmd = float(any(re.search(rf"\b{re.escape(v)}\b", utt) for v in COMMAND_VERBS))
        has_ana = float(any(m in utt for m in ANAPHORA_MARKERS))
        has_num = float(bool(re.search(r"\d+", utt)))
        sys_offered = float(any(m in prev_sys for m in PROACTIVE_OFFER_MARKERS))
        post_task = float(any(m in utt for m in POST_TASK_ODD_MARKERS))
        prev_is_odd = float(prev_mode == "ODD")
        prev_is_tod = float(prev_mode == "TOD")
        prev_is_trans = float(prev_mode == "TRANSITION")
        prev_is_none = float(prev_mode == "NONE")
        is_question = float("?" in utt or "bao nhiêu" in utt or "chưa" in utt)

        rows.append([
            has_cmd,
            has_ana,
            has_num,
            sys_offered,
            post_task,
            prev_is_odd,
            prev_is_tod,
            prev_is_trans,
            prev_is_none,
            is_question,
            min(turn_idx / 5.0, 1.0),
        ])
    return np.asarray(rows, dtype=np.float64)


@dataclass
class ContextAwareModeModel:
    """Statistical/Neural Mode Classifier with optional dialogue history context."""

    name: str
    use_context: bool
    clf: Any
    word_vec: TfidfVectorizer
    char_vec: Optional[TfidfVectorizer] = None
    ctx_vec: Optional[TfidfVectorizer] = None

    def _transform(self, samples: List[Dict[str, Any]]) -> Any:
        texts = [s["user_utterance"] for s in samples]
        mats = [self.word_vec.transform(texts)]
        if self.char_vec is not None:
            mats.append(self.char_vec.transform(texts))
        if self.use_context:
            if self.ctx_vec is not None:
                ctx_texts = [
                    f"PREV_MODE_{s.get('prev_mode', 'NONE')} {s.get('prev_sys', '')}"
                    for s in samples
                ]
                mats.append(self.ctx_vec.transform(ctx_texts))
            disc = _extract_discourse_features(samples)
            mats.append(csr_matrix(disc))
        return hstack(mats)

    def predict_sessions_sequential(self, sessions: List[Dict[str, Any]]) -> List[str]:
        """Autoregressive inference without leaking ground-truth prev_mode."""
        preds: List[str] = []
        for sess in sessions:
            prev_mode = "NONE"
            prev_user = ""
            prev_sys = ""
            for t in sess["turns"]:
                sample = [{
                    "user_utterance": t["user_utterance"],
                    "prev_user": prev_user,
                    "prev_sys": prev_sys,
                    "prev_mode": prev_mode,
                    "turn_idx": t["turn_idx"],
                }]
                pred = str(self.clf.predict(self._transform(sample))[0])
                preds.append(pred)
                prev_mode = pred
                prev_user = t["user_utterance"]
                prev_sys = t["system_response"]
        return preds

    def predict(self, samples: List[Dict[str, Any]]) -> List[str]:
        X = self._transform(samples)
        return list(self.clf.predict(X))

    def predict_one(
        self,
        user_utterance: str,
        prev_user: str = "",
        prev_sys: str = "",
        prev_mode: str = "NONE",
        turn_idx: int = 0,
    ) -> Tuple[str, Dict[str, float]]:
        sample = [{
            "user_utterance": user_utterance,
            "prev_user": prev_user,
            "prev_sys": prev_sys,
            "prev_mode": prev_mode,
            "turn_idx": turn_idx,
        }]
        X = self._transform(sample)
        pred = str(self.clf.predict(X)[0])
        probs: Dict[str, float] = {}
        if hasattr(self.clf, "predict_proba"):
            p = self.clf.predict_proba(X)[0]
            probs = {str(lbl): round(float(val), 4) for lbl, val in zip(self.clf.classes_, p)}
        return pred, probs


def train_and_benchmark_classifiers(
    train_sessions: List[Dict[str, Any]],
    test_sessions: List[Dict[str, Any]],
    save_best_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Train all Mode Classifiers on train_sessions and evaluate on test_sessions."""
    train_samples = flatten_session_turns(train_sessions)
    test_samples = flatten_session_turns(test_sessions)

    y_train = [s["mode"] for s in train_samples]
    y_test = [s["mode"] for s in test_samples]
    train_texts = [s["user_utterance"] for s in train_samples]

    results: List[Dict[str, Any]] = []
    best_model = None
    best_f1 = -1.0

    # 1. Rule-based baseline (sequential)
    rule_clf = RuleHeuristicModeClassifier()
    t0 = time.perf_counter()
    y_pred_rule = rule_clf.predict_sessions_sequential(test_sessions)
    lat_rule = (time.perf_counter() - t0) * 1000 / len(test_samples)
    results.append(_eval_predictions(rule_clf.name, y_test, y_pred_rule, lat_rule))

    # 2. Turn-only TF-IDF + LogisticRegression
    w_vec_turn = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    X_tr_turn = w_vec_turn.fit_transform(train_texts)
    lr_turn = LogisticRegression(max_iter=1000, C=2.0)
    lr_turn.fit(X_tr_turn, y_train)
    m_turn = ContextAwareModeModel(
        name="TF-IDF + LogReg (No Context)",
        use_context=False,
        clf=lr_turn,
        word_vec=w_vec_turn,
    )
    t0 = time.perf_counter()
    y_pred_turn = m_turn.predict(test_samples)
    lat_turn = (time.perf_counter() - t0) * 1000 / len(test_samples)
    results.append(_eval_predictions(m_turn.name, y_test, y_pred_turn, lat_turn))

    # Shared context vectorizers for context-aware models
    w_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3500)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=4000)
    ctx_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1200)

    X_w = w_vec.fit_transform(train_texts)
    X_c = c_vec.fit_transform(train_texts)
    X_ctx = ctx_vec.fit_transform([
        f"PREV_MODE_{s.get('prev_mode', 'NONE')} {s.get('prev_sys', '')}"
        for s in train_samples
    ])
    X_disc = csr_matrix(_extract_discourse_features(train_samples))
    X_tr_full = hstack([X_w, X_c, X_ctx, X_disc])

    # 3. Context-aware TF-IDF + LinearSVC
    svc = LinearSVC(C=1.0, random_state=42)
    svc.fit(X_tr_full, y_train)
    m_svc = ContextAwareModeModel(
        name="Context-Aware LinearSVC",
        use_context=True,
        clf=svc,
        word_vec=w_vec,
        char_vec=c_vec,
        ctx_vec=ctx_vec,
    )
    t0 = time.perf_counter()
    y_pred_svc = m_svc.predict_sessions_sequential(test_sessions)
    lat_svc = (time.perf_counter() - t0) * 1000 / len(test_samples)
    res_svc = _eval_predictions(m_svc.name, y_test, y_pred_svc, lat_svc)
    results.append(res_svc)

    # 4. Context-aware Neural MLPClassifier
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
    mlp.fit(X_tr_full, y_train)
    m_mlp = ContextAwareModeModel(
        name="Context-Aware Neural MLP",
        use_context=True,
        clf=mlp,
        word_vec=w_vec,
        char_vec=c_vec,
        ctx_vec=ctx_vec,
    )
    t0 = time.perf_counter()
    y_pred_mlp = m_mlp.predict_sessions_sequential(test_sessions)
    lat_mlp = (time.perf_counter() - t0) * 1000 / len(test_samples)
    res_mlp = _eval_predictions(m_mlp.name, y_test, y_pred_mlp, lat_mlp)
    results.append(res_mlp)

    # 5. Proposed Calibrated Context-Aware Hybrid Router (Word+Char TF-IDF + Discourse)
    cal_svc = CalibratedClassifierCV(LinearSVC(C=1.2, random_state=42), cv=5)
    cal_svc.fit(X_tr_full, y_train)
    m_prop = ContextAwareModeModel(
        name="Proposed Hybrid Context Router",
        use_context=True,
        clf=cal_svc,
        word_vec=w_vec,
        char_vec=c_vec,
        ctx_vec=ctx_vec,
    )
    t0 = time.perf_counter()
    y_pred_prop = m_prop.predict_sessions_sequential(test_sessions)
    lat_prop = (time.perf_counter() - t0) * 1000 / len(test_samples)
    res_prop = _eval_predictions(m_prop.name, y_test, y_pred_prop, lat_prop)
    results.append(res_prop)

    for model_obj, res_obj in [(m_svc, res_svc), (m_mlp, res_mlp), (m_prop, res_prop)]:
        if res_obj["macro_f1"] >= best_f1:
            best_f1 = res_obj["macro_f1"]
            best_model = model_obj

    if save_best_path and best_model is not None:
        joblib.dump(m_prop, save_best_path)

    return {
        "models": results,
        "test_turn_count": len(test_samples),
        "labels": MODES,
        "best_confusion_matrix": res_prop["confusion_matrix"],
        "best_per_class": res_prop["per_class"],
    }


def _eval_predictions(
    name: str,
    y_true: List[str],
    y_pred: List[str],
    latency_ms: float,
) -> Dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=MODES, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, labels=MODES, average="weighted")
    cm = confusion_matrix(y_true, y_pred, labels=MODES).tolist()
    rep = classification_report(y_true, y_pred, labels=MODES, output_dict=True, zero_division=0)
    per_class = {
        m: {
            "precision": round(rep[m]["precision"] * 100, 2),
            "recall": round(rep[m]["recall"] * 100, 2),
            "f1": round(rep[m]["f1-score"] * 100, 2),
            "support": int(rep[m]["support"]),
        }
        for m in MODES
    }
    return {
        "model": name,
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "weighted_f1": round(weighted_f1 * 100, 2),
        "latency_ms_per_turn": round(latency_ms, 3),
        "confusion_matrix": cm,
        "per_class": per_class,
    }
