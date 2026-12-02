"""End-to-end SmartHome-FusedDialogue Agent.

Pipeline:
1. Context Encoder & History Manager (with pending_offer & user_profile memory)
2. Mode Classifier (ODD / TOD / TRANSITION)
3. Inter-mode Dialogue State Tracker (Coreference, Ellipsis, Relative Delta, Batch)
4. Grounded Smart Home Environment Execution
5. Unified Response Generator (Rich Context-Aware ODD + Transition Bridge + Guardrail)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from device_env import SmartHomeEnvironment
from inter_mode_dst import InterModeDST
from mode_classifier import ContextAwareModeModel, RuleHeuristicModeClassifier
from response_generator import UnifiedResponseGenerator


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "results" / "mode_classifier.joblib"


class SmartHomeFusedAgent:
    """Unified TOD + ODD Smart Home Conversational Agent."""

    def __init__(
        self,
        mode_classifier: Optional[Any] = None,
        context_aware_dst: bool = True,
        use_hallucination_guardrail: bool = True,
    ) -> None:
        if mode_classifier is not None:
            self.mode_classifier = mode_classifier
        elif DEFAULT_MODEL_PATH.exists():
            self.mode_classifier = joblib.load(DEFAULT_MODEL_PATH)
        else:
            self.mode_classifier = RuleHeuristicModeClassifier()

        self.dst = InterModeDST(context_aware=context_aware_dst)
        self.generator = UnifiedResponseGenerator(
            use_hallucination_guardrail=use_hallucination_guardrail
        )
        self.env = SmartHomeEnvironment()
        self.history: List[Dict[str, Any]] = []
        self.last_belief: Optional[Dict[str, Any]] = None
        self.pending_offer: Optional[Dict[str, Any]] = None
        self.user_profile: Dict[str, str] = {}
        self.prev_mode: str = "NONE"

    def reset(self) -> None:
        self.env.reset()
        self.generator.reset()
        self.history.clear()
        self.last_belief = None
        self.pending_offer = None
        self.user_profile.clear()
        self.prev_mode = "NONE"

    def step(self, user_utterance: str) -> Dict[str, Any]:
        """Process one user turn and return response + diagnostic XAI trace."""
        prev_user = self.history[-1]["user_utterance"] if self.history else ""
        prev_sys = self.history[-1]["system_response"] if self.history else ""
        turn_idx = len(self.history)

        probs: Dict[str, float] = {}
        if isinstance(self.mode_classifier, ContextAwareModeModel):
            mode, probs = self.mode_classifier.predict_one(
                user_utterance=user_utterance,
                prev_user=prev_user,
                prev_sys=prev_sys,
                prev_mode=self.prev_mode,
                turn_idx=turn_idx,
            )
        else:
            mode = self.mode_classifier.predict([{
                "user_utterance": user_utterance,
                "prev_user": prev_user,
                "prev_sys": prev_sys,
                "prev_mode": self.prev_mode,
                "turn_idx": turn_idx,
            }])[0]

        # Override mode cleanly for hard-negative external narratives, pending offers,
        # or explicit batch/relative/English Smart Home commands
        if self._is_external_narrative_odd(user_utterance):
            mode = "ODD"
        elif self.pending_offer and self.dst.is_affirmation(user_utterance):
            mode = "TRANSITION"
        elif self.pending_offer and self.dst.is_rejection(user_utterance):
            mode = "ODD"
        elif mode == "ODD" and self._has_clear_tod_command(user_utterance):
            mode = "TOD"

        implicit_cue = self.dst.detect_implicit_cue(user_utterance)
        belief, dst_trace = self.dst.extract_belief(
            utterance=user_utterance,
            mode=mode,
            history=self.history,
            last_belief=self.last_belief,
            pending_offer=self.pending_offer,
            env=self.env,
        )

        exec_result = None
        if mode in ("TOD", "TRANSITION"):
            exec_result = self.env.execute_belief(belief)
            if belief.get("intent") in ("turn_on", "turn_off", "set_value", "activate_scene"):
                self.last_belief = belief
            self.pending_offer = None

        response, guard_info, next_offer = self.generator.generate(
            mode=mode,
            user_utterance=user_utterance,
            implicit_cue=implicit_cue,
            exec_result=exec_result,
            env=self.env,
            history=self.history,
            user_profile=self.user_profile,
            pending_offer=self.pending_offer,
        )
        if next_offer is not None:
            self.pending_offer = next_offer
        elif mode == "ODD" and self.dst.is_rejection(user_utterance):
            self.pending_offer = None

        record = {
            "turn_idx": turn_idx,
            "user_utterance": user_utterance,
            "predicted_mode": mode,
            "mode_probabilities": probs,
            "implicit_cue": implicit_cue,
            "belief_state": belief,
            "dst_trace": dst_trace,
            "execution_success": exec_result.success if exec_result else None,
            "exec_result": exec_result,
            "action_taken": exec_result.action_taken if exec_result else "chitchat",
            "guardrail": guard_info,
            "system_response": response,
        }
        self.history.append(record)
        self.prev_mode = mode
        return record

    @staticmethod
    def _is_external_narrative_odd(utterance: str) -> bool:
        u = utterance.lower()
        external_ctx = ("ngoài rạp", "ở rạp", "rạp chiếu phim", "hồi xưa", "đọc báo", "bạn mình", "nhà ngoại")
        if any(neg in u for neg in external_ctx):
            has_ctrl = any(v in u for v in ("bật ", "tắt ", "mở ", "chỉnh ", "kiểm tra ", "kích hoạt "))
            if not has_ctrl:
                return True
        return False

    @staticmethod
    def _has_clear_tod_command(utterance: str) -> bool:
        u = utterance.lower()
        # Avoid false triggers on hard negatives ("ngoài rạp", "hồi xưa", "đọc báo")
        if any(neg in u for neg in ("ngoài rạp", "ở rạp", "hồi xưa", "đọc báo", "bạn mình")):
            return False
        has_action = any(
            v in u
            for v in (
                "bật", "tắt", "mở", "đóng rèm", "khóa", "chỉnh", "giảm", "tăng",
                "hạ", "nâng", "kích hoạt", "kiểm tra", "turn on", "turn off",
            )
        )
        has_target = any(
            t in u
            for t in (
                "đèn", "điều hòa", "máy lạnh", "rèm", "tivi", "tv", "quạt",
                "máy lọc", "cửa", "kịch bản", "chế độ", "nhiệt độ", "light", "ac",
            )
        )
        return has_action and has_target
