"""Inter-mode Dialogue State Tracker (DST) for Unified TOD + ODD.

Resolves:
1. Direct explicit slots (room, device, intent, value, scene) in Vietnamese & English.
2. Inter-mode Coreference (dong tham chieu): resolving pronouns like 'cai do',
   'no', 'phong do', 'o day', 'thiet bi luc nay' back to entities or implicit
   cues mentioned in preceding ODD turns.
3. Pending proactive offers (SalesBot-style): confirming ('u', 'ok', 'bat di')
   or rejecting ('thoi', 'khong') suggestions offered by the assistant.
4. Relative parameter updates ('tang them 2 do', 'giam 10%', 'mat hon chut')
   computed directly against live SmartHomeEnvironment state.
5. Batch all-room commands ('tat het den', 'bat tat ca den').
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


ROOM_PATTERNS: List[Tuple[str, Tuple[str, ...]]] = [
    ("living_room", ("phòng khách", "ban công", "living room")),
    ("bedroom", ("phòng ngủ", "giường ngủ", "bedroom")),
    ("kitchen", ("nhà bếp", "gian bếp", "trong bếp", "bếp", "kitchen")),
    ("entry", ("cửa chính", "cửa ra vào", "cổng", "trạng thái an ninh", "an ninh", "front door")),
]

DEVICE_PATTERNS: List[Tuple[str, Tuple[str, ...]]] = [
    ("air_purifier", ("máy lọc không khí", "máy lọc khí", "máy lọc", "air purifier")),
    ("fan", ("quạt thông gió", "quạt hút", "quạt bếp", "cái quạt", "quạt", "fan")),
    ("ac", ("điều hòa", "máy lạnh", "máy điều hòa", "thiết bị làm mát", "làm mát", "air conditioner", "ac")),
    ("light", ("bóng đèn", "đèn ngủ", "đèn bếp", "đèn phòng", "ánh sáng", "đèn", "light", "lights")),
    ("curtain", ("rèm cửa", "tấm rèm", "màn cửa", "rèm", "curtain", "blinds")),
    ("tv", ("tivi", "màn hình tv", "tv", "âm lượng", "television")),
    ("lock", ("khóa cửa", "cửa chính", "khóa", "door lock", "lock")),
]

SCENE_PATTERNS: List[Tuple[str, Tuple[str, ...]]] = [
    ("sleep", ("đi ngủ", "chế độ ngủ", "ngủ ngay", "sleep mode")),
    ("movie", ("xem phim", "cày phim", "movie mode")),
    ("away", ("ra ngoài", "vắng nhà", "đi công tác", "away mode")),
    ("home", ("về nhà", "home mode")),
    ("wakeup", ("thức dậy", "buổi sáng", "wake up")),
]

IMPLICIT_DEVICE_CUES: List[Tuple[str, Tuple[str, ...]]] = [
    ("ac", ("nóng", "oi bức", "hầm", "nực", "mồ hôi", "bí bách", "nhiệt độ", "tiết kiệm điện", "hạ nhiệt", "hot")),
    ("light", ("tối", "mỏi mắt", "đọc sách", "tài liệu", "ánh sáng", "dark")),
    ("curtain", ("trong xanh", "ban công", "gió mát", "đón nắng", "nắng dịu")),
    ("fan", ("mùi thức ăn", "khói dầu", "chiên xào", "nấu món", "cay mắt", "ám khói")),
    ("air_purifier", ("bụi mịn", "dị ứng", "hắt hơi", "ngột ngạt", "lọc khí")),
]

IMPLICIT_SCENE_CUES: List[Tuple[str, Tuple[str, ...]]] = [
    ("sleep", ("buồn ngủ", "đi ngủ", "lăn ra ngủ", "đặt lưng xuống giường", "sleepy")),
    ("movie", ("xem phim", "cày phim", "netflix", "watch a movie")),
    ("away", ("sân bay", "công tác", "ra ngoài", "đi vắng")),
]

AFFIRM_PATTERNS = (
    "ừ", "uh", "um", "có", "ok", "okay", "được", "đồng ý", "làm đi", "bật đi",
    "mở đi", "kích hoạt đi", "chốt", "triển", "nhất trí", "yes", "sure", "do it",
)
DENY_PATTERNS = ("không", "thôi", "khỏi", "đừng", "hủy", "no", "cancel", "never mind")


class InterModeDST:
    """Tracks Smart Home belief state across ODD, TRANSITION, and TOD turns."""

    def __init__(self, context_aware: bool = True) -> None:
        self.context_aware = context_aware

    @staticmethod
    def is_affirmation(utterance: str) -> bool:
        u = re.sub(r"[!.,?]+", "", utterance.lower().strip())
        if len(u.split()) > 6:
            return False
        return any(re.search(rf"(?:^|\s){re.escape(p)}(?:\s|$)", u) for p in AFFIRM_PATTERNS)

    @staticmethod
    def is_rejection(utterance: str) -> bool:
        u = re.sub(r"[!.,?]+", "", utterance.lower().strip())
        if len(u.split()) > 6:
            return False
        return any(re.search(rf"(?:^|\s){re.escape(p)}(?:\s|$)", u) for p in DENY_PATTERNS)

    def extract_belief(
        self,
        utterance: str,
        mode: str,
        history: List[Dict[str, Any]],
        last_belief: Optional[Dict[str, Any]] = None,
        pending_offer: Optional[Dict[str, Any]] = None,
        env: Optional[Any] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Extract current belief state and resolution trace metadata."""
        if mode == "ODD":
            return {}, {"resolved_from_odd": False, "coreference_links": []}

        utt = utterance.lower()
        trace: Dict[str, Any] = {
            "resolved_from_odd": False,
            "coreference_links": [],
        }

        # Check pending offer confirmation (e.g. "Ừ bật đi", "OK")
        if self.context_aware and pending_offer and self.is_affirmation(utt):
            accepted = dict(pending_offer)
            override_val = self._extract_numeric_value(utt)
            if override_val is not None:
                accepted["value"] = override_val
            trace["resolved_from_odd"] = True
            trace["coreference_links"].append("accepted_pending_offer")
            return accepted, trace

        intent = self._detect_intent(utt)
        room = self._match_first(utt, ROOM_PATTERNS)
        device = self._match_first(utt, DEVICE_PATTERNS)
        scene = self._match_first(utt, SCENE_PATTERNS)
        value = self._extract_numeric_value(utt)

        # Batch all-room detection ("tắt hết đèn", "bật tất cả đèn")
        if room is None and any(
            k in utt
            for k in (
                "tất cả", "toàn bộ", "cả nhà", "tắt hết", "bật hết",
                "mở hết", "đóng hết", "turn off all", "turn on all",
            )
        ):
            if device in ("light", "ac", "fan", "curtain"):
                room = "all"

        # Unit-aware device disambiguation
        if device is None and re.search(r"\d{1,2}\s*(?:độ|°c)", utt):
            device = "ac"
            trace["coreference_links"].append("device <- unit_constraint(ac)")

        is_whole_home_query = intent == "query_status" and any(
            k in utt for k in ("nhà mình", "toàn nhà", "mấy thiết bị", "bao nhiêu thiết bị", "đang bật", "home status")
        )

        # Explicit scene reference
        if scene is None and any(k in utt for k in ("kịch bản đó", "chế độ đó", "làm luôn", "chốt")):
            if self.context_aware:
                scene = self._recover_scene_from_history(history)
                if scene:
                    intent = "activate_scene"
                    trace["resolved_from_odd"] = True
                    trace["coreference_links"].append(f"scene <- history({scene})")

        if intent == "activate_scene" and scene:
            return (
                {"domain": "smarthome", "intent": "activate_scene", "scene": scene},
                trace,
            )

        # Context carry-over from prior TOD belief or proactive system offer
        if self.context_aware and history:
            prev_turn = history[-1]
            prev_sys = prev_turn.get("system_response", "").lower()

            if last_belief and last_belief.get("intent") in ("turn_on", "turn_off", "set_value"):
                if device is None and (
                    any(m in utt for m in ("nó", "cái đó", "thiết bị", "cái máy", "vừa bật", "lúc nãy", "it"))
                    or (intent == "set_value" and (value is not None or self._is_relative_delta(utt)))
                    or (room is not None and len(utt.split()) <= 6)
                ):
                    device = last_belief.get("device")
                    trace["coreference_links"].append(f"device <- last_belief({device})")
                if room is None and not is_whole_home_query and last_belief.get("room") and last_belief.get("room") != "all":
                    room = last_belief.get("room")
                    trace["coreference_links"].append(f"room <- last_belief({room})")
                if intent == "turn_off" and device is None:
                    device = last_belief.get("device")

            if any(m in utt for m in ("mức đó", "như bạn nói", "hạ nó", "giảm xuống")):
                if device is None:
                    device = self._match_first(prev_sys, DEVICE_PATTERNS)
                    if device:
                        trace["resolved_from_odd"] = True
                        trace["coreference_links"].append(f"device <- prev_sys({device})")
                if room is None and not is_whole_home_query:
                    room = self._match_first(prev_sys, ROOM_PATTERNS)
                    if room:
                        trace["resolved_from_odd"] = True
                        trace["coreference_links"].append(f"room <- prev_sys({room})")
                if value is None:
                    value = self._extract_numeric_value(prev_sys)
                    if value is not None:
                        trace["resolved_from_odd"] = True
                        trace["coreference_links"].append(f"value <- prev_sys({value})")

        # Inter-mode coreference resolution from earlier ODD turns
        if self.context_aware and history:
            if room is None and not is_whole_home_query:
                rec_room = self._recover_from_odd_history(history, ROOM_PATTERNS)
                if rec_room:
                    room = rec_room
                    trace["resolved_from_odd"] = True
                    trace["coreference_links"].append(f"room <- ODD_history({room})")

            if device is None and intent != "query_status":
                rec_dev = self._recover_from_odd_history(history, DEVICE_PATTERNS)
                if not rec_dev:
                    rec_dev = self._recover_from_odd_history(history, IMPLICIT_DEVICE_CUES)
                if rec_dev:
                    device = rec_dev
                    trace["resolved_from_odd"] = True
                    trace["coreference_links"].append(f"device <- ODD_implicit({device})")

            if intent == "activate_scene" and scene is None:
                rec_sc = self._recover_scene_from_history(history)
                if rec_sc:
                    scene = rec_sc
                    trace["resolved_from_odd"] = True
                    trace["coreference_links"].append(f"scene <- ODD_implicit({scene})")

        # Relative parameter calculation ("tăng thêm 2 độ", "giảm 10%", "mát hơn tí", "sáng hơn chút")
        if env is not None and device and self._is_relative_delta(utt):
            target_room = env.find_device_room(device, preferred_room=room)
            if target_room:
                cur_val = env.get_current_device_value(target_room, device)
                if cur_val is not None:
                    delta = self._extract_relative_delta(utt, device)
                    if delta != 0:
                        value = cur_val + delta
                        intent = "set_value"
                        trace["coreference_links"].append(f"relative_delta({cur_val} -> {value})")

        if device == "curtain" and value is None and "ra hết" in utt:
            value = 100

        if intent == "query_status":
            belief: Dict[str, Any] = {"domain": "smarthome", "intent": "query_status"}
            if room and not is_whole_home_query:
                belief["room"] = room
            if device and not ("an ninh" in utt or "nhiệt độ" in utt or "độ ẩm" in utt):
                belief["device"] = device
            return belief, trace

        if intent == "unknown" and last_belief and last_belief.get("intent") in ("turn_on", "turn_off", "set_value"):
            intent = last_belief["intent"]
            if device is None:
                device = last_belief.get("device")

        belief = {"domain": "smarthome", "intent": intent}
        if room:
            belief["room"] = room
        if device:
            belief["device"] = device
        if value is not None:
            belief["value"] = value
        if scene:
            belief["scene"] = scene

        return belief, trace

    def detect_implicit_cue(self, utterance: str) -> Dict[str, Optional[str]]:
        """Detect if an ODD utterance implies a Smart Home comfort/scene need."""
        utt = utterance.lower()
        scene = self._match_first(utt, IMPLICIT_SCENE_CUES)
        device = self._match_first(utt, IMPLICIT_DEVICE_CUES)
        room = self._match_first(utt, ROOM_PATTERNS)
        return {"scene": scene, "device": device, "room": room}

    def _detect_intent(self, utt: str) -> str:
        if any(k in utt for k in ("kịch bản", "chế độ xem phim", "chế độ ngủ", "chế độ ra ngoài", "chế độ về nhà", "scene")):
            return "activate_scene"
        if any(k in utt for k in ("kiểm tra", "bao nhiêu", "đã khóa chưa", "mấy thiết bị", "thế nào", "đang bật", "đang tắt", "ổn chưa", "status", "check")):
            return "query_status"
        if any(k in utt for k in ("chỉnh", "giảm", "hạ", "tăng", "nâng", "đổi sang", "đẩy", "set", "khép lại", "mát hơn", "sáng hơn", "tối hơn", "lạnh hơn", "ấm hơn")):
            if any(k in utt for k in ("bật", "mở", "khởi động", "turn on")):
                return "turn_on"
            return "set_value"
        if any(k in utt for k in ("tắt", "đóng rèm", "khóa cửa", "khóa", "turn off", "shut down", "lock")):
            if "rèm" in utt and re.search(r"\d+\s*%", utt):
                return "set_value"
            return "turn_off"
        if any(k in utt for k in ("bật", "mở", "kéo", "vén", "khởi động", "kích hoạt", "turn on", "open", "unlock")):
            return "turn_on"
        return "unknown"

    @staticmethod
    def _is_relative_delta(utt: str) -> bool:
        return any(
            k in utt
            for k in (
                "tăng thêm", "giảm thêm", "hạ thêm", "nâng thêm",
                "mát hơn", "lạnh hơn", "ấm hơn", "sáng hơn", "tối hơn",
                "thêm", "bớt",
            )
        ) or bool(re.search(r"(?:tăng|giảm|hạ|nâng)\s+\d+\s*(?:độ|%|mức)", utt))

    @staticmethod
    def _extract_relative_delta(utt: str, device: str) -> int:
        m = re.search(r"(tăng|nâng|giảm|hạ|bớt)(?:\s+thêm)?\s+(\d{1,2})", utt)
        if m:
            sign = 1 if m.group(1) in ("tăng", "nâng") else -1
            return sign * int(m.group(2))
        if any(k in utt for k in ("mát hơn", "lạnh hơn", "tối hơn")):
            return -2 if device == "ac" else -15
        if any(k in utt for k in ("ấm hơn", "sáng hơn")):
            return 2 if device == "ac" else 15
        return 0

    @staticmethod
    def _match_first(text: str, patterns: List[Tuple[str, Tuple[str, ...]]]) -> Optional[str]:
        for label, keywords in patterns:
            if any(kw in text for kw in keywords):
                return label
        return None

    @staticmethod
    def _extract_numeric_value(text: str) -> Optional[int]:
        if re.search(r"(?:tăng|nâng|giảm|hạ|bớt)\s+(?:thêm\s+)?\d+\s*(?:độ|%|mức)", text):
            return None
        for pat in (
            r"(\d{1,2})\s*(?:độ|°c)",
            r"(\d{1,3})\s*%",
            r"mức\s*(\d{1,2})",
            r"âm lượng\s*(?:lên|xuống|mức)?\s*(\d{1,3})",
            r"(?:xuống|lên|thành|sang|về|còn|tầm|to)\s*(\d{1,3})",
        ):
            pm = re.search(pat, text)
            if pm:
                return int(pm.group(1))
        return None

    def _recover_from_odd_history(
        self,
        history: List[Dict[str, Any]],
        patterns: List[Tuple[str, Tuple[str, ...]]],
    ) -> Optional[str]:
        for turn in reversed(history):
            u = turn.get("user_utterance", "").lower()
            matched = self._match_first(u, patterns)
            if matched:
                return matched
        return None

    def _recover_scene_from_history(self, history: List[Dict[str, Any]]) -> Optional[str]:
        for turn in reversed(history):
            for text in (
                turn.get("system_response", "").lower(),
                turn.get("user_utterance", "").lower(),
            ):
                sc = self._match_first(text, SCENE_PATTERNS) or self._match_first(text, IMPLICIT_SCENE_CUES)
                if sc:
                    return sc
        return None
