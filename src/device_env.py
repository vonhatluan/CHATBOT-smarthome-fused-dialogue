"""Virtual Smart Home environment and grounded state manager.

Models the rooms, devices, sensors, and predefined scenes matching the
"SmartHome - Nha cua Luan" HCI prototype (Mobile & Tablet).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


ROOM_LABELS_VI: Dict[str, str] = {
    "living_room": "Phòng khách",
    "bedroom": "Phòng ngủ",
    "kitchen": "Nhà bếp",
    "entry": "Cửa chính",
}

DEVICE_LABELS_VI: Dict[str, str] = {
    "light": "Đèn",
    "ac": "Điều hòa",
    "tv": "TV",
    "curtain": "Rèm cửa",
    "air_purifier": "Máy lọc không khí",
    "fan": "Quạt thông gió",
    "lock": "Khóa cửa",
    "camera": "Camera an ninh",
}

SCENE_LABELS_VI: Dict[str, str] = {
    "home": "Về nhà",
    "sleep": "Đi ngủ",
    "away": "Ra ngoài",
    "movie": "Xem phim",
    "wakeup": "Thức dậy",
}


def default_home_state() -> Dict[str, Any]:
    """Return a clean initial Smart Home state matching the Figma prototype."""
    return {
        "rooms": {
            "living_room": {
                "label": "Phòng khách",
                "temp_c": 28,
                "humidity_pct": 62,
                "air_quality": "Tốt",
                "devices": {
                    "light": {"on": True, "brightness": 60, "color_temp": "4000K"},
                    "ac": {"on": False, "temp": 26, "mode": "Tự động"},
                    "tv": {"on": False, "volume": 25, "channel": "Netflix"},
                    "curtain": {"open_pct": 80},
                },
            },
            "bedroom": {
                "label": "Phòng ngủ",
                "temp_c": 27,
                "humidity_pct": 58,
                "air_quality": "Tốt",
                "devices": {
                    "light": {"on": False, "brightness": 40, "color_temp": "3000K"},
                    "ac": {"on": False, "temp": 25, "mode": "Êm dịu"},
                    "air_purifier": {"on": True, "level": 2},
                },
            },
            "kitchen": {
                "label": "Nhà bếp",
                "temp_c": 29,
                "humidity_pct": 65,
                "air_quality": "Trung bình",
                "devices": {
                    "light": {"on": True, "brightness": 80, "color_temp": "5000K"},
                    "fan": {"on": False, "level": 1},
                },
            },
            "entry": {
                "label": "Cửa chính",
                "temp_c": 28,
                "humidity_pct": 60,
                "air_quality": "Tốt",
                "devices": {
                    "lock": {"locked": True},
                    "camera": {"on": True, "recording": True},
                },
            },
        },
        "security_status": "An toàn",
        "active_scene": None,
    }


@dataclass
class ExecutionResult:
    """Result of executing a grounded Smart Home belief state."""

    success: bool
    action_taken: str
    affected_room: Optional[str] = None
    affected_device: Optional[str] = None
    grounded_facts: Dict[str, Any] = field(default_factory=dict)
    error_reason: Optional[str] = None


class SmartHomeEnvironment:
    """Deterministic grounded state engine for Smart Home control and querying."""

    def __init__(self, initial_state: Optional[Dict[str, Any]] = None) -> None:
        self.state: Dict[str, Any] = (
            copy.deepcopy(initial_state) if initial_state else default_home_state()
        )

    def reset(self, initial_state: Optional[Dict[str, Any]] = None) -> None:
        self.state = copy.deepcopy(initial_state) if initial_state else default_home_state()

    def count_active_devices(self) -> int:
        count = 0
        for room_data in self.state["rooms"].values():
            for dev_name, dev_state in room_data["devices"].items():
                if dev_name == "curtain":
                    if dev_state.get("open_pct", 0) > 0:
                        count += 1
                elif dev_name == "lock":
                    if dev_state.get("locked", False):
                        count += 1
                elif dev_state.get("on", False):
                    count += 1
        return count

    def get_summary_metrics(self) -> Dict[str, Any]:
        living = self.state["rooms"]["living_room"]
        return {
            "security_status": self.state["security_status"],
            "active_devices": self.count_active_devices(),
            "avg_temp_c": round(
                sum(r["temp_c"] for r in self.state["rooms"].values())
                / len(self.state["rooms"]),
                1,
            ),
            "living_room_temp_c": living["temp_c"],
            "air_quality": living["air_quality"],
            "active_scene": self.state.get("active_scene"),
        }

    def find_device_room(self, device: str, preferred_room: Optional[str] = None) -> Optional[str]:
        if preferred_room and preferred_room in self.state["rooms"]:
            if device in self.state["rooms"][preferred_room]["devices"]:
                return preferred_room
        for room_key, room_data in self.state["rooms"].items():
            if device in room_data["devices"]:
                return room_key
        return None

    def get_current_device_value(self, room: str, device: str) -> Optional[int]:
        if room not in self.state["rooms"]:
            return None
        dev_state = self.state["rooms"][room]["devices"].get(device)
        if not dev_state:
            return None
        if device == "ac":
            return int(dev_state.get("temp", 26))
        if device == "light":
            return int(dev_state.get("brightness", 60))
        if device == "curtain":
            return int(dev_state.get("open_pct", 50))
        if device == "tv":
            return int(dev_state.get("volume", 25))
        if device in ("fan", "air_purifier"):
            return int(dev_state.get("level", 1))
        return None

    def execute_belief(self, belief: Dict[str, Any]) -> ExecutionResult:
        """Execute a structured belief dictionary against grounded home state."""
        intent = belief.get("intent")
        room = belief.get("room")
        device = belief.get("device")
        value = belief.get("value")
        scene = belief.get("scene")

        if intent == "activate_scene" and scene:
            return self._apply_scene(scene)

        if intent == "query_status":
            return self._query_status(room=room, device=device)

        if not device:
            return ExecutionResult(
                success=False,
                action_taken="clarify_device",
                error_reason="Chưa xác định được thiết bị cụ thể cần điều khiển.",
            )

        # Batch execution across all rooms when room == "all"
        if room == "all" and intent in ("turn_on", "turn_off"):
            affected_rooms: List[str] = []
            turn_on = intent == "turn_on"
            for r_key, r_data in self.state["rooms"].items():
                if device in r_data["devices"]:
                    self._turn_device(r_key, device, r_data["devices"][device], turn_on=turn_on, value=value)
                    affected_rooms.append(ROOM_LABELS_VI[r_key])
            if not affected_rooms:
                return ExecutionResult(
                    success=False,
                    action_taken="unsupported_device",
                    error_reason=f"Không tìm thấy thiết bị '{device}' trong nhà.",
                )
            return ExecutionResult(
                success=True,
                action_taken=intent,
                affected_room="all",
                affected_device=device,
                grounded_facts={
                    "room_vi": ", ".join(affected_rooms),
                    "device_vi": DEVICE_LABELS_VI.get(device, device),
                    "all_rooms": True,
                    "active_devices": self.count_active_devices(),
                },
            )

        target_room = self.find_device_room(device, preferred_room=room)
        if not target_room:
            return ExecutionResult(
                success=False,
                action_taken="unsupported_device",
                error_reason=f"Không tìm thấy thiết bị '{device}' trong hệ thống nhà thông minh.",
            )

        dev_state = self.state["rooms"][target_room]["devices"][device]

        if intent == "turn_on":
            return self._turn_device(target_room, device, dev_state, turn_on=True, value=value)
        if intent == "turn_off":
            return self._turn_device(target_room, device, dev_state, turn_on=False, value=value)
        if intent == "set_value":
            return self._set_device_value(target_room, device, dev_state, value=value)

        return ExecutionResult(
            success=False,
            action_taken="unknown_intent",
            error_reason="Chưa rõ hành động cần thực hiện với thiết bị.",
        )

    def _turn_device(
        self,
        room: str,
        device: str,
        dev_state: Dict[str, Any],
        turn_on: bool,
        value: Optional[Any],
    ) -> ExecutionResult:
        if device == "curtain":
            pct = int(value) if value is not None else (100 if turn_on else 0)
            pct = max(0, min(100, pct))
            dev_state["open_pct"] = pct
            return ExecutionResult(
                success=True,
                action_taken="open_curtain" if turn_on else "close_curtain",
                affected_room=room,
                affected_device=device,
                grounded_facts={
                    "room_vi": ROOM_LABELS_VI[room],
                    "device_vi": DEVICE_LABELS_VI[device],
                    "open_pct": pct,
                    "active_devices": self.count_active_devices(),
                },
            )

        if device == "lock":
            dev_state["locked"] = not turn_on
            self.state["security_status"] = "An toàn" if dev_state["locked"] else "Cửa đang mở"
            return ExecutionResult(
                success=True,
                action_taken="unlock_door" if turn_on else "lock_door",
                affected_room=room,
                affected_device=device,
                grounded_facts={
                    "room_vi": ROOM_LABELS_VI[room],
                    "device_vi": DEVICE_LABELS_VI[device],
                    "locked": dev_state["locked"],
                    "security_status": self.state["security_status"],
                },
            )

        dev_state["on"] = turn_on
        if turn_on and device == "ac" and value is not None:
            temp = max(16, min(30, int(value)))
            dev_state["temp"] = temp
        if turn_on and device == "light" and value is not None:
            dev_state["brightness"] = max(10, min(100, int(value)))
        if turn_on and device == "fan" and value is not None:
            dev_state["level"] = max(1, min(3, int(value)))

        return ExecutionResult(
            success=True,
            action_taken="turn_on" if turn_on else "turn_off",
            affected_room=room,
            affected_device=device,
            grounded_facts={
                "room_vi": ROOM_LABELS_VI[room],
                "device_vi": DEVICE_LABELS_VI[device],
                "state": copy.deepcopy(dev_state),
                "active_devices": self.count_active_devices(),
            },
        )

    def _set_device_value(
        self,
        room: str,
        device: str,
        dev_state: Dict[str, Any],
        value: Optional[Any],
    ) -> ExecutionResult:
        if value is None:
            return ExecutionResult(
                success=False,
                action_taken="missing_value",
                affected_room=room,
                affected_device=device,
                error_reason="Thiếu giá trị điều chỉnh cụ thể.",
            )

        if device == "ac":
            temp = max(16, min(30, int(value)))
            dev_state["on"] = True
            dev_state["temp"] = temp
        elif device == "light":
            brightness = max(10, min(100, int(value)))
            dev_state["on"] = True
            dev_state["brightness"] = brightness
        elif device == "curtain":
            pct = max(0, min(100, int(value)))
            dev_state["open_pct"] = pct
        elif device == "tv":
            vol = max(0, min(100, int(value)))
            dev_state["on"] = True
            dev_state["volume"] = vol
        elif device in ("fan", "air_purifier"):
            lvl = max(1, min(3, int(value)))
            dev_state["on"] = True
            dev_state["level"] = lvl

        return ExecutionResult(
            success=True,
            action_taken="set_value",
            affected_room=room,
            affected_device=device,
            grounded_facts={
                "room_vi": ROOM_LABELS_VI[room],
                "device_vi": DEVICE_LABELS_VI[device],
                "state": copy.deepcopy(dev_state),
                "active_devices": self.count_active_devices(),
            },
        )

    def _query_status(self, room: Optional[str], device: Optional[str]) -> ExecutionResult:
        if room and room in self.state["rooms"]:
            r_data = self.state["rooms"][room]
            if device and device in r_data["devices"]:
                return ExecutionResult(
                    success=True,
                    action_taken="query_device",
                    affected_room=room,
                    affected_device=device,
                    grounded_facts={
                        "room_vi": r_data["label"],
                        "device_vi": DEVICE_LABELS_VI[device],
                        "state": copy.deepcopy(r_data["devices"][device]),
                        "room_temp_c": r_data["temp_c"],
                        "humidity_pct": r_data["humidity_pct"],
                    },
                )
            return ExecutionResult(
                success=True,
                action_taken="query_room",
                affected_room=room,
                grounded_facts={
                    "room_vi": r_data["label"],
                    "temp_c": r_data["temp_c"],
                    "humidity_pct": r_data["humidity_pct"],
                    "air_quality": r_data["air_quality"],
                    "devices": copy.deepcopy(r_data["devices"]),
                },
            )

        summary = self.get_summary_metrics()
        return ExecutionResult(
            success=True,
            action_taken="query_home",
            grounded_facts=summary,
        )

    def _apply_scene(self, scene: str) -> ExecutionResult:
        rooms = self.state["rooms"]
        if scene == "sleep":
            rooms["living_room"]["devices"]["light"]["on"] = False
            rooms["living_room"]["devices"]["tv"]["on"] = False
            rooms["living_room"]["devices"]["curtain"]["open_pct"] = 0
            rooms["kitchen"]["devices"]["light"]["on"] = False
            rooms["bedroom"]["devices"]["light"] = {"on": True, "brightness": 15, "color_temp": "2700K"}
            rooms["bedroom"]["devices"]["ac"] = {"on": True, "temp": 26, "mode": "Ngủ đêm"}
            rooms["bedroom"]["devices"]["air_purifier"] = {"on": True, "level": 1}
            rooms["entry"]["devices"]["lock"]["locked"] = True
            self.state["security_status"] = "An toàn"
        elif scene == "movie":
            rooms["living_room"]["devices"]["light"] = {"on": True, "brightness": 20, "color_temp": "2700K"}
            rooms["living_room"]["devices"]["curtain"]["open_pct"] = 0
            rooms["living_room"]["devices"]["tv"] = {"on": True, "volume": 40, "channel": "Netflix"}
            rooms["living_room"]["devices"]["ac"] = {"on": True, "temp": 24, "mode": "Làm lạnh"}
        elif scene == "away":
            for r_key, r_data in rooms.items():
                for d_key, d_state in r_data["devices"].items():
                    if d_key == "camera":
                        d_state["on"] = True
                        d_state["recording"] = True
                    elif d_key == "lock":
                        d_state["locked"] = True
                    elif d_key == "curtain":
                        d_state["open_pct"] = 0
                    else:
                        d_state["on"] = False
            self.state["security_status"] = "An toàn (Chế độ vắng nhà)"
        elif scene == "home":
            rooms["entry"]["devices"]["lock"]["locked"] = True
            rooms["living_room"]["devices"]["light"] = {"on": True, "brightness": 70, "color_temp": "4000K"}
            rooms["living_room"]["devices"]["ac"] = {"on": True, "temp": 25, "mode": "Tự động"}
            rooms["living_room"]["devices"]["curtain"]["open_pct"] = 60
            self.state["security_status"] = "An toàn"
        elif scene == "wakeup":
            rooms["bedroom"]["devices"]["light"] = {"on": True, "brightness": 75, "color_temp": "5000K"}
            rooms["bedroom"]["devices"]["ac"]["on"] = False
            rooms["living_room"]["devices"]["curtain"]["open_pct"] = 100
            rooms["kitchen"]["devices"]["light"] = {"on": True, "brightness": 85, "color_temp": "5000K"}
        else:
            return ExecutionResult(
                success=False,
                action_taken="unknown_scene",
                error_reason=f"Kịch bản '{scene}' chưa được hỗ trợ.",
            )

        self.state["active_scene"] = scene
        return ExecutionResult(
            success=True,
            action_taken="activate_scene",
            grounded_facts={
                "scene": scene,
                "scene_vi": SCENE_LABELS_VI.get(scene, scene),
                "active_devices": self.count_active_devices(),
                "security_status": self.state["security_status"],
            },
        )

    def get_grounded_claims(self) -> List[str]:
        """Return grounded key facts for hallucination verification."""
        facts: List[str] = []
        for room_key, r_data in self.state["rooms"].items():
            facts.append(f"{r_data['label']}: {r_data['temp_c']}°C")
            for dev_key, d_state in r_data["devices"].items():
                if dev_key == "ac" and d_state.get("on"):
                    facts.append(f"Điều hòa {r_data['label']} {d_state['temp']}°C")
                elif dev_key == "light" and d_state.get("on"):
                    facts.append(f"Đèn {r_data['label']} {d_state['brightness']}%")
                elif dev_key == "curtain":
                    facts.append(f"Rèm {r_data['label']} {d_state['open_pct']}%")
        return facts
