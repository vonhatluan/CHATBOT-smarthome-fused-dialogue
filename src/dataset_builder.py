"""Reproducible dataset builder for SmartHome-FusedVN.

Constructs a multi-turn Unified TOD + ODD dialogue dataset in Vietnamese
inspired by FusedChat (AAAI 2022) and SalesBot 2.0 (EMNLP 2023), tailored to
the Smart Home domain ("SmartHome - Nha cua Luan").

Includes compositional paraphrase generation and held-out phrasing templates
for validation/test splits to evaluate genuine generalization without trivial
memorization.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


POLITE_ENDINGS = ["", " ạ", " nhé", " nha", " giùm mình", " giúp mình", " đi bạn", " với"]
GREETINGS = ["Chào bạn,", "Ê trợ lý ơi,", "Này bạn,", "Trợ lý ơi,", "Chào buổi tối,", "Hôm nay"]
DEVICE_SYNONYMS = {
    "ac": ["điều hòa", "máy lạnh", "máy điều hòa"],
    "light": ["đèn", "bóng đèn", "đèn chiếu sáng"],
    "curtain": ["rèm cửa", "rèm", "màn cửa"],
    "tv": ["TV", "tivi", "màn hình TV"],
    "fan": ["quạt thông gió", "quạt hút", "quạt bếp"],
    "air_purifier": ["máy lọc không khí", "máy lọc khí"],
    "lock": ["khóa cửa", "cửa chính"],
}


def _make_turn(
    turn_idx: int,
    user_utt: str,
    mode: str,
    intent: str,
    slots: Dict[str, Any],
    belief_state: Dict[str, Any],
    sys_resp: str,
    requires_coreference: bool = False,
    coreference_source_turn: Optional[int] = None,
    implicit_cue: bool = False,
    grounding_fact: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "turn_idx": turn_idx,
        "user_utterance": user_utt,
        "mode": mode,
        "intent": intent,
        "slots": slots,
        "belief_state": belief_state,
        "requires_coreference": requires_coreference,
        "coreference_source_turn": coreference_source_turn,
        "implicit_cue": implicit_cue,
        "grounding_fact": grounding_fact,
        "system_response": sys_resp,
    }


def _build_odd_prepend_session(
    rng: random.Random, idx: int, unseen_style: bool = False
) -> Dict[str, Any]:
    """FusedChat-style: ODD chit-chat precedes TOD with inter-mode coreference."""
    scenario_idx = rng.randint(0, 4)
    ending = rng.choice(POLITE_ENDINGS)

    if scenario_idx == 0:
        room, room_vi, dev = "living_room", "phòng khách", "ac"
        temp1 = rng.choice([22, 23, 24, 25])
        temp2 = rng.choice([21, 22, 26])
        if unseen_style:
            u1 = rng.choice([
                f"Trưa nay kẹt xe ngoài đường nóng bức kinh khủng, về tới {room_vi} vẫn chưa hạ nhiệt.",
                f"Mới đi bộ ngoài nắng về tới {room_vi} mà người đổ mồ hôi quá trời.",
            ])
            u3 = rng.choice([
                f"Khởi động cái máy lạnh trong chỗ vừa nói mức {temp1} độ giúp anh{ending}.",
                f"Mở nó ở {room_vi} lên tầm {temp1} độ đi cho dịu{ending}.",
            ])
            u4 = f"Thôi hạ thêm về {temp2} độ chút nữa nhé."
        else:
            u1 = rng.choice([
                f"Hôm nay ngoài đường nắng gắt quá, bước vào {room_vi} mà vẫn thấy hầm.",
                f"Trời dạo này oi bức thật sự, nãy ngồi ở {room_vi} mà nóng nực ghê.",
                f"Đi làm về mệt rã rời, ở {room_vi} giờ cảm giác hơi bí bách.",
            ])
            u3 = rng.choice([
                f"Bật giùm cái đó ở trong này lên {temp1} độ cho dễ chịu{ending}.",
                f"Mở nó lên chỉnh {temp1} độ giúp mình{ending}.",
                f"Bật thiết bị làm mát ở đó mức {temp1} độ nhé.",
            ])
            u4 = rng.choice([
                f"Chỉnh lại thành {temp2} độ giùm mình nhé.",
                f"Đổi sang {temp2} độ cho hợp lý hơn đi.",
            ])
        s1 = "Thời tiết oi bức đi ngoài đường mệt lắm, bạn nhớ uống nước mát nghỉ ngơi nhé!"
        u2 = rng.choice([
            "Ừ, vừa uống cốc nước mát xong mà không khí vẫn hơi ngột.",
            "Đúng rồi đó, chắc tại trưa nay nắng chiếu cả buổi.",
        ])
        s2 = "Trưa nắng tường nhà giữ nhiệt khá lâu đấy bạn."
        b3 = {"domain": "smarthome", "intent": "turn_on", "room": room, "device": dev, "value": temp1}
        b4 = {"domain": "smarthome", "intent": "set_value", "room": room, "device": dev, "value": temp2}
        s3 = f"Đã bật điều hòa Phòng khách ở mức {temp1}°C, chế độ Tự động ạ."
        s4 = f"Đã điều chỉnh điều hòa Phòng khách sang {temp2}°C rồi ạ."
        fact = f"Điều hòa Phòng khách: Bật, {temp2}°C"
        intent4, val4 = "set_value", temp2

    elif scenario_idx == 1:
        room, room_vi, dev = "bedroom", "phòng ngủ", "light"
        br1 = rng.choice([65, 70, 75, 80])
        br2 = rng.choice([35, 40, 45])
        u1 = (
            f"Tối nay định chui vào {room_vi} đọc nốt cuốn tiểu thuyết cho thư giãn."
            if not unseen_style
            else f"Cuối ngày rồi, mình muốn vào {room_vi} xem lại vài tài liệu nhẹ nhàng."
        )
        s1 = "Đọc sách buổi tối giúp thư giãn đầu óc rất tốt đó bạn!"
        u2 = "Mà mắt dạo này hơi yếu, nhìn chỗ tối rất dễ bị mỏi mắt."
        s2 = "Bạn nên bật ánh sáng vừa phải khoảng 3000K để bảo vệ mắt nhé."
        u3 = (
            f"Vậy bật cái đó trong phòng vừa nhắc sáng {br1}% giúp mình{ending}."
            if not unseen_style
            else f"Thế mở ánh sáng trong đó lên tầm {br1}% cho rõ chữ nha."
        )
        b3 = {"domain": "smarthome", "intent": "turn_on", "room": room, "device": dev, "value": br1}
        s3 = f"Đã bật đèn Phòng ngủ ở độ sáng {br1}% ạ."
        u4 = f"Hơi chói một chút, giảm xuống {br2}% thôi nhé."
        b4 = {"domain": "smarthome", "intent": "set_value", "room": room, "device": dev, "value": br2}
        s4 = f"Đã giảm độ sáng đèn Phòng ngủ xuống còn {br2}% ạ."
        fact = f"Đèn Phòng ngủ: Bật, {br2}%"
        intent4, val4 = "set_value", br2

    elif scenario_idx == 2:
        room, room_vi, dev = "living_room", "phòng khách", "curtain"
        pct1 = rng.choice([90, 100])
        pct2 = rng.choice([40, 50, 60])
        u1 = f"Sáng nay thời tiết đẹp ghê, nhìn từ {room_vi} ra ngoài trời trong xanh lắm."
        s1 = "Sáng sớm có nắng dịu và gió mát rất tốt cho tinh thần luôn!"
        u2 = "Mình thích mở không gian cho ánh nắng tự nhiên tràn vào nhà."
        s2 = "Đón sáng tự nhiên còn giúp tiết kiệm điện chiếu sáng nữa đó bạn."
        u3 = (
            f"Kéo nó ở phòng vừa nói mở {pct1}% ra cho thoáng{ending}."
            if not unseen_style
            else f"Vén hết tấm rèm ở đó lên {pct1}% giùm mình nha."
        )
        b3 = {"domain": "smarthome", "intent": "turn_on", "room": room, "device": dev, "value": pct1}
        s3 = f"Đã mở Rèm cửa Phòng khách lên {pct1}% ạ."
        u4 = f"Nắng bắt đầu gắt rồi, kéo khép lại còn {pct2}% nhé."
        b4 = {"domain": "smarthome", "intent": "set_value", "room": room, "device": dev, "value": pct2}
        s4 = f"Đã điều chỉnh Rèm cửa Phòng khách về mức mở {pct2}% ạ."
        fact = f"Rèm cửa Phòng khách: Mở {pct2}%"
        intent4, val4 = "set_value", pct2

    elif scenario_idx == 3:
        room, room_vi, dev = "kitchen", "nhà bếp", "fan"
        lvl = rng.choice([2, 3])
        u1 = f"Hôm nay mình vào {room_vi} trổ tài nấu món chiên xào đãi cả nhà."
        s1 = "Nghe hấp dẫn quá! Nấu món chiên xào thường dễ ám khói dầu lắm đó."
        u2 = "Đúng thật, mùi hành tỏi phi thơm lừng mà hơi nồng cả gian phòng."
        s2 = "Bạn nhớ giữ không gian thông thoáng kẻo cay mắt nhé."
        u3 = f"Bật cái quạt trong đó lên mức {lvl} giúp mình cho bay mùi nhanh{ending}."
        b3 = {"domain": "smarthome", "intent": "turn_on", "room": room, "device": dev, "value": lvl}
        s3 = f"Đã bật Quạt thông gió Nhà bếp ở mức {lvl} ạ."
        u4 = "Nấu xong xuôi hết rồi, tắt thiết bị đó đi nhé."
        b4 = {"domain": "smarthome", "intent": "turn_off", "room": room, "device": dev, "value": None}
        s4 = "Đã tắt Quạt thông gió Nhà bếp rồi ạ."
        fact = "Quạt thông gió Nhà bếp: Tắt"
        intent4, val4 = "turn_off", None

    else:
        room, room_vi, dev = "bedroom", "phòng ngủ", "air_purifier"
        lvl = rng.choice([2, 3])
        u1 = f"Mấy hôm nay bụi mịn nhiều quá, nằm trong {room_vi} mà mũi cứ bị dị ứng hoài."
        s1 = "Thời tiết giao mùa dễ kích ứng mũi lắm, bạn nhớ giữ không khí sạch nha."
        u2 = "Ừ, cảm giác không khí hơi bí với bụi."
        s2 = "Bạn nên lọc khí mạnh hơn một chút trước giờ nghỉ ngơi."
        u3 = f"Đẩy cái máy lọc ở phòng vừa nhắc lên mức {lvl} giùm mình nhé."
        b3 = {"domain": "smarthome", "intent": "set_value", "room": room, "device": dev, "value": lvl}
        s3 = f"Đã điều chỉnh Máy lọc không khí Phòng ngủ lên mức {lvl} ạ."
        u4 = "Kiểm tra giùm mình nhiệt độ và độ ẩm phòng đó bây giờ thế nào rồi?"
        b4 = {"domain": "smarthome", "intent": "query_status", "room": room, "device": None, "value": None}
        s4 = "Hiện tại Phòng ngủ đang ở mức 27°C, độ ẩm 58%, chất lượng không khí Tốt ạ."
        fact = "Phòng ngủ: 27°C, 58%"
        intent4, val4 = "query_status", None

    turns = [
        _make_turn(0, u1, "ODD", "chitchat_comfort", {}, {}, s1, implicit_cue=True),
        _make_turn(1, u2, "ODD", "chitchat_followup", {}, {}, s2),
        _make_turn(
            2, u3, "TRANSITION", b3["intent"],
            {"room": room, "device": dev, "value": b3.get("value")},
            b3, s3, requires_coreference=True, coreference_source_turn=0,
            grounding_fact=fact,
        ),
        _make_turn(
            3, u4, "TOD", intent4,
            {"room": room, "device": b4.get("device"), "value": val4},
            b4, s4, requires_coreference=True, coreference_source_turn=2,
            grounding_fact=fact,
        ),
    ]
    return {"session_id": f"sess_{idx:04d}", "fusion_type": "odd_prepend", "turns": turns}


def _build_proactive_pivot_session(
    rng: random.Random, idx: int, unseen_style: bool = False
) -> Dict[str, Any]:
    """SalesBot-style: ODD reveals implicit need -> System Transition Bridge -> TOD."""
    case = rng.randint(0, 3)
    if case == 0:
        u1 = (
            "Hôm nay đi làm tăng ca tới tối mịt mới về, mệt chỉ muốn lăn ra ngủ ngay."
            if not unseen_style
            else "Cả ngày chạy deadline oải quá chừng, giờ chỉ mong được đặt lưng xuống giường ngủ."
        )
        s1 = "Thương bạn quá! Bạn có muốn mình kích hoạt luôn kịch bản 'Đi ngủ' để tắt đèn phòng khách, bật điều hòa phòng ngủ 26°C và khóa cửa cho bạn nghỉ ngơi không?"
        u2 = rng.choice(["Ồ tiện quá, bật luôn kịch bản đó giùm mình đi!", "Ừ kích hoạt chế độ ngủ giúp mình ngay nhé."])
        b2 = {"domain": "smarthome", "intent": "activate_scene", "scene": "sleep"}
        s2 = "Đã kích hoạt kịch bản 'Đi ngủ': bật điều hòa Phòng ngủ 26°C, đèn ngủ 15% và khóa Cửa chính an toàn ạ."
        fact = "Kịch bản Đi ngủ: An toàn"
        u3 = "Cảm ơn nhiều nhé, có bạn hỗ trợ thấy đỡ mệt hẳn."
        m3, it3, sl3, b3 = "ODD", "chitchat_gratitude", {}, {}
        s3 = "Chúc bạn ngủ thật ngon và phục hồi năng lượng nhé!"
    elif case == 1:
        u1 = (
            "Cuối tuần chẳng đi đâu, tính rủ mấy đứa bạn qua phòng khách cày bộ phim mới trên Netflix."
            if not unseen_style
            else "Tối thứ bảy rảnh rỗi, đang chuẩn bị tụ tập ở phòng khách xem phim hành động."
        )
        s1 = "Nghe vui quá! Bạn có muốn mình bật kịch bản 'Xem phim' (giảm đèn 20%, đóng rèm, bật TV và điều hòa 24°C) không ạ?"
        u2 = rng.choice(["Hay đó, bật giúp mình kịch bản xem phim luôn đi!", "Chốt luôn, chuyển sang chế độ đó giúp anh nha."])
        b2 = {"domain": "smarthome", "intent": "activate_scene", "scene": "movie"}
        s2 = "Đã kích hoạt kịch bản 'Xem phim': giảm đèn Phòng khách còn 20%, đóng rèm, bật TV và điều hòa 24°C ạ."
        fact = "Kịch bản Xem phim: Phòng khách TV bật"
        vol = rng.choice([45, 50, 55, 60])
        u3 = f"Tăng âm lượng TV lên mức {vol} giúp mình cho nghe đã hơn đi."
        m3, it3 = "TOD", "set_value"
        sl3 = {"room": "living_room", "device": "tv", "value": vol}
        b3 = {"domain": "smarthome", "intent": "set_value", "room": "living_room", "device": "tv", "value": vol}
        s3 = f"Đã tăng âm lượng TV Phòng khách lên mức {vol} ạ."
    elif case == 2:
        u1 = "Chuẩn bị ra sân bay đi công tác 3 ngày, cứ lo ở nhà không biết đã khóa cửa tắt đèn hết chưa."
        s1 = "Bạn có muốn mình kích hoạt kịch bản 'Ra ngoài' để tắt hết đèn/điều hòa, khóa cửa chính và bật camera giám sát không ạ?"
        u2 = rng.choice(["May quá, kích hoạt chế độ ra ngoài giúp mình ngay đi!", "Làm giúp mình kịch bản đó luôn cho yên tâm."])
        b2 = {"domain": "smarthome", "intent": "activate_scene", "scene": "away"}
        s2 = "Đã kích hoạt kịch bản 'Ra ngoài': toàn bộ đèn/điều hòa đã tắt, Cửa chính đã khóa và Camera đang ghi hình ạ."
        fact = "Kịch bản Ra ngoài: An toàn"
        u3 = "Kiểm tra lại trạng thái an ninh hiện tại ổn chưa bạn?"
        m3, it3 = "TOD", "query_status"
        sl3 = {"room": "entry"}
        b3 = {"domain": "smarthome", "intent": "query_status", "room": "entry", "device": None}
        s3 = "Hiện tại nhà đang ở trạng thái An toàn (Chế độ vắng nhà), cửa chính đã khóa ạ."
    else:
        br = rng.choice([40, 45, 50])
        u1 = "Ngồi làm việc lâu ở phòng khách thấy ánh đèn hơi gắt làm mắt mình mỏi quá."
        s1 = "Hiện đèn Phòng khách đang bật 60%. Bạn có muốn mình hạ dịu xuống tầm 45% cho đỡ mỏi mắt không?"
        u2 = f"Ừ giảm nó xuống {br}% giúp mình thử xem."
        b2 = {"domain": "smarthome", "intent": "set_value", "room": "living_room", "device": "light", "value": br}
        s2 = f"Đã điều chỉnh đèn Phòng khách xuống độ sáng {br}% ạ."
        fact = f"Đèn Phòng khách: {br}%"
        u3 = "Dễ chịu hơn hẳn rồi, cảm ơn bạn nha!"
        m3, it3, sl3, b3 = "ODD", "chitchat_gratitude", {}, {}
        s3 = "Rất vui được hỗ trợ bạn! Cần điều chỉnh gì thêm cứ gọi mình nhé."

    turns = [
        _make_turn(0, u1, "ODD", "chitchat_implicit_need", {}, {}, s1, implicit_cue=True),
        _make_turn(
            1, u2, "TRANSITION", b2["intent"],
            {k: v for k, v in b2.items() if k not in ("domain", "intent")},
            b2, s2, requires_coreference=True, coreference_source_turn=0,
            grounding_fact=fact,
        ),
        _make_turn(
            2, u3, m3, it3, sl3, b3, s3,
            requires_coreference=(m3 == "TOD"), coreference_source_turn=(1 if m3 == "TOD" else None),
            grounding_fact=fact if m3 == "TOD" else None,
        ),
    ]
    return {"session_id": f"sess_{idx:04d}", "fusion_type": "proactive_pivot", "turns": turns}


def _build_odd_append_session(
    rng: random.Random, idx: int, unseen_style: bool = False
) -> Dict[str, Any]:
    """FusedChat-style: TOD completes first, then transitions to natural ODD chat."""
    temp = rng.choice([24, 25, 26])
    br = rng.choice([75, 80, 85, 90])
    if rng.random() < 0.5:
        u1 = f"Bật điều hòa phòng ngủ ở mức {temp} độ giúp mình nhé."
        b1 = {"domain": "smarthome", "intent": "turn_on", "room": "bedroom", "device": "ac", "value": temp}
        s1 = f"Đã bật điều hòa Phòng ngủ ở mức {temp}°C ạ."
        u2 = "Xem giúp cửa chính đã khóa chưa bạn?"
        b2 = {"domain": "smarthome", "intent": "query_status", "room": "entry", "device": "lock"}
        s2 = "Khóa cửa ở Cửa chính hiện đang khóa, trạng thái nhà An toàn ạ."
        u3 = (
            "Tốt quá, mà để nhiệt độ như vậy ngủ qua đêm có bị lạnh về sáng không?"
            if not unseen_style
            else "Yên tâm hẳn, theo bạn tầm nhiệt độ đó nằm tới sáng có hợp lý không?"
        )
        s3 = f"Mức {temp}°C kèm chế độ Êm dịu rất ổn định và ít gây lạnh buốt gần sáng bạn nhé!"
        u4 = "Ừ nghe hợp lý đó, chúc ngủ ngon nha."
        s4 = "Chúc bạn ngủ ngon!"
        fact = f"Điều hòa Phòng ngủ: Bật, {temp}°C"
    else:
        u1 = f"Mở đèn phòng khách sáng {br}% giùm anh."
        b1 = {"domain": "smarthome", "intent": "turn_on", "room": "living_room", "device": "light", "value": br}
        s1 = f"Đã bật đèn Phòng khách ở độ sáng {br}% ạ."
        u2 = "Kéo rèm phòng khách ra hết luôn nha."
        b2 = {"domain": "smarthome", "intent": "turn_on", "room": "living_room", "device": "curtain", "value": 100}
        s2 = "Đã mở Rèm cửa Phòng khách lên 100% ạ."
        u3 = "Sáng sủa hẳn lên! Sáng nay thấy có hứng làm việc ghê, bạn hay nghe nhạc gì lúc làm việc?"
        s3 = "Mình thấy nhạc Lo-fi không lời hoặc tiếng mưa nhẹ giúp tập trung rất tốt đó ạ!"
        u4 = "Ý hay đấy, để mình thử mở nghe xem."
        s4 = "Chúc bạn làm việc thật hiệu quả nhé!"
        fact = f"Đèn Phòng khách: Bật, {br}%"

    turns = [
        _make_turn(0, u1, "TOD", b1["intent"], {k: v for k, v in b1.items() if k not in ("domain", "intent")}, b1, s1, grounding_fact=fact),
        _make_turn(1, u2, "TOD", b2["intent"], {k: v for k, v in b2.items() if k not in ("domain", "intent")}, b2, s2, grounding_fact=fact),
        _make_turn(2, u3, "TRANSITION", "chitchat_post_task", {}, {}, s3),
        _make_turn(3, u4, "ODD", "chitchat_closing", {}, {}, s4),
    ]
    return {"session_id": f"sess_{idx:04d}", "fusion_type": "odd_append", "turns": turns}


def _build_interleaved_session(
    rng: random.Random, idx: int, unseen_style: bool = False
) -> Dict[str, Any]:
    """Multi-mode interleaved session: ODD -> TRANSITION -> TOD -> ODD -> TRANSITION."""
    t_init = rng.choice([22, 23, 24])
    t_eco = rng.choice([26, 27])
    greet = rng.choice(GREETINGS)
    u0 = (
        f"{greet} hôm nay ở nhà tổng vệ sinh phòng khách xong mệt bở hơi tai luôn."
        if not unseen_style
        else f"{greet} vừa lau dọn lại toàn bộ phòng khách xong xuôi mà oải hết người."
    )
    u1 = rng.choice([
        f"Mệt mà nóng nực quá, bật máy lạnh trong phòng đó lên {t_init} độ giùm mình.",
        f"Vã mồ hôi rồi, mở điều hòa ở đây mức {t_init} độ đi bạn.",
    ])
    u2 = "Kiểm tra giùm nhà mình đang có bao nhiêu thiết bị đang bật vậy?"
    u3 = f"Mà dạo này tiền điện tăng, nghe nói để điều hòa khoảng {t_eco} độ là tiết kiệm nhất đúng không?"
    u4 = (
        f"Vậy nâng cái máy vừa bật lên mức {t_eco} độ đó luôn đi cho đỡ tốn điện."
        if not unseen_style
        else f"Hợp lý đó, chỉnh lại thiết bị lúc nãy lên {t_eco} độ như bạn nói nha."
    )

    turns = [
        _make_turn(0, u0, "ODD", "chitchat_greeting", {}, {}, "Chào bạn! Tổng vệ sinh mệt nhưng nhìn nhà sạch sẽ thích lắm ha!", implicit_cue=True),
        _make_turn(
            1, u1, "TRANSITION", "turn_on",
            {"room": "living_room", "device": "ac", "value": t_init},
            {"domain": "smarthome", "intent": "turn_on", "room": "living_room", "device": "ac", "value": t_init},
            f"Đã bật điều hòa Phòng khách ở mức {t_init}°C để bạn giải nhiệt ạ.",
            requires_coreference=True, coreference_source_turn=0,
            grounding_fact=f"Điều hòa Phòng khách: Bật, {t_init}°C",
        ),
        _make_turn(
            2, u2, "TOD", "query_status", {},
            {"domain": "smarthome", "intent": "query_status"},
            "Hiện tại ngôi nhà đang ở trạng thái An toàn, có 7 thiết bị đang bật, nhiệt độ trung bình 27.5°C ạ.",
            grounding_fact="Trạng thái nhà: An toàn",
        ),
        _make_turn(0 + 3, u3, "ODD", "chitchat_energy_advice", {}, {}, f"Đúng rồi bạn! Mức {t_eco}°C vừa mát dịu vừa tiết kiệm điện tối ưu đó ạ.", implicit_cue=True),
        _make_turn(
            4, u4, "TRANSITION", "set_value",
            {"room": "living_room", "device": "ac", "value": t_eco},
            {"domain": "smarthome", "intent": "set_value", "room": "living_room", "device": "ac", "value": t_eco},
            f"Đã điều chỉnh điều hòa Phòng khách lên {t_eco}°C ạ.",
            requires_coreference=True, coreference_source_turn=1,
            grounding_fact=f"Điều hòa Phòng khách: {t_eco}°C",
        ),
    ]
    return {"session_id": f"sess_{idx:04d}", "fusion_type": "interleaved", "turns": turns}


def _build_pure_tod_session(
    rng: random.Random, idx: int, unseen_style: bool = False
) -> Dict[str, Any]:
    """Multi-turn TOD including slot clarification, explicit commands, and queries."""
    room_choice = rng.choice([("kitchen", "nhà bếp"), ("bedroom", "phòng ngủ"), ("living_room", "phòng khách")])
    temp = rng.choice([23, 24, 25, 26])
    vol = rng.choice([20, 30, 35, 45])
    pct = rng.choice([20, 30, 50, 80])
    ending = rng.choice(POLITE_ENDINGS)

    variant = rng.randint(0, 2)
    if variant == 0:
        turns = [
            _make_turn(0, f"Tắt đèn giúp mình với{ending}.", "TOD", "turn_off", {"device": "light"}, {"domain": "smarthome", "intent": "turn_off", "device": "light"}, "Bạn muốn tắt đèn ở Phòng khách, Phòng ngủ hay Nhà bếp ạ?"),
            _make_turn(1, f"Ở {room_choice[1]} nha.", "TOD", "turn_off", {"room": room_choice[0], "device": "light"}, {"domain": "smarthome", "intent": "turn_off", "room": room_choice[0], "device": "light"}, f"Đã tắt đèn {room_choice[1].title()} rồi ạ.", requires_coreference=True, coreference_source_turn=0),
            _make_turn(2, f"Bật TV phòng khách lên âm lượng {vol}.", "TOD", "turn_on", {"room": "living_room", "device": "tv", "value": vol}, {"domain": "smarthome", "intent": "turn_on", "room": "living_room", "device": "tv", "value": vol}, f"Đã bật TV Phòng khách ở mức âm lượng {vol} ạ."),
        ]
    elif variant == 1:
        turns = [
            _make_turn(0, f"Chỉnh điều hòa phòng ngủ xuống {temp} độ{ending}.", "TOD", "set_value", {"room": "bedroom", "device": "ac", "value": temp}, {"domain": "smarthome", "intent": "set_value", "room": "bedroom", "device": "ac", "value": temp}, f"Đã điều chỉnh điều hòa Phòng ngủ xuống {temp}°C ạ."),
            _make_turn(1, f"Đóng rèm phòng khách lại còn {pct}%.", "TOD", "set_value", {"room": "living_room", "device": "curtain", "value": pct}, {"domain": "smarthome", "intent": "set_value", "room": "living_room", "device": "curtain", "value": pct}, f"Đã chỉnh Rèm cửa Phòng khách về mức mở {pct}% ạ."),
            _make_turn(2, "Khóa cửa chính lại giùm mình.", "TOD", "turn_off", {"room": "entry", "device": "lock"}, {"domain": "smarthome", "intent": "turn_off", "room": "entry", "device": "lock"}, "Đã khóa Cửa chính. Trạng thái nhà: An toàn ạ."),
        ]
    else:
        sc = rng.choice([("home", "Về nhà"), ("wakeup", "Thức dậy")])
        turns = [
            _make_turn(0, f"Kích hoạt kịch bản {sc[1]} đi bạn.", "TOD", "activate_scene", {"scene": sc[0]}, {"domain": "smarthome", "intent": "activate_scene", "scene": sc[0]}, f"Đã kích hoạt kịch bản '{sc[1]}' ạ."),
            _make_turn(1, f"Nhiệt độ {room_choice[1]} hiện tại bao nhiêu độ?", "TOD", "query_status", {"room": room_choice[0]}, {"domain": "smarthome", "intent": "query_status", "room": room_choice[0]}, f"Nhiệt độ {room_choice[1]} hiện tại ổn định, trạng thái nhà An toàn ạ."),
        ]
    return {"session_id": f"sess_{idx:04d}", "fusion_type": "pure_tod", "turns": turns}


def _build_pure_odd_session(
    rng: random.Random, idx: int, unseen_style: bool = False
) -> Dict[str, Any]:
    """Pure ODD including hard-negative turns mentioning devices without control intent."""
    convos = [
        [
            ("Chào trợ lý, hôm nay bạn thấy thế nào?", "Chào bạn! Mình luôn sẵn sàng trò chuyện và hỗ trợ bạn đây."),
            ("Hôm qua mình đi xem phim ở rạp mà điều hòa ngoài rạp lạnh cóng luôn ấy.", "Rạp chiếu phim thường để nhiệt độ thấp lắm, lần sau bạn nhớ mang áo khoác mỏng nha!"),
            ("Công nhận, về phòng ngủ nằm đọc sách vẫn thích hơn nhiều.", "Ở nhà luôn là thoải mái nhất rồi bạn ạ!"),
        ],
        [
            ("Nãy đọc báo thấy giá điện mùa nắng nóng tăng cao ghê bạn nhỉ?", "Mùa nắng nóng nhu cầu làm mát tăng nên hóa đơn dễ cao hơn bình thường đó bạn."),
            ("Hồi xưa nhà ngoại mình toàn xài cái quạt cũ kêu to mà vui ghê.", "Kỷ niệm tuổi thơ gắn liền với gia đình luôn thật ấm áp!"),
            ("Bạn có thích trò chuyện tâm sự với mọi người không?", "Mình rất thích được lắng nghe và đồng hành cùng bạn mỗi ngày!"),
        ],
        [
            ("Trời hôm nay âm u nhìn qua cửa sổ buồn ghê.", "Những ngày trời âm u dễ làm tâm trạng chùng xuống. Bạn thử pha tách trà ấm xem nhé!"),
            ("Chắc lát mình ra quán cà phê ngồi nói chuyện với bạn bè cho vui.", "Gặp gỡ bạn bè sẽ giúp tinh thần phấn chấn hơn nhiều đó ạ!"),
        ],
    ]
    if unseen_style:
        convos.append([
            ("Nghe nói công nghệ đèn thông minh bây giờ tự đổi màu theo nhịp sinh học hay lắm phải không?", "Đúng rồi, chiếu sáng sinh học (HCL) hỗ trợ giấc ngủ và sự tỉnh táo rất tốt!"),
            ("Thảo nào bạn mình cứ khen cái rèm tự động với khóa vân tay suốt.", "Các thiết bị tự động hóa giúp cuộc sống hàng ngày tiện nghi hơn nhiều đó bạn!"),
        ])
    chosen = rng.choice(convos)
    turns = [
        _make_turn(i, u, "ODD", "chitchat_hard_negative", {}, {}, s)
        for i, (u, s) in enumerate(chosen)
    ]
    return {"session_id": f"sess_{idx:04d}", "fusion_type": "pure_odd", "turns": turns}


def build_dataset(seed: int = 42, total_sessions: int = 420) -> Dict[str, Any]:
    """Generate stratified SmartHome-FusedVN sessions and save train/val/test JSONL."""
    rng = random.Random(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    builders = [
        ("odd_prepend", _build_odd_prepend_session, 0.24),
        ("proactive_pivot", _build_proactive_pivot_session, 0.20),
        ("odd_append", _build_odd_append_session, 0.14),
        ("interleaved", _build_interleaved_session, 0.16),
        ("pure_tod", _build_pure_tod_session, 0.14),
        ("pure_odd", _build_pure_odd_session, 0.12),
    ]

    # Allocate stratified split sizes first so val/test receive unseen phrasing styles
    split_ratios = [("train", 0.70, False), ("val", 0.15, True), ("test", 0.15, True)]
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    idx = 1
    for _, fn, f_ratio in builders:
        n_for_type = round(total_sessions * f_ratio)
        n_train_t = round(n_for_type * 0.70)
        n_val_t = round(n_for_type * 0.15)
        n_test_t = max(1, n_for_type - n_train_t - n_val_t)
        for split_name, count, unseen in [
            ("train", n_train_t, False),
            ("val", n_val_t, True),
            ("test", n_test_t, True),
        ]:
            for _ in range(count):
                # Mix unseen phrasing style into 65% of val/test sessions
                use_unseen = unseen and (rng.random() < 0.65)
                splits[split_name].append(fn(rng, idx, unseen_style=use_unseen))
                idx += 1

    for split_name in splits:
        rng.shuffle(splits[split_name])
        out_path = DATA_DIR / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for s in splits[split_name]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    all_sessions = splits["train"] + splits["val"] + splits["test"]
    with (DATA_DIR / "smarthome_fused_vn.json").open("w", encoding="utf-8") as f:
        json.dump(all_sessions, f, ensure_ascii=False, indent=2)

    mode_counts: Counter = Counter()
    fusion_counts: Counter = Counter()
    intent_counts: Counter = Counter()
    coref_turns = 0
    total_turns = 0

    for s in all_sessions:
        fusion_counts[s["fusion_type"]] += 1
        for t in s["turns"]:
            total_turns += 1
            mode_counts[t["mode"]] += 1
            intent_counts[t["intent"]] += 1
            if t.get("requires_coreference"):
                coref_turns += 1

    stats = {
        "dataset_name": "SmartHome-FusedVN",
        "total_sessions": len(all_sessions),
        "total_user_turns": total_turns,
        "total_dialogue_utterances": total_turns * 2,
        "avg_turns_per_session": round(total_turns / len(all_sessions), 2),
        "splits": {k: len(v) for k, v in splits.items()},
        "fusion_type_distribution": dict(fusion_counts),
        "mode_distribution": dict(mode_counts),
        "intent_distribution": dict(intent_counts),
        "coreference_turns": coref_turns,
    }
    with (DATA_DIR / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return stats


if __name__ == "__main__":
    summary = build_dataset()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
