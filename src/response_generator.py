"""Unified Response Generator with Rich Context-Aware ODD, Transition Bridge,
Pending-Offer Tracking, Anti-Repetition, and Hallucination Control Guardrail.
"""

from __future__ import annotations

import datetime
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from device_env import (
    DEVICE_LABELS_VI,
    ROOM_LABELS_VI,
    SCENE_LABELS_VI,
    ExecutionResult,
    SmartHomeEnvironment,
)


OPEN_DOMAIN_BANK: List[Tuple[str, List[str]]] = [
    (
        "chào hỏi làm quen buổi sáng buổi tối khỏe không dạo này sao rồi",
        [
            "Chào {name}! Hôm nay của bạn thế nào, có chuyện gì vui muốn kể mình nghe không?",
            "Rất vui được trò chuyện với {name} nha! Bạn đang thư giãn ở nhà hay vừa đi đâu về thế?",
            "Mình lúc nào cũng tràn đầy năng lượng đây {name}! Có việc gì cần mình phụ một tay hoặc tám chuyện không?",
        ],
    ),
    (
        "kể chuyện cười hài hước vui vẻ giải trí đùa",
        [
            "Kể {name} nghe chuyện này nè: Có anh kia mua nhà thông minh về khoe bạn: 'Nhà tao nói gì cũng nghe'. Bạn ảnh nói thử: 'Này nhà ơi, trả nợ giùm tao đi!' — thế là cả nhà... im phăng phắc luôn 😄.",
            "Một chiếc bóng đèn thông minh hỏi chiếc điều hòa: 'Sao anh lúc nào cũng lạnh lùng thế?' Điều hòa đáp: 'Tại người ta toàn bật anh lên xong lại chê anh tốn điện!' 😂",
            "Bí quyết sống thọ của trợ lý ảo tụi mình là... không bao giờ cãi lại chủ nhà khi chủ nhà quên tắt đèn mà cứ bảo tại ma bật! 😄",
        ],
    ),
    (
        "buồn chán nản cô đơn áp lực stress công việc học hành thi cử deadline",
        [
            "Nghe {name} nói mà thương ghê. Áp lực công việc hay học tập đôi lúc khiến mình kiệt sức thật đó. Nếu muốn tâm sự xả hết ra thì mình ở đây lắng nghe nè!",
            "Những lúc chán nản như vậy, {name} thử đứng dậy vươn vai, uống một ngụm nước mát hoặc nghe vài bản nhạc nhẹ xem sao nhé. Mình luôn sẵn sàng trò chuyện cùng bạn!",
            "Không sao đâu {name}, ai cũng có những ngày tụt năng lượng hết. Cứ nghỉ ngơi một chút, đừng ép bản thân quá nhé!",
        ],
    ),
    (
        "đói bụng ăn cơm nấu ăn món ngon cà phê trà sữa ẩm thực",
        [
            "Nhắc tới đồ ăn là thấy hấp dẫn rồi! {name} định tự nấu ở nhà bếp hay đặt món ngoài về ăn cho tiện?",
            "Nếu tối nay lười nấu nướng thì làm một bát mì nóng hoặc gọi món mình thích tự thưởng cho bản thân cũng hợp lý lắm đó {name}!",
            "Uống một ly trà ấm hay cà phê nhẹ lúc nghỉ ngơi rất dễ chịu luôn. Nếu lát vào bếp nấu ăn cần bật quạt hút mùi cứ ới mình nha!",
        ],
    ),
    (
        "âm nhạc nghe nhạc bài hát ca sĩ lo-fi chill thư giãn",
        [
            "Mình thấy lúc cần tập trung thì nhạc Lo-fi hoặc tiếng mưa nhẹ rất hợp, còn lúc thư giãn buổi tối thì Acoustic nhẹ nhàng cực kỳ dễ chịu!",
            "{name} hay nghe thể loại nhạc gì nhất? Nhạc Việt ballad, US-UK hay nhạc không lời chill?",
        ],
    ),
    (
        "phim ảnh netflix rạp chiếu phim giải trí cuối tuần đọc sách",
        [
            "Cuối tuần cày một bộ phim hay hoặc đọc vài chương sách ngay tại phòng khách là chuẩn bài nghỉ ngơi luôn đó {name}! Bạn thích thể loại trinh thám, hành động hay tình cảm?",
            "Mỗi lần xem phim ở nhà nhớ chỉnh ánh sáng dịu lại một chút cho đỡ mỏi mắt và có cảm giác như ngoài rạp nha!",
        ],
    ),
    (
        "tiết kiệm điện năng lượng hóa đơn tiền điện điều hòa nhiệt độ hợp lý",
        [
            "Mẹo nhỏ cực hiệu quả là giữ điều hòa ở mức 25–26°C kết hợp đóng rèm che nắng buổi trưa, vừa mát dịu vừa tiết kiệm 15–20% điện năng đó {name}!",
            "Ngoài điều hòa, việc tắt các thiết bị chờ (standby) và tận dụng ánh sáng tự nhiên ban ngày cũng giúp hóa đơn tiền điện nhẹ hẳn luôn.",
        ],
    ),
    (
        "nhà thông minh smarthome công nghệ ai zigbee matter apple google fpt viettel lumi",
        [
            "Các hệ sinh thái nhà thông minh hiện nay đang tiến tới chuẩn chung Matter và xử lý cục bộ (Local-first) để vừa bảo mật riêng tư, vừa phản hồi tức thì không phụ thuộc mạng.",
            "Sự kết hợp giữa giao diện chạm trực quan và trợ lý hội thoại hiểu ngữ cảnh giúp điều khiển nhà thông minh tự nhiên hơn rất nhiều so với các câu lệnh cứng nhắc trước đây!",
        ],
    ),
]


class UnifiedResponseGenerator:
    """Generates natural, empathetic, non-repeating, grounded responses."""

    def __init__(self, use_hallucination_guardrail: bool = True) -> None:
        self.use_hallucination_guardrail = use_hallucination_guardrail
        self._used_odd_responses: Set[str] = set()
        self._bank_docs = [doc for doc, _ in OPEN_DOMAIN_BANK]
        self._bank_vec = TfidfVectorizer(ngram_range=(1, 2))
        self._bank_mat = self._bank_vec.fit_transform(self._bank_docs)

    def reset(self) -> None:
        self._used_odd_responses.clear()

    def generate(
        self,
        mode: str,
        user_utterance: str,
        implicit_cue: Dict[str, Optional[str]],
        exec_result: Optional[ExecutionResult],
        env: SmartHomeEnvironment,
        history: Optional[List[Dict[str, Any]]] = None,
        user_profile: Optional[Dict[str, str]] = None,
        pending_offer: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]:
        """Generate response, guardrail metadata, and next pending_offer."""
        if mode == "ODD":
            resp, next_offer = self._generate_odd_with_bridge(
                user_utterance=user_utterance,
                implicit_cue=implicit_cue,
                env=env,
                history=history if history is not None else [],
                user_profile=user_profile if user_profile is not None else {},
                pending_offer=pending_offer,
            )
            return resp, {"checked": True, "hallucination_detected": False, "corrected": False}, next_offer

        if exec_result is None or not exec_result.success:
            if exec_result and exec_result.action_taken == "clarify_device":
                resp = "Bạn muốn điều khiển thiết bị nào và ở phòng nào (Phòng khách, Phòng ngủ hay Nhà bếp) ạ?"
            elif exec_result and exec_result.error_reason:
                resp = f"Mình chưa thực hiện được thao tác này: {exec_result.error_reason}"
            else:
                resp = "Bạn có thể nói rõ hơn thiết bị hoặc phòng cần điều chỉnh giúp mình không ạ?"
            return resp, {"checked": True, "hallucination_detected": False, "corrected": False}, None

        raw_resp = self._format_grounded_tod(mode, exec_result)
        guard_info = self.verify_and_ground(raw_resp, exec_result, env, mode=mode)
        final_resp = guard_info.pop("final_response", raw_resp)
        return final_resp, guard_info, None

    def _pick_unique(self, candidates: List[str], **kwargs: Any) -> str:
        formatted = [c.format(**kwargs) for c in candidates]
        for cand in formatted:
            if cand not in self._used_odd_responses:
                self._used_odd_responses.add(cand)
                return cand
        return formatted[len(self._used_odd_responses) % len(formatted)]

    @staticmethod
    def _is_pure_english(text: str) -> bool:
        vi_chars = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        t_low = text.lower()
        if any(c in t_low for c in vi_chars):
            return False
        en_markers = ("hello", "hi", "how are you", "who are you", "what", "why", "thanks", "thank you", "good morning", "good night", "bye", "movie", "music")
        return any(m in t_low for m in en_markers)

    def _generate_odd_with_bridge(
        self,
        user_utterance: str,
        implicit_cue: Dict[str, Optional[str]],
        env: SmartHomeEnvironment,
        history: List[Dict[str, Any]],
        user_profile: Dict[str, str],
        pending_offer: Optional[Dict[str, Any]],
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        utt = user_utterance.strip()
        utt_low = utt.lower()
        name = user_profile.get("name", "bạn")

        # 0. Rejection of a pending proactive offer
        if pending_offer and re.search(r"\b(không|thôi|khỏi|đừng|hủy|no|cancel)\b", utt_low):
            return self._pick_unique([
                "Okela {name}, vậy mình giữ nguyên các thiết bị như hiện tại nhé! Bạn muốn trò chuyện thêm về chủ đề gì không?",
                "Đã rõ {name}, mình không thay đổi thiết bị đâu. Cần gì khác cứ nói với mình nha!",
            ], name=name), None

        # 1. User introduces their name ("Mình tên Luân", "Tôi là Minh", "My name is Luan")
        name_match = re.search(r"(?:tên (?:mình|tôi|anh|em) là|mình tên|tôi tên|gọi mình là|my name is)\s+([A-Za-zÀ-ỹ]+)", utt, re.IGNORECASE)
        if name_match:
            new_name = name_match.group(1).strip().title()
            user_profile["name"] = new_name
            return f"Chào {new_name} nhé! Rất vui được làm quen với {new_name}. Hôm nay {new_name} muốn tám chuyện hay điều khiển thiết bị nào trong nhà không?", None

        # 2. Confusion / Meta-feedback ("Ủa?", "Hả?", "Sao vậy?", "Lặp lại", "Tệ quá", "Huh?")
        if re.fullmatch(r"[ủu]a\??|[hg]ả\??|sao vậy\??|gì vậy\??|là sao\??|huh\??|what\??", utt_low) or any(
            k in utt_low for k in ("nói gì kỳ", "lặp lại", "không hiểu", "trả lời kỳ", "nói nhảm", "tệ quá", "ngu thế", "chán thế")
        ):
            last_bot = history[-1]["system_response"] if history else ""
            if last_bot:
                short_prev = last_bot[:90] + ("..." if len(last_bot) > 90 else "")
                return self._pick_unique([
                    "À, xin lỗi {name} nếu câu trước mình diễn đạt chưa đúng ý! Lúc nãy mình phản hồi: \"{prev}\". Bạn đang muốn mình giải đáp vấn đề gì hay điều khiển thiết bị nào cứ nói thẳng với mình nhé!",
                    "Ơ {name} thấy chỗ nào chưa ổn hả? Nếu mình chưa bắt đúng mạch câu chuyện của {name}, bạn nhắn lại rõ ý hơn một chút để mình hỗ trợ chuẩn hơn nha!",
                ], name=name, prev=short_prev), None
            return f"À có chuyện gì khiến {name} ngạc nhiên vậy? Bạn cứ nói rõ điều bạn đang cần để mình hỗ trợ nhé!", None

        # 3. Identity & Capabilities ("Bạn là ai?", "Bạn làm được gì?", "Who are you?")
        if any(k in utt_low for k in ("bạn là ai", "bạn tên gì", "tên bạn là gì", "bạn làm được gì", "ai tạo ra bạn", "giới thiệu về bạn", "who are you", "what can you do")):
            if self._is_pure_english(utt_low) and "bạn" not in utt_low:
                return (
                    "I am the SmartHome Conversational Assistant! I can chat naturally with you across open-domain topics "
                    "and control your home devices (lights, AC, TV, curtains, door lock, or smart scenes) seamlessly.",
                    None,
                )
            return self._pick_unique([
                "Mình là trợ lý hội thoại thông minh của ứng dụng Nhà thông minh! Mình vừa có thể trò chuyện tự nhiên cùng {name}, vừa hiểu ngữ cảnh để điều khiển đèn, điều hòa, TV, rèm cửa, khóa cửa hoặc kích hoạt các kịch bản như Đi ngủ, Xem phim, Ra ngoài giúp bạn.",
                "Chào {name}, mình là trợ lý AI tích hợp cho hệ thống Nhà thông minh! Bạn có thể tán gẫu thoải mái hoặc nhờ mình kiểm tra nhiệt độ phòng, bật tắt thiết bị ngay trong cuộc trò chuyện luôn nha.",
            ], name=name), None

        # 4. Greetings ("Hi", "Hello", "Chào", "Ê", "Alo")
        if re.fullmatch(r"(?:hi|hello|hey|yo|alo|chào|chào bạn|chào trợ lý|good morning|good evening|good afternoon|ê)[!.\s]*", utt_low) or any(
            utt_low.startswith(g) and len(utt_low.split()) <= 5 for g in ("xin chào", "chào buổi", "hi ", "hello ")
        ):
            summary = env.get_summary_metrics()
            if utt_low in ("hi", "hello", "hey", "good morning", "good evening", "good afternoon") or "hello" in utt_low:
                return self._pick_unique([
                    "Chào {name}! Mình đây 👋 Nhà mình hiện đang ở trạng thái {sec}, nhiệt độ trung bình {temp}°C. Hôm nay {name} muốn trò chuyện hay điều khiển thiết bị nào không?",
                    "Hi {name}! Rất vui được gặp bạn. Hôm nay của {name} thế nào rồi?",
                    "Hello {name}! Mình luôn sẵn sàng lắng nghe hoặc hỗ trợ bạn quản lý ngôi nhà thông minh nhé!",
                ], name=name, sec=summary["security_status"], temp=summary["avg_temp_c"]), None
            return self._pick_unique([
                "Chào {name} nha! Hôm nay bạn thấy trong người thế nào, có chuyện gì vui không?",
                "Chào {name}! Mình luôn túc trực đây, bạn cần tám chuyện hay chỉnh thiết bị nào trong nhà cứ ới mình nhé.",
            ], name=name), None

        # 5. Time / Date queries ("Mấy giờ rồi?", "Hôm nay ngày mấy?")
        if any(k in utt_low for k in ("mấy giờ", "ngày mấy", "thứ mấy", "what time", "what day")):
            now = datetime.datetime.now()
            weekdays = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
            return f"Bây giờ là {now.strftime('%H:%M')}, {weekdays[now.weekday()]} ngày {now.strftime('%d/%m/%Y')} {name} ạ!", None

        # 6. Hard-negative check: talking about cinema, childhood, news -> stay pure ODD!
        if any(k in utt_low for k in ("ngoài rạp", "ở rạp", "hồi xưa", "đọc báo", "bạn mình")):
            if "điều hòa" in utt_low or "lạnh" in utt_low:
                return self._pick_unique([
                    "Rạp chiếu phim hay để nhiệt độ thấp lắm, lần sau đi xem {name} nhớ mang theo áo khoác mỏng cho đỡ lạnh nha!",
                    "Công nhận nhiều rạp bật điều hòa sâu thật, ngồi 2 tiếng là run luôn ấy!",
                ], name=name), None
            if "giá điện" in utt_low:
                return "Mùa cao điểm nắng nóng nhu cầu dùng điện tăng nên hóa đơn dễ cao hơn bình thường đó bạn.", None
            return "Nghe thú vị thật đấy! Ở nhà thoải mái theo ý mình vẫn luôn dễ chịu nhất đúng không bạn?", None

        # 7. SalesBot-style Transition Bridge suggestions with concrete pending_offer
        scene = implicit_cue.get("scene")
        device = implicit_cue.get("device")
        room = implicit_cue.get("room")

        if scene == "sleep":
            offer = {"domain": "smarthome", "intent": "activate_scene", "scene": "sleep"}
            return (
                "Nghe bạn kể cả ngày vất vả rồi! Bạn có muốn mình kích hoạt luôn "
                "kịch bản 'Đi ngủ' để tắt đèn phòng khách, bật điều hòa Phòng ngủ 26°C "
                "và khóa Cửa chính cho bạn nghỉ ngơi không ạ?",
                offer,
            )
        if scene == "movie":
            offer = {"domain": "smarthome", "intent": "activate_scene", "scene": "movie"}
            return (
                "Nghe vui quá trời! Để chuẩn bị không gian chuẩn rạp tại Phòng khách, "
                "bạn có muốn mình kích hoạt kịch bản 'Xem phim' (giảm đèn 20%, đóng rèm, bật TV) không ạ?",
                offer,
            )
        if scene == "away":
            offer = {"domain": "smarthome", "intent": "activate_scene", "scene": "away"}
            return (
                "Đi công tác xa cứ yên tâm nhé! Bạn có muốn mình kích hoạt kịch bản 'Ra ngoài' "
                "để tắt các thiết bị, khóa Cửa chính và giữ Camera an ninh ghi hình không ạ?",
                offer,
            )

        if device == "ac" and any(k in utt_low for k in ("nóng", "oi bức", "hầm", "nực", "mồ hôi", "bí", "hot")):
            target_r = room or "living_room"
            r_label = ROOM_LABELS_VI.get(target_r, "Phòng khách")
            cur_temp = env.state["rooms"][target_r]["temp_c"]
            offer = {"domain": "smarthome", "intent": "turn_on", "room": target_r, "device": "ac", "value": 24}
            return (
                f"Thời tiết oi bức đi ngoài đường mệt lắm, hiện {r_label} đang khoảng {cur_temp}°C. "
                f"Bạn nhớ uống nước mát nhé — cần mình bật điều hòa {r_label} tầm 24°C cho dịu ngay không?",
                offer,
            )

        if device == "light" and any(k in utt_low for k in ("mỏi mắt", "tối", "đọc sách", "dark")):
            target_r = room or "living_room"
            r_label = ROOM_LABELS_VI.get(target_r, "Phòng khách")
            offer = {"domain": "smarthome", "intent": "turn_on", "room": target_r, "device": "light", "value": 70}
            return (
                f"Đọc sách hay làm việc khi ánh sáng chưa phù hợp dễ mỏi mắt lắm ạ. "
                f"Bạn có muốn mình bật đèn {r_label} ở mức 70% cho dịu mắt hơn không?",
                offer,
            )

        # 8. Gratitude / Praise / Farewell
        if any(k in utt_low for k in ("cảm ơn", "tốt quá", "dễ chịu hơn", "giỏi quá", "tuyệt vời", "thank")):
            return self._pick_unique([
                "Không có chi đâu {name}! Cần gì thêm cứ gọi mình bất cứ lúc nào nhé.",
                "Rất vui được đồng hành cùng {name}! Mình luôn sẵn sàng hỗ trợ bạn.",
            ], name=name), None

        if any(k in utt_low for k in ("tạm biệt", "bye", "ngủ ngon", "good night")):
            return self._pick_unique([
                "Tạm biệt {name}, chúc bạn nhiều sức khỏe và niềm vui nhé!",
                "Chúc {name} nghỉ ngơi thật thoải mái, có việc gì cần cứ nhắn lại cho mình!",
            ], name=name), None

        # 9. English chit-chat fallback if user writes in pure English
        if self._is_pure_english(utt_low):
            return self._pick_unique([
                "I'm doing great, thanks for asking! How is your day going, and is there anything at home you'd like me to adjust?",
                "Sounds interesting! Feel free to keep chatting, or let me know if you want to check any room temperature or control a device.",
            ], name=name), None

        # 10. Semantic TF-IDF Retrieval over Open-Domain Bank
        q_vec = self._bank_vec.transform([utt_low])
        sims = cosine_similarity(q_vec, self._bank_mat)[0]
        best_idx = int(sims.argmax())
        if float(sims[best_idx]) >= 0.08:
            _, replies = OPEN_DOMAIN_BANK[best_idx]
            return self._pick_unique(replies, name=name), None

        # 11. Context-reflective open-domain reply (NEVER repeats static fallback)
        if "?" in utt:
            return self._pick_unique([
                "Câu hỏi hay đó {name}! Về chuyện \"{topic}\", bạn đang muốn tìm hiểu góc nhìn thực tế hay muốn mình gợi ý theo bối cảnh sinh hoạt ở nhà?",
                "Để mình suy nghĩ kỹ về \"{topic}\" nhé — {name} có thể chia sẻ thêm bối cảnh để mình trả lời sát ý bạn nhất không?",
            ], name=name, topic=utt[:45]), None

        return self._pick_unique([
            "Nghe {name} nhắc tới \"{topic}\" thấy cũng thú vị ghê! Bạn kể thêm chi tiết cho mình nghe với?",
            "Ồ vậy hả {name}? Chuyện \"{topic}\" đúng là đáng chú ý thật — hôm nay bạn đang bận việc gì hay đang thư giãn ở nhà thế?",
            "Mình đang lắng nghe {name} nè! Ngoài chuyện \"{topic}\", nếu bạn muốn thư giãn hay cần điều chỉnh không gian phòng cho thoải mái hơn cứ bảo mình nha.",
        ], name=name, topic=utt[:45]), None

    def _format_grounded_tod(self, mode: str, res: ExecutionResult) -> str:
        facts = res.grounded_facts
        prefix = "Mình đã hiểu ý bạn và xử lý ngay: " if mode == "TRANSITION" else ""

        if res.action_taken == "activate_scene":
            sc_vi = facts.get("scene_vi", "")
            return (
                f"{prefix}Đã kích hoạt kịch bản '{sc_vi}' thành công "
                f"(hiện có {facts.get('active_devices')} thiết bị đang hoạt động, "
                f"trạng thái an ninh: {facts.get('security_status')}) ạ."
            )

        if res.action_taken == "query_home":
            return (
                f"{prefix}Hiện tại ngôi nhà đang ở trạng thái {facts.get('security_status')}, "
                f"có {facts.get('active_devices')} thiết bị đang bật, "
                f"nhiệt độ trung bình {facts.get('avg_temp_c')}°C, không khí {facts.get('air_quality')} ạ."
            )

        if res.action_taken == "query_room":
            return (
                f"{prefix}Hiện tại {facts.get('room_vi')} đang ở mức {facts.get('temp_c')}°C, "
                f"độ ẩm {facts.get('humidity_pct')}%, chất lượng không khí {facts.get('air_quality')} ạ."
            )

        if res.action_taken == "query_device":
            st = facts.get("state", {})
            if res.affected_device == "lock":
                status_txt = "đang khóa an toàn" if st.get("locked") else "đang mở"
                return f"{prefix}{facts.get('device_vi')} ở {facts.get('room_vi')} hiện {status_txt} ạ."
            return f"{prefix}{facts.get('device_vi')} tại {facts.get('room_vi')} đang có trạng thái: {st} ạ."

        r_vi = facts.get("room_vi", "")
        d_vi = facts.get("device_vi", "")
        st = facts.get("state", {})

        if facts.get("all_rooms"):
            verb = "bật" if res.action_taken == "turn_on" else "tắt"
            return f"{prefix}Đã {verb} toàn bộ {d_vi} tại các khu vực ({r_vi}) rồi ạ."

        if res.action_taken in ("open_curtain", "close_curtain"):
            return f"{prefix}Đã điều chỉnh {d_vi} {r_vi} ở mức mở {facts.get('open_pct')}% ạ."
        if res.action_taken in ("lock_door", "unlock_door"):
            act_txt = "khóa" if facts.get("locked") else "mở khóa"
            return f"{prefix}Đã {act_txt} {d_vi}. Trạng thái nhà: {facts.get('security_status')} ạ."

        if res.action_taken == "turn_off":
            return f"{prefix}Đã tắt {d_vi} {r_vi} rồi ạ."

        detail = ""
        if res.affected_device == "ac":
            detail = f" ở mức {st.get('temp')}°C (chế độ {st.get('mode')})"
        elif res.affected_device == "light":
            detail = f" ở độ sáng {st.get('brightness')}%"
        elif res.affected_device == "tv":
            detail = f" với âm lượng {st.get('volume')}"
        elif res.affected_device in ("fan", "air_purifier"):
            detail = f" ở mức {st.get('level')}"
        elif res.affected_device == "curtain":
            detail = f" ở mức mở {facts.get('open_pct', st.get('open_pct'))}%"

        verb = "Đã điều chỉnh" if res.action_taken == "set_value" else "Đã bật"
        return f"{prefix}{verb} {d_vi} {r_vi}{detail} ạ."

    def verify_and_ground(
        self,
        candidate_response: str,
        exec_result: ExecutionResult,
        env: SmartHomeEnvironment,
        mode: str = "TOD",
    ) -> Dict[str, Any]:
        """Verify numbers and state mentions against grounded environment facts."""
        if not self.use_hallucination_guardrail:
            return {"checked": False, "hallucination_detected": False, "corrected": False}

        facts = exec_result.grounded_facts
        st = facts.get("state", {})
        hallucinated = False

        temp_matches = re.findall(r"(\d{1,2}(?:\.\d+)?)\s*°C", candidate_response)
        if temp_matches:
            expected_temp: Optional[str] = None
            if exec_result.affected_device == "ac" and "temp" in st:
                expected_temp = str(st["temp"])
            elif exec_result.action_taken == "query_room" and "temp_c" in facts:
                expected_temp = str(facts["temp_c"])
            elif exec_result.action_taken == "query_home" and "avg_temp_c" in facts:
                expected_temp = str(facts["avg_temp_c"])
            if expected_temp and any(t != expected_temp for t in temp_matches):
                hallucinated = True

        pct_matches = re.findall(r"(\d{1,3})\s*%", candidate_response)
        if pct_matches:
            expected_pct: Optional[str] = None
            if exec_result.affected_device == "light" and "brightness" in st:
                expected_pct = str(st["brightness"])
            elif exec_result.affected_device == "curtain" and "open_pct" in facts:
                expected_pct = str(facts["open_pct"])
            elif exec_result.action_taken == "query_room" and "humidity_pct" in facts:
                expected_pct = str(facts["humidity_pct"])
            if expected_pct and any(p != expected_pct for p in pct_matches):
                hallucinated = True

        if hallucinated:
            corrected = self._format_grounded_tod(mode, exec_result)
            return {
                "checked": True,
                "hallucination_detected": True,
                "corrected": True,
                "final_response": corrected,
            }

        return {
            "checked": True,
            "hallucination_detected": False,
            "corrected": False,
            "final_response": candidate_response,
        }
