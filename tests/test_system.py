"""Unit and integration tests for SmartHome-FusedDialogue & external benchmarks."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import api_server
import app
from device_env import SmartHomeEnvironment
from dialogue_agent import SmartHomeFusedAgent
from external_benchmarks import load_fusedchat_splits, load_salesbot_splits
from inter_mode_dst import InterModeDST
from response_generator import UnifiedResponseGenerator


class TestSmartHomeFusedDialogue(unittest.TestCase):
    def test_smarthome_dataset_exists_and_valid(self) -> None:
        stats_path = ROOT / "data" / "dataset_stats.json"
        self.assertTrue(stats_path.exists())
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["total_sessions"], 420)
        self.assertGreater(stats["coreference_turns"], 300)

    def test_external_fusedchat_and_salesbot_loaded(self) -> None:
        fc_splits, fc_stats = load_fusedchat_splits()
        self.assertEqual(fc_stats["total_dialogues"], 10438)
        self.assertEqual(len(fc_splits["test"]), 1000)

        sb_splits, sb_stats = load_salesbot_splits()
        self.assertEqual(sb_stats["total_dialogues"], 10277)
        self.assertGreater(len(sb_splits["test"]), 1000)

    def test_inter_mode_coreference_resolution(self) -> None:
        dst = InterModeDST(context_aware=True)
        history = [
            {
                "turn_idx": 0,
                "user_utterance": "Hôm nay nắng gắt quá, bước vào phòng khách mà vẫn thấy hầm.",
                "system_response": "Thời tiết oi bức lắm, bạn nhớ uống nước mát nhé!",
            }
        ]
        belief, trace = dst.extract_belief(
            utterance="Bật giùm cái đó ở trong này lên 24 độ đi.",
            mode="TRANSITION",
            history=history,
        )
        self.assertEqual(belief.get("room"), "living_room")
        self.assertEqual(belief.get("device"), "ac")
        self.assertEqual(belief.get("value"), 24)
        self.assertTrue(trace["resolved_from_odd"])

    def test_hallucination_guardrail_corrects_drift(self) -> None:
        env = SmartHomeEnvironment()
        res = env.execute_belief(
            {"domain": "smarthome", "intent": "turn_on", "room": "living_room", "device": "ac", "value": 24}
        )
        self.assertTrue(res.success)
        gen = UnifiedResponseGenerator(use_hallucination_guardrail=True)
        corrupted = "Đã bật Điều hòa Phòng khách ở mức 19°C ạ."
        ver = gen.verify_and_ground(corrupted, res, env)
        self.assertTrue(ver["hallucination_detected"])
        self.assertTrue(ver["corrected"])
        self.assertIn("24°C", ver["final_response"])

    def test_end_to_end_agent_and_api(self) -> None:
        agent = SmartHomeFusedAgent()
        r1 = agent.step("Hôm qua mình đi xem phim ở rạp mà điều hòa ngoài rạp lạnh cóng luôn ấy.")
        self.assertEqual(r1["predicted_mode"], "ODD")

        r2 = agent.step("Hôm nay bước vào phòng khách mà nóng hầm hập quá.")
        self.assertEqual(r2["predicted_mode"], "ODD")

        r3 = agent.step("Bật giùm cái đó ở trong này lên 24 độ đi.")
        self.assertEqual(r3["predicted_mode"], "TRANSITION")
        self.assertTrue(r3["execution_success"])
        self.assertEqual(agent.env.state["rooms"]["living_room"]["devices"]["ac"]["temp"], 24)

        api_res = api_server.chat_endpoint(
            api_server.ChatRequest(session_id="test_sess", message="Tắt đèn phòng khách giúp mình nhé.")
        )
        self.assertEqual(api_res.mode, "TOD")
        self.assertTrue(api_res.execution_success)

    def test_natural_odd_anti_repetition_and_pending_offer(self) -> None:
        agent = SmartHomeFusedAgent()
        r1 = agent.step("Hi")
        r2 = agent.step("Bạn là ai?")
        r3 = agent.step("Ủa?")
        # Must never repeat the same canned line
        self.assertEqual(len({r1["system_response"], r2["system_response"], r3["system_response"]}), 3)
        self.assertNotIn("Mình hiểu rồi", r3["system_response"])

        # Implicit comfort -> proactive pending_offer -> affirmation executes real AC!
        r4 = agent.step("Hôm nay đi làm về nóng bức quá à")
        self.assertEqual(r4["predicted_mode"], "ODD")
        self.assertIsNotNone(agent.pending_offer)

        r5 = agent.step("Ừ bật đi")
        self.assertEqual(r5["predicted_mode"], "TRANSITION")
        self.assertTrue(r5["execution_success"])
        self.assertEqual(agent.env.state["rooms"]["living_room"]["devices"]["ac"]["temp"], 24)

        # Relative adjustment: 24 + 2 = 26
        r6 = agent.step("Hơi lạnh rồi, tăng thêm 2 độ đi")
        self.assertEqual(r6["belief_state"].get("value"), 26)
        self.assertEqual(agent.env.state["rooms"]["living_room"]["devices"]["ac"]["temp"], 26)

        # Batch all-rooms turn off
        r7 = agent.step("Tắt hết đèn đi")
        self.assertTrue(r7["execution_success"])
        self.assertFalse(agent.env.state["rooms"]["living_room"]["devices"]["light"]["on"])
        self.assertFalse(agent.env.state["rooms"]["kitchen"]["devices"]["light"]["on"])

    def test_chat_only_ui_builds_without_smarthome_dashboard(self) -> None:
        demo = app.build_chat_ui()
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main()
