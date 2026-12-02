"""Minimalist, Modern Chat-Only Web Interface serving the Smart Home App.

Displays ONLY a clean, centered conversational chat window (zero Smart Home
device dashboards or debug panels), powered by the SmartHomeFusedAgent
backend (Mode Router + Inter-Mode DST + Grounded State + Guardrail).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dialogue_agent import SmartHomeFusedAgent


WELCOME_MESSAGE = (
    "Chào bạn! Mình là trợ lý hội thoại phục vụ cho hệ thống Nhà thông minh. "
    "Bạn có thể trò chuyện tự nhiên cùng mình hoặc nhờ bật/tắt, kiểm tra thiết bị trong nhà bất cứ lúc nào nhé!"
)

CUSTOM_CSS = """
footer { display: none !important; }
body, .gradio-container {
    background: #0B1120 !important;
    min-height: 100vh;
    padding-top: 20px !important;
}
#chat-shell {
    max-width: 820px;
    margin: 0 auto;
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 18px;
    padding: 20px 22px 18px 22px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.35);
}
#chat-header h2 {
    margin: 0 0 4px 0;
    color: #F8FAFC;
    font-size: 20px;
    font-weight: 700;
}
#chat-header p {
    margin: 0 0 14px 0;
    color: #94A3B8;
    font-size: 13px;
}
#chat-box {
    border-radius: 12px !important;
    border: 1px solid #1F2937 !important;
}
#msg-row textarea {
    border-radius: 10px !important;
    padding: 10px 12px !important;
}
"""


def build_chat_ui() -> gr.Blocks:
    """Build a clean, centered chat-only Gradio interface."""
    with gr.Blocks(title="Trợ lý Hội thoại Nhà Thông Minh") as demo:
        agent_state = gr.State(SmartHomeFusedAgent())

        with gr.Column(elem_id="chat-shell"):
            gr.HTML(
                """
                <div id="chat-header">
                  <h2>Trợ lý Hội thoại Nhà Thông Minh</h2>
                  <p>Hội thoại tự nhiên đa lượt (ODD ↔ TOD) • Phục vụ ứng dụng SmartHome</p>
                </div>
                """
            )

            chatbot = gr.Chatbot(
                value=[{"role": "assistant", "content": WELCOME_MESSAGE}],
                height=520,
                show_label=False,
                elem_id="chat-box",
            )

            with gr.Row(elem_id="msg-row"):
                msg_input = gr.Textbox(
                    placeholder="Nhập tin nhắn của bạn... (Enter để gửi)",
                    show_label=False,
                    lines=1,
                    max_lines=3,
                    scale=8,
                    container=False,
                    autofocus=True,
                )
                send_btn = gr.Button("Gửi", variant="primary", scale=1, min_width=90)
                clear_btn = gr.Button("Mới", variant="secondary", scale=1, min_width=80)

        def on_user_message(
            user_text: str,
            history: List[Dict[str, str]],
            agent: SmartHomeFusedAgent,
        ) -> Tuple[str, List[Dict[str, str]], SmartHomeFusedAgent]:
            text = (user_text or "").strip()
            if not text:
                return "", history, agent
            result = agent.step(text)
            updated = history + [
                {"role": "user", "content": text},
                {"role": "assistant", "content": result["system_response"]},
            ]
            return "", updated, agent

        def on_clear() -> Tuple[List[Dict[str, str]], SmartHomeFusedAgent]:
            return [{"role": "assistant", "content": WELCOME_MESSAGE}], SmartHomeFusedAgent()

        send_btn.click(
            on_user_message,
            inputs=[msg_input, chatbot, agent_state],
            outputs=[msg_input, chatbot, agent_state],
        )
        msg_input.submit(
            on_user_message,
            inputs=[msg_input, chatbot, agent_state],
            outputs=[msg_input, chatbot, agent_state],
        )
        clear_btn.click(
            on_clear,
            outputs=[chatbot, agent_state],
        )

    return demo


if __name__ == "__main__":
    app = build_chat_ui()
    theme = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")
    app.launch(server_name="127.0.0.1", server_port=7860, theme=theme, css=CUSTOM_CSS)
