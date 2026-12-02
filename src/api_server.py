"""FastAPI backend service connecting the Chat Engine to the Smart Home App.

Exposes POST /api/chat returning natural conversational replies alongside
structured Smart Home control actions (intent, room, device, value, scene)
for the external SmartHome Mobile/Tablet app ("SmartHome - Nha cua Luan").
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI
from pydantic import BaseModel

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dialogue_agent import SmartHomeFusedAgent


app = FastAPI(title="SmartHome-FusedDialogue Backend API", version="1.0.0")
_SESSIONS: Dict[str, SmartHomeFusedAgent] = {}


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    mode: str
    belief_state: Dict[str, Any]
    device_action: Optional[str]
    execution_success: Optional[bool]


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    agent = _SESSIONS.setdefault(req.session_id, SmartHomeFusedAgent())
    res = agent.step(req.message)
    return ChatResponse(
        session_id=req.session_id,
        reply=res["system_response"],
        mode=res["predicted_mode"],
        belief_state=res["belief_state"],
        device_action=res["action_taken"],
        execution_success=res["execution_success"],
    )


@app.post("/api/reset/{session_id}")
def reset_endpoint(session_id: str) -> Dict[str, str]:
    _SESSIONS[session_id] = SmartHomeFusedAgent()
    return {"status": "reset", "session_id": session_id}
