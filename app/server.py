"""Voice web app: one WebSocket per call. Browser audio -> STT -> agent -> TTS -> browser,
with every state change pushed to the live panel.

  uvicorn app.server:app --port 8000     then open http://localhost:8000
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from app import config, insights, recommend
from app.language import language_for as voice_language
from app.agent import Agent
from app.data import get_store
from app.metrics import CallCost
from app.oms import OMS
from app.providers import stt, tts
from app.tools import CallBlocked

app = FastAPI(title="Marico AI telecalling agent")
WEB = config.ROOT / "web"
oms = OMS()


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/fillers/{language}")
def filler_clips(language: str):
    """Filler clip URLs for a language (made once with TTS, cached in web/fillers/<language>/).
    Empty for a language without filler lines (English) or if TTS fails: the browser then plays none."""
    from app.language import fillers
    texts = fillers(language)
    folder = WEB / "fillers" / language.lower()
    urls = []
    for i, text in enumerate(texts):
        path = folder / f"{i}.wav"
        if not path.exists():
            try:
                sp = tts.speak(text, language)
            except tts.TTSFailed:
                continue
            if sp.mime != "audio/wav":
                continue                               # edge fallback is mp3: skip rather than mislabel
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(sp.audio)
        urls.append(f"/fillers/{language.lower()}/{i}.wav")
    return {"language": language, "clips": urls}


@app.get("/fillers/{language}/{name}")
def filler_file(language: str, name: str):
    path = (WEB / "fillers" / language / name).resolve()
    if not str(path).startswith(str((WEB / "fillers").resolve())) or not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/retailers")
def retailers():
    """Today's call queue (DNC and nothing-due shown as skipped), for the picker and queue tab."""
    return recommend.call_queue(get_store())


@app.get("/api/alerts/stockout")
def stockout():
    """Distributor stock-out early warning: lost demand from calls + due demand vs stock."""
    return insights.stockout_alerts(oms, get_store())


@app.get("/api/visits")
def visits():
    """Field salesperson visit list from call outcomes, each with its reasons."""
    return insights.visit_list(oms, get_store())


@app.get("/api/kpis")
def kpis():
    """KPI strip: orders, value, average call length, cost per call and per order (AI vs human)."""
    return insights.kpis(oms)


@app.get("/api/oms/orders")
def orders():
    return oms.orders()


@app.get("/api/oms/orders/{order_id}")
def order(order_id: str):
    found = [o for o in oms.orders() if o["order_id"] == order_id]
    return found[0] if found else JSONResponse({"error": "not found"}, 404)


def split_sentences(text: str, min_len: int = 25) -> list[str]:
    """Split on sentence ends (। . ? !), merging very short pieces so each TTS call is worthwhile."""
    raw = []
    for piece in re.split(r"(?<=[।.?!])\s+", text):
        piece = piece.strip()
        while len(piece) > 140:                     # one long sentence: split at ; or , near the middle
            cut = max(piece.rfind(";", 0, 140), piece.rfind(",", 0, 140))
            if cut < 40:
                break
            raw.append(piece[:cut + 1].strip()); piece = piece[cut + 1:].strip()
        if piece:
            raw.append(piece)
    out: list[str] = []
    for s in raw:
        if out and (len(out[-1]) < min_len or len(s) < 8):
            out[-1] = f"{out[-1]} {s}"
        else:
            out.append(s)
    return out


class Call:
    """One live call on one WebSocket."""

    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop):
        self.ws, self.loop = ws, loop
        self.agent: Agent | None = None
        self.cost = CallCost()

    def push(self, msg: dict) -> None:
        """Thread-safe send (the agent runs in a worker thread)."""
        asyncio.run_coroutine_threadsafe(self.ws.send_text(json.dumps(msg, ensure_ascii=False, default=str)),
                                         self.loop)

    def on_agent_event(self, ev: dict) -> None:
        if ev["kind"] == "tool":
            self.push({"type": "tool", "name": ev["name"], "arguments": ev["arguments"], "result": ev["result"]})
            self.push({"type": "order", "order": self.agent.session.order.summary()})
        elif ev["kind"] == "llm":
            self.push({"type": "llm", "provider": ev["provider"], "latency_s": ev["latency_s"],
                       "errors": ev["errors"]})

    # --------------------------------------------------------------- turn handlers (worker thread)
    def start(self, retailer_id: str, voice: bool, reason: str = "scheduled") -> None:
        try:
            self.agent = Agent(retailer_id, oms, reason=reason)
        except CallBlocked as e:
            self.push({"type": "blocked", "message": str(e)})
            return
        self.agent.on_event = self.on_agent_event
        s = self.agent.session
        card = recommend.context_card(retailer_id, True, s.store)   # operator view (the LLM gets it after the check)
        card["suggested_for_panel"] = {r["sku_id"]: r["suggested_qty"]
                                       for r in recommend.recommendations(retailer_id, s.store)["recommended"]}
        self.push({"type": "started", "call_id": s.call_id, "retailer_id": retailer_id, "card": card,
                   "language": s.language})
        self.say(self.agent.opening(), voice, {})

    def heard_audio(self, audio: bytes, mime: str, seconds: float, voice: bool) -> None:
        # Sarvam auto-detects the language; the call language is passed only for the Whisper fallback.
        call_lang = self.agent.session.language if self.agent else "Hindi"
        try:
            t = stt.transcribe(audio, "speech.wav" if "wav" in mime else "speech.webm", mime, seconds, call_lang)
        except stt.STTFailed as e:
            self.push({"type": "error", "message": f"Speech recognition failed: {e}"})
            return
        self.cost.stt_seconds += seconds
        if self.agent:
            self.agent.session.log("stt_audio", seconds=round(seconds, 2), stt_language=t.language,
                                   confidence=t.confidence)
        self.push({"type": "transcript", "text": t.text, "language": t.language, "confidence": t.confidence,
                   "low_confidence": t.low_confidence, "provider": t.provider, "latency_s": t.latency_s})
        if not self.agent or self.agent.ended:
            return
        if not t.text.strip():
            # Hands-free mode picks up noise: nothing was said, so ignore silently and keep listening.
            self.agent.session.log("ignored_audio", text=t.text, confidence=t.confidence)
            self.push({"type": "ignored", "reason": "empty"})
            return
        if t.low_confidence:
            # Unclear turn: never switches language; ask to repeat in the current language (no LLM call).
            self.agent.session.log("unclear_audio", text=t.text, confidence=t.confidence, stt_language=t.language)
            self.say(self.agent.didnt_hear(), voice, {"stt_s": t.latency_s})
            return
        # The reply language is decided in code from the words, script, STT tag and confidence
        # (agent.resolve_language).
        self.respond(t.text, voice, {"stt_s": t.latency_s}, stt_language=t.language, confidence=t.confidence)

    def respond(self, text: str, voice: bool, timing: dict, lang: str | None = None,
                stt_language: str | None = None, confidence: float | None = None) -> None:
        if not self.agent or self.agent.ended:
            return
        t0 = time.monotonic()
        reply = self.agent.respond(text, lang=lang, stt_language=stt_language, confidence=confidence)
        timing["agent_s"] = round(time.monotonic() - t0, 2)
        self.say(reply, voice, timing)

    def say(self, text: str, voice: bool, timing: dict) -> None:
        a = self.agent
        parts = split_sentences(text) if voice and text else []
        self.push({"type": "agent", "text": text, "language": a.session.language, "timing": timing,
                   "audio_parts": len(parts)})
        if parts:
            self.speak_parts(parts, a.session.language, timing)
        self.push({"type": "order", "order": a.session.order.summary()})
        self.push_whatsapp()
        self.push_cost()
        if a.ended:
            self.push_end()

    def speak_parts(self, parts: list[str], language: str, timing: dict) -> None:
        """Synthesise sentences in parallel; send each as soon as it and all earlier ones are ready,
        so the browser starts playing after the first sentence instead of the whole reply."""
        t0 = time.monotonic()
        with ThreadPoolExecutor(min(4, len(parts))) as ex:
            # Voice from each sentence's SCRIPT (Telugu script -> te-IN, Devanagari -> Hindi/Marathi, Latin -> English).
            futures = [ex.submit(tts.speak, p, voice_language(p, language)) for p in parts]
            for i, f in enumerate(futures):
                try:
                    sp = f.result()
                except tts.TTSFailed as e:
                    self.push({"type": "audio", "index": i, "error": str(e)})
                    continue
                self.cost.tts_chars += sp.characters
                self.agent.session.log("tts_chars", chars=sp.characters)
                if i == 0:
                    timing["tts_first_s"] = round(time.monotonic() - t0, 2)
                    self.agent.session.log("tts_first_audio", seconds=timing["tts_first_s"], provider=sp.provider,
                                           parts=len(parts))
                self.push({"type": "audio", "index": i, "of": len(parts), "audio_b64": base64.b64encode(sp.audio).decode(),
                           "mime": sp.mime, "provider": sp.provider, "first_audio_s": timing.get("tts_first_s")})

    def push_whatsapp(self) -> None:
        """After confirmation: the mock WhatsApp message (from the outbox record), shown once."""
        s = self.agent.session
        if not s.order_id or getattr(self, "_wa_sent", False):
            return
        msgs = [t for t in oms.tasks(s.call_id) if t["kind"] == "whatsapp_confirmation"]
        if msgs:
            self._wa_sent = True
            self.push({"type": "whatsapp", "text": msgs[-1]["text"], "order_id": s.order_id})

    def hangup(self) -> None:
        if self.agent and not self.agent.ended:
            self.agent.hangup()
            self.push_end()

    def push_cost(self) -> None:
        u = self.agent.usage
        self.cost.prompt_tokens, self.cost.completion_tokens = u["prompt_tokens"], u["completion_tokens"]
        self.cost.llm_usd = u["llm_usd"]
        self.push({"type": "cost", "cost": self.cost.breakdown()})

    def push_end(self) -> None:
        s = self.agent.session
        self.push({"type": "ended", "outcome": s.outcome, "orders": oms.orders(s.call_id),
                   "tasks": oms.tasks(s.call_id), "insights": oms.insights(s.call_id),
                   "cost": self.cost.breakdown()})


@app.websocket("/ws")
async def ws_call(ws: WebSocket):
    await ws.accept()
    call = Call(ws, asyncio.get_running_loop())
    try:
        while True:
            m = json.loads(await ws.receive_text())
            voice = bool(m.get("voice", True))
            if m["type"] == "start":
                await asyncio.to_thread(call.start, m["retailer_id"], voice, m.get("reason", "scheduled"))
            elif m["type"] == "audio":
                await asyncio.to_thread(call.heard_audio, base64.b64decode(m["b64"]), m.get("mime", "audio/wav"),
                                        float(m.get("seconds", 0)), voice)
            elif m["type"] == "text":
                await asyncio.to_thread(call.respond, m["text"], voice, {}, m.get("lang"))
            elif m["type"] == "hangup":
                await asyncio.to_thread(call.hangup)
    except WebSocketDisconnect:
        call.hangup() if call.agent else None
