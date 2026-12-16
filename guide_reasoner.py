
import os
import logging
import time
import uuid

from flask import Blueprint, request, jsonify, g
from openai import OpenAI

guide_bp = Blueprint("guide_bp", __name__)

# anthropic/claude-sonnet-4 was retired on OpenRouter (404). Override with the GUIDE_MODEL env var if needed.
MODEL = os.getenv("GUIDE_MODEL", "anthropic/claude-sonnet-4.6")


def proximity_word(value):
    if value >= 0.85:
        return "very close"
    if value >= 0.65:
        return "close"
    if value >= 0.40:
        return "nearby"
    return "far"


def build_guide_prompt(scene, memory):
    objects = [
        (
            obj.get("label", "Generic Obstacle"),
            proximity_word(float(obj.get("proximity") or 0))
        )
        for obj in scene.get("objects", [])
    ]

    free_space = float(scene.get("freeSpaceRatio") or 0)

    path_state = (
        "clear" if free_space >= 0.70
        else "partly blocked" if free_space >= 0.40
        else "blocked"
    )

    # Original InsightAI glasses prompt
    prompt = f"""You are a real-time voice navigation assistant for a blind user.

Goal: {memory.get('user_goal', '')}
Previous guidance: {memory.get('previous_guidance')}
Recent context: {memory.get('recent_context')}
Important landmarks: {memory.get('key_landmarks')}
Detected objects: {objects}
Path state: {path_state}

OUTPUT RULES:
- Output ONE short instruction only.
- Prefer 3 to 10 words.
- Give only the immediate action the user should take now.
- Mention only an object that directly affects movement.
- Never describe the whole scene.
- Never explain your reasoning.
- Never mention percentages, scores, confidence, depth values, or internal measurements.
- Never use headings such as "analysis", "situation", or "current status".
- Never output multiple paragraphs.
- Use plain, direct English suitable for immediate TTS.

Good examples:
"Stop. Person ahead."
"Move slightly right."
"Continue straight."
"Door ahead. Keep left."

Return only the final spoken instruction."""

    return prompt


def build_direct_guide_prompt(memory):
    goal = str(memory.get("user_goal") or "").strip()

    return f"""
You are a real-time voice navigation assistant for a blind user.

Goal: {goal or "General navigation"}

Analyze the current surroundings and provide
the next immediate navigation instruction.

OUTPUT RULES:
- Output ONE short instruction only.
- Prefer 3 to 10 words.
- Give direct, actionable navigation guidance.
- Mention only obstacles that affect movement.
- Use natural spoken English.
- Prioritize immediate hazards.
- Only suggest movement along clearly visible routes.
- If the route is uncertain, tell the user to stop.
- Never invent objects or distances.
- Never guarantee safety.
- Never describe the entire scene.
- Never explain your reasoning.

Good examples:
"Cabinet ahead. Move right."
"Keep left, plant on your right."
"Move right, chair on your left."
"No visible obstacles. Continue cautiously."
"Wall ahead. Turn right."
"Stop. Stairs ahead."
"Continue straight, path is clear."

Return only the final spoken instruction.
""".strip()



@guide_bp.post("/guide/reason")
def guide_reason():
    data = request.get_json(silent=True)
    g.metrics.update(mode="guide", model=MODEL, retry_count=0)
    if isinstance(data, dict):
        g.metrics.update(request_id=str(data.get("request_id") or uuid.uuid4().hex)[:128], direct_mode=data.get("direct_mode") is True)

    if not isinstance(data, dict):
        return jsonify(error="Expected JSON object"), 400

    frame = data.get("frame")
    scene = data.get("scene") or {}
    memory = data.get("memory") or {}

    if not isinstance(frame, str) or not frame.startswith(
        "data:image/jpeg;base64,"
    ):
        return jsonify(error="Missing JPEG image"), 400

    if not isinstance(scene, dict) or not isinstance(memory, dict):
        return jsonify(error="Invalid scene or memory"), 400

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        return jsonify(error="OpenRouter key not configured"), 503

    try:
        preprocessing_start = time.perf_counter()
        direct_mode = data.get("direct_mode") is True

        prompt = (
            build_direct_guide_prompt(memory)
            if direct_mode
            else build_guide_prompt(scene, memory)
        )

        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=7.0 if direct_mode else 55.0,
            max_retries=0,
        )

        g.metrics["preprocess_ms"] = round((time.perf_counter()-preprocessing_start)*1000, 2)
        model_start = time.perf_counter()
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": frame,
                            },
                        },
                    ],
                }
            ],
            max_tokens=60,
        )

        g.metrics["model_ms"] = round((time.perf_counter()-model_start)*1000, 2)
        usage = getattr(response, "usage", None)
        if usage:
            g.metrics.update(prompt_tokens=getattr(usage, "prompt_tokens", None), completion_tokens=getattr(usage, "completion_tokens", None), total_tokens=getattr(usage, "total_tokens", None))
        g.metrics["model"] = getattr(response, "model", None) or MODEL
        answer = (
            response.choices[0].message.content or ""
        ).strip()

        g.metrics["nonempty_output"] = bool(answer)
        if not answer:
            raise ValueError("Empty model response")

        print("CLAUDE GUIDE:", answer, flush=True)

        return jsonify(
            text=answer,
            model=MODEL,
        )

    except Exception as exc:
        g.metrics.update(upstream_status=getattr(exc, "status_code", None), upstream_timeout=int("timeout" in type(exc).__name__.lower()))
        logging.exception("Claude Guide reasoning failed")

        # Short diagnostic so the app log shows the real cause (invalid key, no credits, model error...).
        return jsonify(
            error="Claude Guide reasoning unavailable",
            detail=(
                f"{type(exc).__name__} "
                f"status={getattr(exc, 'status_code', None)}: "
                f"{str(exc)[:200]}"
            ),
        ), 502

