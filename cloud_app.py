"""InsightAI cloud API.

Read/Ask: POST /analyze (Groq, Qwen vision).
Guide:    POST /guide/reason (OpenRouter, Claude Sonnet 4) - see guide_reasoner.py.
"""
import base64
import io
import json
import logging
import os
import threading
import uuid
import time
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, jsonify, request, g, has_request_context
from flask_sock import Sock
from groq import Groq
from PIL import Image
from guide_reasoner import guide_bp
app = Flask(__name__)
app.register_blueprint(guide_bp)

sock = Sock(app)
logging.basicConfig(level=logging.INFO)
MODEL = os.getenv('GROQ_MODEL', 'qwen/qwen3.8-27b')
MAX_IMAGE_SIDE = int(os.getenv('MAX_IMAGE_SIDE', '1024'))

READ_PROMPT = (
    "You are a precise text-reading assistant for "
    "visually impaired users.\n"

    "Your job is to read ONLY the text requested "
    "by the user from the provided image.\n"

    "STRICT RULES:\n"
    "1. Follow the user's reading instruction precisely.\n"
    "2. If the user asks for a title, return ONLY the title.\n"
    "3. If the user asks for an author, return ONLY the author's name.\n"
    "4. If the user asks for a company name, return ONLY that name.\n"
    "5. If the user asks for a specific paragraph, "
    "read ONLY that paragraph.\n"
    "6. If the user requests all text or simply says "
    "'Read this', read all clearly visible text "
    "in natural reading order.\n"
    "7. Never repeat text unnecessarily.\n"
    "8. Preserve the original words and language.\n"
    "9. Do not explain, summarize, translate, "
    "or describe the document.\n"
    "10. Do not add introductions or conclusions.\n"
    "11. Never invent text that is not visible.\n"
    "12. If the requested text is unclear or absent, "
    "say: I cannot read that clearly.\n"

    "Return ONLY the requested text.\n"
)

ASK_PROMPT = (
    "Answer the user's visual question directly. "
    "Prefer ONE short sentence; use at most TWO short sentences only when necessary. "
    "Answer only what was asked. "
    "Do not describe unrelated parts of the image. "
    "Do not explain your reasoning. "
    "Do not add introductions such as 'The image shows' unless the question requires it. "
    "Do not add extra context, suggestions, or commentary. "
    "If the answer is uncertain, say so briefly."
)

@app.get('/health')
def health():
    ready = bool(os.getenv('GROQ_API_KEY'))
    return jsonify(status='ok' if ready else 'not_configured', model=MODEL,
                   local_model={'ready':ready, 'loading':False,
                                'phase':'ready' if ready else 'unavailable',
                                'error':'' if ready else 'GROQ_API_KEY is missing'},
                   guide_available=bool(os.getenv('OPENROUTER_API_KEY'))), 200 if ready else 503

@app.before_request
def metrics_begin():
    if request.path in ('/analyze', '/guide/reason'):
        g.metrics_start = time.perf_counter()
        g.metrics = {'request_id': uuid.uuid4().hex, 'endpoint': request.path}
        # Linux Render process, not the remote inference hardware.
        g.metrics_cpu_start = time.process_time()
        stop = threading.Event()
        peak = []
        def sample_rss():
            try:
                with open('/proc/self/status') as f:
                    for line in f:
                        if line.startswith('VmRSS:'):
                            value = int(line.split()[1]) / 1024
                            if not peak or value > peak[0]: peak[:] = [value]
                            break
            except (OSError, ValueError, IndexError):
                pass
        def monitor():
            while not stop.wait(0.05): sample_rss()
        sample_rss()
        thread = threading.Thread(target=monitor, daemon=True)
        g.metrics_monitor = (stop, thread, peak, sample_rss)
        thread.start()

@app.after_request
def metrics_end(response):
    if hasattr(g, 'metrics_start'):
        metrics = dict(g.metrics, server_ms=round((time.perf_counter()-g.metrics_start)*1000, 2), http_status=response.status_code)
        stop, thread, peak, sample_rss = g.metrics_monitor
        stop.set()
        thread.join(timeout=0.1)
        sample_rss()
        if peak: metrics['peak_ram_mb'] = round(peak[0], 2)
        elapsed = time.perf_counter() - g.metrics_start
        if elapsed > 0: metrics['cpu_pct'] = round(100 * (time.process_time() - g.metrics_cpu_start) / elapsed / (os.cpu_count() or 1), 2)
        for key, header in {'model':'Model','prompt_tokens':'Input-Tokens','completion_tokens':'Output-Tokens','total_tokens':'Total-Tokens','peak_ram_mb':'Peak-Ram-Mb','cpu_pct':'Cpu-Pct','upstream_status':'Upstream-Status','upstream_timeout':'Upstream-Timeout','retry_count':'Retry-Count'}.items():
            if metrics.get(key) is not None: response.headers['X-Insight-'+header] = str(metrics[key])
        logging.info('INSIGHT_METRICS %s', json.dumps(metrics))
        response.headers['X-Insight-Server-Ms'] = str(metrics['server_ms'])
        if 'model_ms' in metrics:
            response.headers['X-Insight-Model-Ms'] = str(metrics['model_ms'])
        if 'preprocess_ms' in metrics:
            response.headers['X-Insight-Preprocess-Ms'] = str(metrics['preprocess_ms'])
        response.headers['X-Insight-Request-Id'] = metrics['request_id']
    return response

def analyze(mode, frame, question=''):
    preprocessing_start = time.perf_counter()
    if mode not in ('read','ask'):
        raise ValueError('Unsupported mode')
    if not frame:
        raise ValueError('No image provided')
    raw = frame.split(',',1)[-1]
    image_bytes = base64.b64decode(raw, validate=True)
    if len(image_bytes) > 8 * 1024 * 1024:
        raise ValueError('Image exceeds 8MB')
    with Image.open(io.BytesIO(image_bytes)) as image:
        image = image.convert('RGB')
        image.thumbnail((MAX_IMAGE_SIDE,MAX_IMAGE_SIDE))
        buffer = io.BytesIO()
        image.save(buffer,format='JPEG',quality=80)
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    
    if mode == 'read':
        instruction = (
            question.strip()
            if question and question.strip()
            else 'Read this'
        )

        prompt = (
            READ_PROMPT
            + "\nUser reading instruction: "
            + instruction
        )

        full_reading = any(
            phrase in instruction.lower()
            for phrase in (
                'read all',
                'read everything',
                'read the whole',
                'read the entire',
                'read this',
                'read the page'
            )
        )

        token_limit = 1024 if full_reading else 192

    else:
        prompt = (
            ASK_PROMPT
            + "\nUser question: "
            + (question.strip() or 'What is visible?')
            + "\nRespond directly without repeating the question."
        )

        token_limit = 128

    if has_request_context() and hasattr(g, 'metrics'):
        g.metrics.update(mode=mode, model=MODEL, preprocess_ms=round((time.perf_counter()-preprocessing_start)*1000, 2))
    model_start = time.perf_counter()
    response = Groq(
        api_key=os.environ['GROQ_API_KEY'],
        timeout=55
    ).chat.completions.create(
        model=MODEL,
        messages=[
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': prompt},
                    {
                        'type': 'image_url',
                        'image_url': {
                            'url': 'data:image/jpeg;base64,' + encoded
                        }
                    },
                ]
            }
        ],
        max_completion_tokens=token_limit,
        temperature=0,
    )

    if has_request_context() and hasattr(g, 'metrics'):
        g.metrics['model_ms'] = round((time.perf_counter()-model_start)*1000, 2)
        usage = getattr(response, 'usage', None)
        if usage:
            g.metrics.update(prompt_tokens=getattr(usage, 'prompt_tokens', None), completion_tokens=getattr(usage, 'completion_tokens', None), total_tokens=getattr(usage, 'total_tokens', None))
        g.metrics['model'] = getattr(response, 'model', None) or MODEL
        g.metrics['nonempty_output'] = bool((response.choices[0].message.content or '').strip())
    return (
        response.choices[0].message.content or ''
    ).strip()



@app.post('/analyze')
def analyze_http():
    """One-shot image analysis: independent of persistent WebSocket connections."""
    if not os.getenv('GROQ_API_KEY'):
        return jsonify(error='Server GROQ_API_KEY is not configured'), 503
    if request.content_length and request.content_length > 12 * 1024 * 1024:
        return jsonify(error='Request too large'), 413
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error='Expected JSON object'), 400
    mode = payload.get('mode')
    frame = payload.get('frame')
    question = payload.get('question', '')
    req_id = str(payload.get('request_id') or uuid.uuid4().hex)[:128]
    g.metrics.update(request_id=req_id, mode=mode if mode in ('read', 'ask') else 'invalid', model=MODEL)
    if mode not in ('read', 'ask') or not isinstance(frame, str) or not isinstance(question, str):
        return jsonify(error='Invalid mode, frame, or question', request_id=req_id), 400
    try:
        result = analyze(mode, frame, question)
        return jsonify(request_id=req_id, text=result or 'I could not identify the content clearly.', mode=mode)
    except (ValueError, base64.binascii.Error) as exc:
        return jsonify(error=str(exc), request_id=req_id), 400
    except Exception as exc:
        g.metrics.update(upstream_status=getattr(exc, 'status_code', None), upstream_timeout=int('timeout' in type(exc).__name__.lower()))
        logging.exception('HTTP inference failed request_id=%s', req_id)
        return jsonify(error=f'Cloud analysis failed ({type(exc).__name__}). Check Render logs.', request_id=req_id), 502

@sock.route('/stream')
def stream(ws):
    session = uuid.uuid4().hex
    send_lock = threading.Lock()
    active = True
    busy = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1)
    latest = None
    last_text = ''
    def send(message):
        with send_lock:
            try:
                ws.send(json.dumps(message,ensure_ascii=False))
            except Exception:
                pass
    def job(mode, frame, question):
        nonlocal last_text
        try:
            text = analyze(mode,frame,question)
            if not text:
                text = 'I could not identify the content clearly.'
            last_text = text
            send({'type':'description','mode':mode,'text':text,'session_id':session})
        except Exception as exc:
            logging.exception('Inference failed')
            send({'type':'error','message':f'Analysis failed: {type(exc).__name__}: {exc}'})
        finally:
            busy.release()
    try:
        while active:
            raw = ws.receive()
            if raw is None:
                break
            if isinstance(raw,bytes):
                latest = 'data:image/jpeg;base64,'+base64.b64encode(raw).decode('ascii')
                continue
            try:
                msg = json.loads(raw)
            except (ValueError,TypeError):
                send({'type':'error','message':'Invalid JSON'})
                continue
            kind = msg.get('type')
            if kind == 'start':
                send({'type':'status','message':'Session started'})
                send({'type':'model_status','local_model':{'ready':bool(os.getenv('GROQ_API_KEY')),
                     'loading':False,'phase':'ready' if os.getenv('GROQ_API_KEY') else 'unavailable','error':''}})
            elif kind == 'frame':
                latest = msg.get('data') or latest
            elif kind in ('read','ask'):
                if not os.getenv('GROQ_API_KEY'):
                    send({'type':'error','message':'Server GROQ_API_KEY is not configured'})
                elif not busy.acquire(blocking=False):
                    send({'type':'error','message':'Previous request is still processing'})
                else:
                    executor.submit(job,kind,msg.get('frame') or latest,msg.get('question',''))
                    send({'type':'status','message':'Analyzing image…'})
            elif kind in ('guide','mode_change') and (kind == 'guide' or msg.get('mode') == 'guidance'):
                send({'type':'error','message':'Guide is not available over /stream. The mobile app uses POST /guide/reason.'})
            elif kind == 'repeat':
                if last_text:
                    send({'type':'description','text':last_text,'session_id':session})
            elif kind == 'stop':
                active = False
    finally:
        executor.shutdown(wait=False,cancel_futures=True)

if __name__ == '__main__':
    app.run(host='0.0.0.0',port=int(os.environ.get('PORT','8001')))
