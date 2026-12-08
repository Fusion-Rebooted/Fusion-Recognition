# The tower web app, on your local network.   .venv/bin/python webapp/server.py [--https] [--port 8000]
# The phone uploads a photo; this PC runs the pipeline (one photo at a time, in a queue); the phone shows the result, tips and a 3D model you can turn.
# Everything is stored in webapp_data/<job id>/ (photo, result.ldr, pictures, job.json with the tips and your note), so the history survives a restart.
# --https: needed for the LIVE camera guide and the tilt sensor on the phone (browsers allow them only on HTTPS). A self-signed certificate is made with openssl on the first start; the phone shows a warning once, accept it.
import http.server, json, os, queue, re, shutil, socket, ssl, subprocess, sys, threading, time, traceback, urllib.parse
import cv2, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tips
DATA = os.path.join(ROOT, 'webapp_data'); STATIC = os.path.join(HERE, 'static'); MAX_UPLOAD = 40 * 1024 * 1024; MAX_QUEUE = 10   # photos waiting at most: more uploads are refused (429) so nobody can fill the disk and keep the PC busy for hours
ID_RE = re.compile(r'^\d{8}-\d{6}-\d{3}$'); Q = queue.Queue(); LOCK = threading.RLock()   # re-entrant: update_job holds it while put_job takes it again
MAP = {'/ldraw/': os.path.join(ROOT, 'ldraw'), '/data/': DATA, '/': STATIC}   # URL prefix -> folder. Nothing else in the repo is reachable.

def jdir(i): return os.path.join(DATA, i)
def get_job(i):
    try: return json.load(open(os.path.join(jdir(i), 'job.json'), encoding='utf-8'))
    except (OSError, ValueError): return None
def put_job(j):
    with LOCK:
        if not os.path.isdir(jdir(j['id'])): return   # deleted meanwhile
        tmp = os.path.join(jdir(j['id']), 'job.tmp'); json.dump(j, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(tmp, os.path.join(jdir(j['id']), 'job.json'))
def update_job(i, **kw):   # read, change, write as one step under the lock: the worker and the request handlers both write job.json, and two read-then-write steps used to overwrite each other (a note saved while a photo ran froze it on "running")
    with LOCK:
        j = get_job(i)
        if j is None: return None
        j.update(kw); put_job(j); return j
def save_thumb(i, img):   # the small picture of the history list; returns (width, height) of the photo
    h, w = img.shape[:2]; cv2.imwrite(os.path.join(jdir(i), 'thumb.jpg'), cv2.resize(img, (240, max(1, int(240 * h / w))))); return w, h
def summary(j): return {k: j.get(k) for k in ('id', 'created', 'name', 'status', 'stage', 'note')} | {'bricks': (j.get('result') or {}).get('bricks'), 'seconds': j.get('seconds')}

def worker():
    while True:
        i = Q.get(); j = get_job(i)
        if not j or j['status'] != 'queued': continue   # deleted or taken out of the queue while it waited (or a second entry of a job that already ran)
        try:
            import runner
            if not runner.loaded(): update_job(i, status='loading', stage='loading the models (the first photo only, a few minutes)')
            runner.load(); update_job(i, status='running', stage='running the pipeline', error=None); t0 = time.time()
            try: mt = json.loads((get_job(i) or {}).get('meta') or '{}')
            except ValueError: mt = {}
            roll = mt.get('roll'); hint = None if roll is None or mt.get('turn') or abs(roll) < 45 else (1 if roll > 0 else -1)   # the page's sensor reading, when it did not turn the frame itself
            res = runner.process(i, os.path.join(jdir(i), 'photo.jpg'), jdir(i), hint, j.get('mask', 'birefnet'))
            if res.get('auto_turn'): img = cv2.imdecode(np.fromfile(os.path.join(jdir(i), 'photo.jpg'), np.uint8), cv2.IMREAD_COLOR); w, h = save_thumb(i, img); update_job(i, size=[w, h], pre_tips=tips.pre_tips(img))   # the stored photo was turned: its thumbnail, size and photo tips follow
            update_job(i, status='done', stage='done', result=res, tips=tips.post_tips(res), seconds=round(time.time() - t0, 1))
        except Exception:
            err = traceback.format_exc(); print(err, file=sys.stderr)
            try: update_job(i, status='error', stage='failed', error=err)
            except OSError: traceback.print_exc()   # a full disk must not kill the worker thread: the queue would stop for good
        if get_job(i) is None: shutil.rmtree(jdir(i), ignore_errors=True)   # deleted while it ran: remove what the run wrote

def new_job(data, name, meta='', mask='birefnet'):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError('could not read the picture (HEIC? choose "most compatible" in the camera settings, or send a JPEG)')
    t = time.time(); i = time.strftime('%Y%m%d-%H%M%S', time.localtime(t)) + f'-{int(t * 1000) % 1000:03d}'; os.makedirs(jdir(i))
    open(os.path.join(jdir(i), 'photo.jpg'), 'wb').write(data)   # the bytes as sent (a JPEG from the phone: full size, with its EXIF)
    w, h = save_thumb(i, img)
    j = dict(id=i, created=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t)), name=re.sub(r'[^\w .-]', '_', name)[:60] or 'photo', status='queued', stage=f'waiting ({Q.qsize()} ahead)', note='', meta=meta[:400], mask=mask if mask in ('birefnet', 'none') else 'birefnet', pre_tips=tips.pre_tips(img), size=[w, h], result=None, tips=[], error=None)
    put_job(j); Q.put(i); return j

class H(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        p = urllib.parse.unquote(urllib.parse.urlparse(path).path)
        for pre, folder in sorted(MAP.items(), key=lambda t: -len(t[0])):
            if p.startswith(pre):
                f = os.path.realpath(os.path.join(folder, p[len(pre):] or 'index.html'))
                return f if f == os.path.realpath(folder) or f.startswith(os.path.realpath(folder) + os.sep) else os.path.join(STATIC, '404')   # a path that climbs out of its folder gets nothing
        return os.path.join(STATIC, '404')
    def list_directory(self, path): self.send_error(404); return None   # no folder listings (they would show every job)
    def reply(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)
    def body(self):
        n = int(self.headers.get('Content-Length') or 0)
        if n > MAX_UPLOAD: raise ValueError(f'too big (over {MAX_UPLOAD >> 20} MB)')
        return self.rfile.read(n)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); p = u.path
        if p == '/api/jobs': return self.reply([summary(j) for j in sorted((get_job(i) for i in os.listdir(DATA) if ID_RE.match(i)), key=lambda j: j['id'] if j else '', reverse=True) if j])
        m = re.match(r'^/api/job/([\d-]+)$', p)
        if m: j = get_job(m.group(1)) if ID_RE.match(m.group(1)) else None; return self.reply(j) if j else self.reply({'error': 'no such job'}, 404)
        if p == '/api/health': return self.reply({'queue': Q.qsize(), 'models_loaded': __import__('runner').loaded()})
        super().do_GET()
    def do_POST(self):
        u = urllib.parse.urlparse(self.path); p = u.path
        try:
            if p == '/api/upload' and Q.qsize() >= MAX_QUEUE: return self.reply({'error': f'{Q.qsize()} photos are already waiting, try again in a few minutes'}, 429)
            if p == '/api/upload': return self.reply(summary(new_job(self.body(), urllib.parse.parse_qs(u.query).get('name', ['photo'])[0], urllib.parse.parse_qs(u.query).get('meta', [''])[0], urllib.parse.parse_qs(u.query).get('mask', ['birefnet'])[0])))
            m = re.match(r'^/api/job/([\d-]+)/(note|rerun|delete|rotate|dequeue)$', p); i = m.group(1) if m and ID_RE.match(m.group(1)) else None
            if not i: return self.reply({'error': 'no such job'}, 404)
            body = json.loads(self.body() or b'{}'); act = m.group(2)   # read the request before taking the lock, so a slow phone cannot hold up the worker
            with LOCK:   # the status check and the change are one step: nothing can finish or start in between
                j = get_job(i)
                if not j: return self.reply({'error': 'no such job'}, 404)
                busy = j['status'] in ('queued', 'loading', 'running')
                if act == 'note': j = update_job(i, note=str(body.get('note', ''))[:2000])
                elif act == 'rotate':   # a sideways photo: turn the stored photo (deg: 90 clockwise, -90 counter-clockwise, 180) and run it again
                    if busy: return self.reply({'error': 'wait until it is done'}, 409)
                    code = {90: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_COUNTERCLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}.get(int(body.get('deg', 0)))
                    if code is None: raise ValueError('deg must be 90, -90 or 180')
                    f = os.path.join(jdir(i), 'photo.jpg'); img = cv2.rotate(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR), code); cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 95])   # the turn is baked in (the rewritten file has no EXIF)
                    w, h = save_thumb(i, img)
                    j = update_job(i, size=[w, h], pre_tips=tips.pre_tips(img), status='queued', stage=f'waiting ({Q.qsize()} ahead)', result=None, tips=[], error=None); Q.put(i)
                elif act == 'dequeue':   # take a waiting photo out of the queue; the photo stays and can be run again
                    if j['status'] != 'queued': return self.reply({'error': f'it is not waiting (it is {j["status"]}); a photo that is already running cannot be stopped, but you can delete it'}, 409)
                    j = update_job(i, status='cancelled', stage='taken out of the queue')
                elif act == 'rerun':
                    if busy: return self.reply({'error': 'already running'}, 409)
                    j = update_job(i, status='queued', stage=f'waiting ({Q.qsize()} ahead)', result=None, tips=[], error=None, mask=body['mask'] if body.get('mask') in ('birefnet', 'none') else j.get('mask', 'birefnet')); Q.put(i)   # a rerun may switch the mask model off or on
                else:
                    shutil.rmtree(jdir(i), ignore_errors=True); return self.reply({'deleted': i})   # also while it runs: the step in progress cannot be stopped, but its result is thrown away (the worker finds the job gone)
            return self.reply(summary(j))
        except ValueError as e: self.reply({'error': str(e)}, 400)
        except Exception: traceback.print_exc(); self.reply({'error': 'server error, see the console'}, 500)
    def log_message(self, fmt, *a):
        if '/api/job' not in self.path: super().log_message(fmt, *a)   # the page polls a running job every 2 s: keep the console readable

def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(('10.255.255.255', 1)); return s.getsockname()[0]   # this PC's address on the wifi (no packet is sent)
    except OSError: return '127.0.0.1'

def main():
    port = int(sys.argv[sys.argv.index('--port') + 1]) if '--port' in sys.argv else 8000; https = '--https' in sys.argv; ip = lan_ip(); os.makedirs(DATA, exist_ok=True)
    for i in sorted(os.listdir(DATA)):   # after a restart: unfinished jobs go back in the queue ('running' was cut off, so it starts again)
        j = get_job(i) if ID_RE.match(i) else None
        if j and j['status'] in ('queued', 'loading', 'running'): j.update(status='queued', stage='waiting (restart)'); put_job(j); Q.put(i)
    threading.Thread(target=worker, daemon=True).start()
    srv = http.server.ThreadingHTTPServer(('0.0.0.0', port), H)
    if https:
        crt, key = os.path.join(HERE, 'cert.pem'), os.path.join(HERE, 'key.pem')
        if not (os.path.exists(crt) and os.path.exists(key)):
            subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', key, '-out', crt, '-days', '365', '-subj', '/CN=tower', '-addext', f'subjectAltName=IP:{ip},IP:127.0.0.1'], check=True, capture_output=True)
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(crt, key); srv.socket = c.wrap_socket(srv.socket, server_side=True, do_handshake_on_connect=False)   # the handshake then runs in each request's own thread: a browser that connects and says nothing (a pre-connect) used to block the whole server inside accept()
    sch = 'https' if https else 'http'
    print(f'open on the phone (same wifi): {sch}://{ip}:{port}   |   on this PC: {sch}://127.0.0.1:{port}\n' + ('' if https else 'no live camera guide without --https (the file-based camera and everything else works)\n') + 'the first photo loads the models (a few minutes); one photo is processed at a time')
    try: srv.serve_forever()
    except KeyboardInterrupt: print('stopped')

if __name__ == '__main__': main()
