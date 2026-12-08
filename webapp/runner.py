# Runs the full_pipeline_v2 pipeline on one photo, headless. The code is not copied: the code cells of notebooks/full_pipeline_v2.ipynb (setup, 1a to 1k) are run
# as they are, in one namespace, so a fix in the notebook is a fix here. Only the loop of section 2 is written out below (_WEB_SRC), for one photo and with file outputs.
import gc, json, math, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CELLS = ('461f6fb5', '7aa0c5bc', '6269a9e7', 'cb575ddc', '12041517', '839fb237', 'ec4e003e', 'f5090de5', 'fb7e81df', '6ead068e', 'c4a0a81b')   # same order as the notebook; the post-scan and the diagnostics are left out
NS = None

_WEB_SRC = r'''
import os
def _panel(fig, ax, path):   # one axes of the figure as its own picture, with its title
    fig.canvas.draw(); bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()); fig.savefig(path, bbox_inches=bb.expanded(1.02, 1.02), dpi=90)

AUTO_MIN, AUTO_RATIO = 1.5, 2.0   # a turned copy wins when its summed namer confidence is at least 1.5 and at least twice that of the photo as it is. Guesses.
def _auto_orient(photo, hint=None):
    """The photo may lie on its side or upside down (a phone with rotation lock, a browser that hands over the frame unrotated, a wrong sensor reading). The namer is run on the photo
    in its four turns; the turn in which it finds the most pieces wins. Returns the degrees clockwise the stored file was turned (0 = left as it was), and rewrites the file when it turns it."""
    bgr = cv2.cvtColor(T.load_photo(photo)[2], cv2.COLOR_RGB2BGR); counts = {}
    for deg, code in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE), (-90, cv2.ROTATE_90_COUNTERCLOCKWISE), (180, cv2.ROTATE_180)):
        r = NAMER(enhance(bgr if code is None else cv2.rotate(bgr, code)), imgsz=1024, conf=0.25, iou=0.5, agnostic_nms=True, verbose=False)[0]
        counts[deg] = 0.0 if r.masks is None else round(float(sum(float(p) for c, p in zip(r.boxes.cls, r.boxes.conf) if NAMER.names[int(c)].split('_', 1)[0] in DIMS)), 2)   # the sum of the namer's confidences: bricks look alike upside down, but the namer was trained on upright towers
    best = max(counts, key=lambda d: (counts[d], d == 0)); print(f'  orientation check (namer confidence summed per turn): {counts}, sensor hint {hint}')
    if best == 0 or counts[best] < AUTO_MIN or counts[best] < AUTO_RATIO * counts[0]: return 0
    if best in (90, -90) and hint: best = -90 if hint > 0 else 90   # a sideways tower can be turned either way and the namer scores both alike: the tilt sensor knows which side is up (+: world-up was to the right in the frame, turn counter-clockwise)
    full = cv2.imread(photo); full = cv2.rotate(full, {90: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}[best]); cv2.imwrite(photo, full, [cv2.IMWRITE_JPEG_QUALITY, 95]); print(f'  photo turned {best} degrees (it was lying on its side or upside down)'); return best

def _web_process(b, photo, outdir, hint=None, mask='birefnet'):
    import math, os, matplotlib.pyplot as plt
    import time; t0 = time.time(); turned = _auto_orient(photo, hint); PATH[b] = photo; cutter = CUTTERS['v3']
    im = T.load_photo(photo)[2]
    if mask == 'none':   # test run without the mask model: the mask is the whole frame, so the cutter and the namer see the photo with its background (the other steps of cutout still run)
        _fg = T.foreground; T.foreground = lambda im_, base_: np.ones(im_.shape[:2], np.uint8)
        try: m, cut = cutout(b, im, PIPES[PIPE])
        finally: T.foreground = _fg
    else: m, cut = cutout(b, im, PIPES[PIPE])
    t1 = time.time()   # t1 - t0: the mask (BiRefNet passes, normals)
    bricks, info, pf = to_bricks(cut, cutter, debug=False); t2 = time.time()   # t2 - t1: cutter, namer, solver, void pass, re-runs
    print(f'  timing: mask {t1 - t0:.1f} s, cutter+namer+solver {t2 - t1:.1f} s')
    ys, xs = np.where(~(cut >= 250).all(2))
    if not len(ys): raise RuntimeError('the mask found nothing: there is no tower in the photo')
    box = (slice(ys.min(), ys.max()), slice(xs.min(), xs.max())); crop = rgb(cut)[box]
    fig, ax = plt.subplots(1, 4, figsize=(28, 8)); a0, a, g, rb = ax; a0.imshow(im); a0.axis('off'); a.imshow(crop); a.axis('off')
    mh = m.copy(); hl = CUR.get('holes'); nh = 0
    if CUR.get('base_y'): mh[CUR['base_y']:] = 0
    if hl is not None and hl.shape == m.shape: mh[hl > 0] = 0; nh = int(((hl > 0) & (m > 0)).sum())
    for cn in cv2.findContours(mh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]: q = cn[:, 0]; a0.plot(np.r_[q[:, 0], q[:1, 0]], np.r_[q[:, 1], q[:1, 1]], color='dodgerblue', lw=1.6)
    for mk, bx, part, col, *how in info:
        for ct in cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]: a.plot(*(ct[:, 0] - [box[1].start, box[0].start]).T[:, [*range(len(ct)), 0]], color='red' if 'dropped' in how else 'lime' if part else 'orange', lw=1.5)
        a.text((bx[0] + bx[2]) / 2 - box[1].start, (bx[1] + bx[3]) / 2 - box[0].start, str(part or '?'), color='white', fontsize=8, ha='center', va='center', bbox=dict(fc='black', alpha=0.6, pad=1))
    ov = 0
    if bricks: ov = flat(g, bricks); R.to_ldr(bricks, os.path.join(outdir, 'result.ldr')); rebuild(rb, crop, bricks, pf['grid'], box[1].start, box[0].start, pf['rect'])
    else: g.axis('off'); rb.axis('off')
    a0.set_title('1. photo + mask outline (blue)'); a.set_title(f'2. {len(info)} cutter outlines (green named, orange unnamed, red dropped)'); g.set_title(f'3. flat grid, {ov} overlaps'); rb.set_title('4. 2D rebuild on the photo')
    for ax_, nm in ((a0, 'p1_mask'), (a, 'p2_outlines'), (g, 'p3_grid'), (rb, 'p4_rebuild')): _panel(fig, ax_, os.path.join(outdir, nm + '.png'))
    plt.close('all')
    h, w = cut.shape[:2]; x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()); persp = None
    if pf.get('rect'): vy = float(pf['rect'][1]); persp = abs(vy - y0) / max(abs(vy - y1), 1e-6)   # stud size at the top of the tower / at the bottom (it shrinks towards the vanishing row)
    return dict(outlines=len(info), named=sum(i[2] is not None for i in info), bricks=len(bricks), overlaps=int(ov), dropped=int(pf['dropped'] or 0), pitch=None if pf.get('pitch') is None else float(pf['pitch']),
                gain=float(EXPO['gain']), base_y=None if CUR.get('base_y') is None else int(CUR['base_y']), roll_deg=math.degrees(pf['grid'][6]) if pf.get('grid') else None, elev_deg=math.degrees(math.acos(min(1.0, pf['grid'][4] / (1.2 * pf['grid'][5])))) if pf.get('grid') else None,   # how far from above the view is, from how short the rows look (row height = 1.2 pitch x cos(elevation)); the solver fits it only between 0 and about 32 degrees
                persp=persp,
                auto_turn=turned, mask=mask, timing=dict(mask=round(t1 - t0, 1), solve=round(t2 - t1, 1), pictures=round(time.time() - t2, 1)), warn=[str(x) for x in (pf.get('warn') or [])], frame=[int(h), int(w)], tower_box=[x0, y0, x1, y1], hole_px=nh)
'''

def loaded(): return NS is not None

def load():
    """Run the notebook cells once (this loads the models: slow, a few minutes on the first photo)."""
    global NS
    if NS is not None: return NS
    os.chdir(ROOT); sys.path.insert(0, ROOT)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.show = lambda *a, **k: None   # the notebook's plt.show() would do nothing useful here
    nb = json.load(open(os.path.join(ROOT, 'notebooks', 'full_pipeline_v2.ipynb'), encoding='utf-8')); cells = {c['id']: c for c in nb['cells']}
    ns = {'__name__': 'pipeline'}
    for cid in CELLS: s = cells[cid]['source']; exec(compile(s if isinstance(s, str) else ''.join(s), f'<notebook cell {cid}>', 'exec'), ns)
    exec(compile(_WEB_SRC, '<webapp>', 'exec'), ns); NS = ns; return ns

def process(job_id, photo, outdir, hint=None, mask='birefnet'):
    """photo path -> result dict; writes result.ldr and the four pictures into outdir. One call at a time (the server has one worker)."""
    ns = load(); b = f'web_{job_id}.jpg'   # the mask cache is keyed by the photo name, so every job gets its own
    try: return ns['_web_process'](b, photo, outdir, hint, mask)
    finally:
        for k in ('_FGMEM', 'PROB'): ns.get(k, {}).clear() if hasattr(ns.get(k), 'clear') else None
        ns['PATH'].pop(b, None); ns['T'].RECT.pop(b, None)
        import matplotlib.pyplot as plt; plt.close('all'); gc.collect()
