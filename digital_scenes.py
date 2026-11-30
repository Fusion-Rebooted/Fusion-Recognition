# Digital tower scenes for training a segmenter: random valid one-stud LDraw walls, rendered with a phone-like camera onto real table photos
# plus a dark keyboard band, with shadow, warm cast, blur, noise and JPEG. Every visible brick gets its exact outline and a class.
# Used by notebooks/digital_namer.ipynb (the same scene recipe as notebooks/digital_cutter.ipynb, whose single class is 'brick').
import os, csv
import cv2, numpy as np
import ldraw_render as R

W_, H_ = 1024, 768   # same 4:3 frame as the real photos

class Scenes:
    """mode 'part': class = part number. mode 'element': class = part + colour (one per row of data/element_map.csv that the LDraw library has).
    .names = class names for data.yaml, .info = (part, colour name or None) per class, .cls = brick key -> class index."""
    def __init__(self, mode='part'):
        assert mode in ('part', 'element'), mode
        ld = {r['bricklink_name']: int(r['ldraw_code']) for r in csv.DictReader(open('data/lego_colors.csv', encoding='utf-8'))}
        self.merge_window = False   # True: a window frame (60594) and the panes (60607) touching it become ONE labelled block (the cutter notebooks)
        self.mode, self.parts, elems, self.mono = mode, [], [], 0.0  # mono: chance of a one-colour tower (see ldraw_render.make_tower)
        for r in csv.DictReader(open('data/element_map.csv', encoding='utf-8')):
            try: R.flatten(r['part_num'] + '.dat'); self.parts.append((r['part_num'], ld[r['color']])); elems.append((r['part_num'], r['color']))   # 6178pr0002 is not in LDraw
            except (FileNotFoundError, KeyError): pass
        if mode == 'part': keys = sorted({p for p, _ in self.parts}); self.info = [(p, None) for p in keys]; self.cls = {p: i for i, p in enumerate(keys)}; self.names = keys
        else: self.info = elems; self.cls = {k: i for i, k in enumerate(self.parts)}; self.names = [f'{p}_{c}' for p, c in elems]
        allb = list(csv.DictReader(open('data/boxes.csv')))
        self.boxes = [r for r in allb if os.path.exists('cache1024/' + r['path'])]   # 159 photos (part 2449) have no 1024 px copy

    def key(self, b): return b['part'] if self.mode == 'part' else (b['part'], int(b['color']))

    def background(self, rng):
        r = self.boxes[int(rng.integers(len(self.boxes)))]; im = cv2.imread('cache1024/' + r['path']); k = 1024 / 4032   # boxes.csv is in the 4032 px photo frame
        x0, y0, x1, y1 = (float(r[c]) * k for c in ('x0', 'y0', 'x1', 'y1'))
        for _ in range(30):   # a patch that avoids the photo's own brick
            s = int(rng.integers(260, 700)); sh = int(s * 0.75); y, x = int(rng.integers(0, 768 - sh + 1)), int(rng.integers(0, 1024 - s + 1))
            if x + s < x0 or x > x1 or y + sh < y0 or y > y1: break
        else: s, sh, y, x = 260, 195, 0, 0   # fallback, may contain the brick (rare)
        bg = cv2.resize(im[y:y + sh, x:x + s], (W_, H_))
        if rng.random() < 0.6:   # dark keyboard / desk band at the top, like the real photos
            h = int(rng.uniform(0.25, 0.5) * H_); band = np.full((h, W_, 3), int(rng.integers(20, 80)), np.uint8)
            for yy in range(0, h, 46):
                for xx in range(0, W_, 46):
                    if rng.random() < 0.8: v = int(rng.integers(30, 150)); cv2.rectangle(band, (xx + 3, yy + 3), (xx + 40, yy + 40), (v, v, v + int(rng.integers(0, 30))), -1)
            bg[:h] = cv2.GaussianBlur(band, (0, 0), 1.5)
        return bg

    def scene(self, rng):
        """-> (BGR image 1024x768, YOLO-seg label lines 'class x1 y1 x2 y2 ...')."""
        def render(plate):
            tower = R.make_tower(self.parts, rng, plate=plate, mono=self.mono)
            return tower, *R.render_scene(tower, size=700, rng=rng, zoom=float(rng.uniform(0.75, 0.95)), el=float(rng.uniform(0.05, 0.6)))
        try: tower, rgba, ids = render(bool(rng.random() < 0.5))
        except Exception: tower, rgba, ids = render(False)   # no 3028 plate file: plain wall
        ys, xs = np.where(rgba[..., 3] > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; rgba, ids = rgba[y0:y1, x0:x1], ids[y0:y1, x0:x1]
        f = min(rng.uniform(300, 620) / rgba.shape[1], 700 / rgba.shape[0])
        rgba = cv2.resize(rgba, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); ids = cv2.resize(ids, (rgba.shape[1], rgba.shape[0]), interpolation=cv2.INTER_NEAREST); h, w = ids.shape
        X, Y = int(np.clip(int(rng.uniform(0.3, 0.65) * W_) - w // 2, 0, W_ - w)), int(np.clip(int(rng.uniform(0.62, 0.95) * H_) - h, 0, H_ - h))
        a = (rgba[..., 3:] / 255.).astype(np.float32); t = 255 * (rgba[..., :3][..., ::-1].astype(np.float32) / 255) ** rng.uniform(0.8, 1.6) * np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.8, 1.0), h)[:, None, None]
        bg = self.background(rng).astype(np.float32); sh = np.zeros((H_, W_), np.float32); sh[Y:Y + h, X:X + w] = a[..., 0]
        sh = cv2.GaussianBlur(cv2.warpAffine(sh, np.float32([[1, 0, rng.integers(5, 40)], [0, 1, rng.integers(10, 40)]]), (W_, H_)), (0, 0), 15); bg *= 1 - 0.5 * sh[..., None]   # cast shadow on the table
        bg[Y:Y + h, X:X + w] = a * t + (1 - a) * bg[Y:Y + h, X:X + w]
        # ranges widened after notebooks/diagnose.ipynb section 5: the namer fell from 95% to 72% found at noise 12, and gave 8 extra pieces per scene under a cool cast; flash and glare were never trained
        img = bg * rng.uniform(0.5, 1.4) * rng.uniform(0.75, 1.25, 3)   # BGR: any colour cast, warm or cool
        if rng.random() < 0.25:   # phone flash: bright centre, dark edges
            yy, xx = np.mgrid[:H_, :W_]; cx, cy = rng.uniform(0.3, 0.7) * W_, rng.uniform(0.3, 0.7) * H_; d2 = ((xx - cx) / W_) ** 2 + ((yy - cy) / H_) ** 2; img = img * (rng.uniform(0.25, 0.5) + rng.uniform(0.8, 1.4) * np.exp(-d2 / rng.uniform(0.05, 0.15)))[..., None]
        if rng.random() < 0.25:   # glare: soft bright blobs
            g = np.zeros((H_, W_), np.float32)
            for _ in range(int(rng.integers(1, 4))): cv2.circle(g, (int(rng.integers(100, W_ - 100)), int(rng.integers(100, H_ - 100))), int(rng.integers(10, 45)), 1., -1)
            img = img + rng.uniform(80, 200) * cv2.GaussianBlur(g, (0, 0), 25)[..., None]
        img = np.clip(img, 0, 255)
        if rng.random() < 0.7: img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.4, 2.0)))
        img = np.clip(img + rng.normal(0, rng.uniform(0, 18), img.shape), 0, 255).astype(np.uint8)
        img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 90))])[1], 1)
        full = np.zeros((H_, W_), np.int32); full[Y:Y + h, X:X + w] = ids; lines = []
        if self.merge_window:   # a pane's pixels take the id of the frame it touches; the pane then has no mask left and is skipped below
            frames = [n for n in np.unique(ids)[1:] if tower[n - 1]['part'] == '60594']
            for n in np.unique(ids)[1:]:
                if tower[n - 1]['part'] != '60607': continue
                near = cv2.dilate((full == n).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; hit = [f for f in frames if (near & (full == f)).any()]
                if hit: full[full == n] = hit[0]
        for n in np.unique(ids)[1:]:
            k = self.key(tower[n - 1])
            if k not in self.cls: continue   # the 3028 base plate is not a brick to cut
            m = (full == n).astype(np.uint8)
            if m.sum() < 300: continue
            c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea); c = cv2.approxPolyDP(c, 1.2, True)[:, 0]
            if len(c) >= 3: lines.append(f'{self.cls[k]} ' + ' '.join(f'{px / W_:.5f} {py / H_:.5f}' for px, py in c))
        return img, lines
