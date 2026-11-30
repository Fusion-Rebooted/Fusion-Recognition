# A second opinion on a piece's COLOUR from its own pixels. The namer (a segmenter) names part + colour together and, on real photos, mixes up grey, tan and brown under warm or dark light
# (it called a grey slope brown at 0.87). Here a tiny classifier reads only the colour of the piece (median Lab of its eroded mask) and of the whole tower (so a colour cast can be told
# from a colour), trained on the digital training scenes, which already have random casts, flash, shadows, noise and JPEG. It only chooses among the colours the PART comes in.
# Train: `python colour_fix.py` (seconds, CPU). Used by tower_3d.name_pieces; scored in notebooks/diagnose.ipynb section 6.
import os, sys, glob, csv, collections
import cv2, numpy as np, torch

W_, H_ = 1024, 768
PATH = 'data/colour_clf.pt'
COLOURS = sorted({r['color'] for r in csv.DictReader(open('data/element_map.csv', encoding='utf-8')) if r['color'] and not r['color'].startswith(' ')})   # 8 colour names

def _lab(im_rgb): l = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2LAB).astype(np.float32); l[..., 0] *= 100 / 255; l[..., 1:] -= 128; return l

def features(im_rgb, masks):
    """-> (N, 9): per piece [L, a, b of the piece, L, a, b of the whole tower (all pieces together), piece minus tower]. Piece colour = median of the mask eroded by 4 px (edges, shadows and studs trimmed)."""
    L = _lab(im_rgb); un = np.any(masks, 0) if len(masks) else np.zeros(L.shape[:2], bool); ctx = np.median(L[un], axis=0) if un.any() else np.zeros(3, np.float32); out = []
    for m in masks:
        e = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; e = e if e.sum() > 30 else m; p = np.median(L[e], axis=0); out.append(np.r_[p, ctx, p - ctx])
    return np.array(out, np.float32).reshape(-1, 9)

def _net(): return torch.nn.Sequential(torch.nn.Linear(9, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, len(COLOURS)))

def scene_pieces(img_path, lbl_path, names):
    """(features, colour index, part) for every brick of one digital scene (YOLO-seg labels; class names are 'part_Colour')."""
    im = cv2.imread(img_path)[..., ::-1].copy(); ms, ys, ps = [], [], []
    for l in open(lbl_path).read().split('\n'):
        if not l.strip(): continue
        v = l.split(); part, col = names[int(v[0])].split('_', 1)
        if col not in COLOURS: continue
        p = (np.array(v[1:], float).reshape(-1, 2) * [W_, H_]).astype(np.int32); m = np.zeros((H_, W_), np.uint8); cv2.fillPoly(m, [p], 1); ms.append(m > 0); ys.append(COLOURS.index(col)); ps.append(part)
    return (features(im, ms) if ms else np.zeros((0, 9), np.float32)), ys, ps

def build(split, names):
    X, Y, P = [], [], []
    for f in sorted(glob.glob(f'yolo_digital_named/{split}/images/*.jpg')):
        x, y, p = scene_pieces(f, f.replace('/images/', '/labels/')[:-4] + '.txt', names); X.append(x); Y += y; P += p
    return np.concatenate(X), np.array(Y), np.array(P)

def train(epochs=60):
    import yaml
    names = [yaml.safe_load(open('yolo_digital_named/data.yaml'))['names'][i] for i in range(44)]
    Xt, Yt, _ = build('train', names); Xv, Yv, Pv = build('val', names); mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    net = _net(); opt = torch.optim.Adam(net.parameters(), 3e-3); xt, yt = torch.tensor((Xt - mu) / sd), torch.tensor(Yt); torch.manual_seed(0)
    for ep in range(epochs):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 512): idx = perm[i:i + 512]; opt.zero_grad(); torch.nn.functional.cross_entropy(net(xt[idx]), yt[idx]).backward(); opt.step()
    torch.save(dict(net=net.state_dict(), mu=mu, sd=sd), PATH)
    with torch.no_grad(): acc = (net(torch.tensor((Xv - mu) / sd)).argmax(1).numpy() == Yv).mean()
    print(f'{len(Xt)} training pieces, {len(Xv)} validation pieces; colour right on validation (all 8 colours, no part knowledge): {acc:.1%}  -> {PATH}')

_cache = {}
def probs(im_rgb, masks):
    """(N, 8) colour probabilities for these piece masks."""
    if not _cache: d = torch.load(PATH, weights_only=False); n = _net(); n.load_state_dict(d['net']); _cache.update(net=n.eval(), mu=d['mu'], sd=d['sd'])
    with torch.no_grad(): return torch.softmax(_cache['net'](torch.tensor((features(im_rgb, masks) - _cache['mu']) / _cache['sd'])), 1).numpy()

def choose(p, allowed):
    """Best colour among `allowed` (a set of colour names). -> (colour name, its probability renormalised over the allowed colours)."""
    idx = [COLOURS.index(c) for c in allowed if c in COLOURS]
    if not idx: return None, 0.
    q = p[idx] / max(p[idx].sum(), 1e-9); k = int(q.argmax()); return COLOURS[idx[k]], float(q[k])

if __name__ == '__main__': train()
