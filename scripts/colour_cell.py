# 2i. COLOUR, no kNN. Run inside pipeline.ipynb with:  %run -i scripts/colour_cell.py   (-i = use the notebook's variables)
# (1) read a piece's colour from the eroded CORE of its mask, as the MODE of its pixels (not the median: shadow, glare and a neighbour's edge are minorities).
# (3) match it with one Gaussian per gallery colour (mean + covariance of the gallery's Lab values, Mahalanobis distance) instead of kNN, so "unknown colour" has a real cutoff.
# Prints old (2g: median + nearest) vs new per piece. Needs 2c, 0f5ff2aa and 2e (L, csv, MIN_PIECE) run first. No training.
FLOOR = 6.0    # Lab units: the gallery's per-colour spread is tiny (table photos, one lamp); this floor stops a real tower's lighting shift from looking 'far'
UNK = 4.0      # Mahalanobis distance above which the colour is 'unknown'. shortcut: not calibrated; check it on a piece whose colour is NOT in the gallery.
g3 = L.load_gallery(); sel3 = g3['color'] != ''; cn3 = {r['lego_id']: r['lego_name'] for r in csv.DictReader(open('data/lego_colors.csv'))}
CAL = {}
for c in np.unique(g3['color'][sel3]):
    x = g3['lab'][g3['color'] == c]; CAL[c] = (x.mean(0), np.linalg.inv(np.cov(x.T) + FLOOR ** 2 * np.eye(3)) if len(x) > 3 else np.eye(3) / FLOOR ** 2)

def core_colour(im, mask, bin_=6):
    """Mode of the Lab pixels in the eroded mask: the most common colour bin, then the median of the pixels in it."""
    m = cv2.erode(mask.astype(np.uint8), K3, iterations=3) > 0
    if m.sum() < 60: m = mask > 0
    lm = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[m].astype(np.float32); k = (lm // bin_).astype(np.int32); key = k[:, 0] * 10000 + k[:, 1] * 100 + k[:, 2]
    u, inv = np.unique(key, return_inverse=True); return np.median(lm[inv == np.bincount(inv).argmax()], 0)

def gauss_colour(lab3):
    d = {c: float(np.sqrt((lab3 - mu) @ P @ (lab3 - mu))) for c, (mu, P) in CAL.items()}; c = min(d, key=d.get)
    return (cn3.get(c, c) if d[c] <= UNK else 'unknown'), d[c], cn3.get(c, c)

def old_colour(lab3):   # 2g's rule: nearest gallery entry
    return cn3.get(g3['color'][sel3][np.linalg.norm(g3['lab'][sel3] - lab3, axis=1).argmin()], '?')

for f in sorted(glob.glob('real/*.[jJpP][pPnN]*[gG]')):
    base = os.path.basename(f); name = os.path.splitext(base)[0].replace(' ', '_')
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); im = cv2.resize(im, (1000, int(1000 * im.shape[0] / im.shape[1]))); fg = foreground_v2(im, RECT.get(base, RECT['default']))
    lab, _ = separate_v2(im, fg); pred = cleanup(lab); rows, boxes, cores, meds = [], [], [], []
    for i in range(1, pred.max() + 1):
        m = pred == i
        if m.sum() < MIN_PIECE: continue
        lm = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[cv2.erode(m.astype(np.uint8), K3, iterations=3) > 0]; med = np.median(lm, 0) if len(lm) > 30 else core_colour(im, m)
        cores.append(core_colour(im, m)); meds.append(med); yy, xx = np.where(m); boxes.append((xx.mean(), yy.mean()))
    # white balance: pieces that are clearly White (light, nearest = White) show the lamp's colour cast; shift a,b of every piece by the gap to the gallery's White
    W = CAL['1'][0] if '1' in CAL else None; shift = np.zeros(3)
    if W is not None:
        wp = [c for c in cores if c[0] > 65 and gauss_colour(c)[2] == cn3.get('1', '1') and np.linalg.norm(c[1:] - W[1:]) < 25]
        if len(wp) >= 2: shift[1:] = np.clip(W[1:] - np.median(wp, 0)[1:], -12, 12)
    for c, med in zip(cores, meds): new, d, near = gauss_colour(c + shift); rows.append((new, d, near, old_colour(med)))
    diff = sum(1 for r in rows if r[0] != r[3]); print(f'{base}: {len(rows)} pieces | white-balance shift a,b = {shift[1]:+.1f},{shift[2]:+.1f} | colour changed vs old on {diff} | unknown colour: {sum(r[0] == "unknown" for r in rows)}')
    over = im.copy(); over[cv2.morphologyEx(pred.astype(np.float32), cv2.MORPH_GRADIENT, K3) > 0] = (255, 0, 0)
    ys_, xs_ = np.where(fg); y0, y1, x0, x1 = max(ys_.min() - 10, 0), ys_.max() + 10, max(xs_.min() - 10, 0), xs_.max() + 10
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(22, 14), gridspec_kw={'width_ratios': [3, 1.3]}); ax.imshow(over[y0:y1, x0:x1]); ax.axis('off'); tx.axis('off')
    for n, (cx, cy) in enumerate(boxes, 1): ax.text(cx - x0, cy - y0, str(n), color='white', fontsize=16, fontweight='bold', ha='center', va='center', bbox=dict(boxstyle='circle,pad=0.25', fc='black', ec='white'))
    for n, (new, d, near, old) in enumerate(rows, 1): tx.text(0, 1 - n * 0.9 / max(len(rows), 1), f'{n:>2}  {new:<22} d={d:4.1f}  (nearest {near}; old: {old})', fontsize=12, family='monospace', va='top', color='gray' if new == 'unknown' else 'red' if new != old else 'green', transform=tx.transAxes)
    ax.set_title(f'{base}: colour by core mode + Gaussian per colour'); tx.set_title('new colour | distance | old (red = changed)'); plt.tight_layout(); fig.savefig(f'output/{name}_colour.png', dpi=80, bbox_inches='tight'); plt.show()
