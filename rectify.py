# Make a photo of a flat wall face the camera, from the wall's own lines (no plate, no marker): brick seams are vertical, brick rows are level.
# Find the two vanishing points (where the seams / the rows would meet), turn them into the wall's two axes, and undo the camera turn with a homography.
# Used by notebooks/rectify.ipynb. Works in coordinates centred on the picture and scaled by half its long side (so f = 1.5 is a typical phone, about 65 degrees).
import numpy as np, cv2

def _segments(im, fg, min_len=30):
    """Straight edge segments (x1, y1, x2, y2) that lie on the tower (fg mask, grown a little)."""
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    try:
        s = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(g)[0]; segs = np.asarray(s, float).reshape(-1, 4) if s is not None else np.zeros((0, 4))   # (N,1,4) in OpenCV 4, (N,4) in 5
    except (AttributeError, cv2.error):   # no LSD in this OpenCV build
        hl = cv2.HoughLinesP(cv2.Canny(g, 50, 150), 1, np.pi / 360, 60, minLineLength=min_len, maxLineGap=5); segs = hl[:, 0, :].astype(float) if hl is not None else np.zeros((0, 4))
    if not len(segs): return segs.reshape(0, 4)
    near = cv2.dilate((fg > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0; ok = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) >= min_len
    for a, b in ((0, 1), (2, 3)): ok &= near[np.clip(segs[:, b].astype(int), 0, g.shape[0] - 1), np.clip(segs[:, a].astype(int), 0, g.shape[1] - 1)]
    return segs[ok]

def _vp(q, rng, iters=1000, tol=np.radians(1.5)):
    """Vanishing point of the segments q (normalised coordinates) by RANSAC: -> (unit homogeneous point (x, y, w), share of the segment length that agrees).
    w near 0 = the lines are parallel in the picture (the point is at infinity, x, y is their direction)."""
    p1, p2 = q[:, :2], q[:, 2:]; d = p2 - p1; L = np.hypot(*d.T); d = d / L[:, None]; mid = (p1 + p2) / 2
    lines = np.cross(np.c_[p1, np.ones(len(q))], np.c_[p2, np.ones(len(q))]); lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    def inl(v):   # a segment agrees if it points from its middle toward v (or along v's direction when v is at infinity)
        dv = v[:2][None] - v[2] * mid; dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-12)
        return np.abs(dv[:, 0] * d[:, 1] - dv[:, 1] * d[:, 0]) < np.sin(tol)
    best, bw = None, 0
    for _ in range(iters):
        a, b = rng.choice(len(q), 2, replace=False); v = np.cross(lines[a], lines[b]); n = np.linalg.norm(v)
        if n < 1e-9: continue
        m = inl(v / n); w = L[m].sum()
        if w > bw: best, bw = m, w
    if best is None: return None, 0.
    for _ in range(3):   # refine on the agreeing segments
        v = np.linalg.svd(lines[best] * L[best, None])[2][-1]; new = inl(v)
        if new.sum() < 2: break
        best = new
    return v, float(L[best].sum() / L.sum())

def rectify(im, fg, seed=0, default_f=1.5, share_min=0.15):
    """-> (rectified picture, rectified fg mask, info). info: H (pixel homography, picture -> rectified), size (w, h), f, conf (0 = nothing found, the picture is returned as it was),
    shares (agreeing length share for the row family and the seam family), n (segments used)."""
    h, w = im.shape[:2]; S = max(h, w) / 2; c = np.array([w / 2, h / 2]); info = dict(conf=0., f=default_f, n=0, H=np.eye(3), size=(w, h), shares=(0., 0.))
    segs = _segments(im, fg); info['n'] = len(segs)
    if len(segs) < 12: return im, fg, info
    q = np.c_[(segs[:, :2] - c) / S, (segs[:, 2:] - c) / S]; ang = np.arctan2(q[:, 3] - q[:, 1], q[:, 2] - q[:, 0]) % np.pi
    vert = np.abs(ang - np.pi / 2) < np.radians(30); hor = ~vert & (np.minimum(ang, np.pi - ang) < np.radians(30)); rng = np.random.default_rng(seed); got = []   # 30 degrees: slope edges (45 and steeper) stay out
    for m, ideal in ((hor, (1., 0., 0.)), (vert, (0., 1., 0.))):   # rows, then seams; a family with too little evidence stays ideal (no correction for that axis)
        v, share = _vp(q[m], rng) if m.sum() >= 6 else (None, 0.)
        if v is not None and share >= share_min:   # a phone is held roughly upright: at the picture centre the rows must lie within 22 degrees of level, the seams within 22 of upright
            a = np.degrees(np.arctan2(v[1], v[0])) % 180
            if (min(a, 180 - a) if ideal[0] else abs(a - 90)) > 22: v, share = None, 0.
        got.append((np.array(ideal) if v is None or share < share_min else v, share if v is not None and share >= share_min else 0.))
    (v1, s1), (v2, s2) = got; info['shares'] = (s1, s2)
    f = default_f; fin = lambda v: abs(v[2]) > 0.02 * np.hypot(v[0], v[1])
    if fin(v1) and fin(v2):   # both points finite and the axes are at right angles: that fixes the focal length
        f2 = -(v1[0] * v2[0] + v1[1] * v2[1]) / (v1[2] * v2[2])
        if f2 > 0 and 0.6 < np.sqrt(f2) < 4: f = float(np.sqrt(f2))
    a1, a2 = np.array([v1[0] / f, v1[1] / f, v1[2]]), np.array([v2[0] / f, v2[1] / f, v2[2]]); a1 /= np.linalg.norm(a1); a2 /= np.linalg.norm(a2)
    a1 = a1 if a1[0] >= 0 else -a1; a2 = a2 if a2[1] >= 0 else -a2   # rows point right, seams point down
    a2 = a2 - (a1 @ a2) * a1; a2 /= np.linalg.norm(a2); Rm = np.stack([a1, a2, np.cross(a1, a2)])   # the wall's axes in camera coordinates
    K = np.diag([f, f, 1.]); N = np.array([[1 / S, 0, -c[0] / S], [0, 1 / S, -c[1] / S], [0, 0, 1]]); Hp = np.linalg.inv(N) @ K @ Rm @ np.linalg.inv(K) @ N   # turn the camera to face the wall
    ys, xs = np.where(fg > 0); mg = 0.08 * max(np.ptp(xs), np.ptp(ys)); box = np.float32([[xs.min() - mg, ys.min() - mg], [xs.max() + mg, ys.min() - mg], [xs.max() + mg, ys.max() + mg], [xs.min() - mg, ys.max() + mg]])
    wc = cv2.perspectiveTransform(box[None], Hp)[0]
    if not np.isfinite(wc).all(): return im, fg, info
    (x0, y0), (x1, y1) = wc.min(0), wc.max(0); sc = np.clip((box[1, 0] - box[0, 0]) / max(x1 - x0, 1), 0.2, 5); size = (int(np.ceil(sc * (x1 - x0))), int(np.ceil(sc * (y1 - y0))))
    if max(size) > 2500 or min(size) < 50: return im, fg, info   # the turn is too big to trust
    Hout = np.array([[sc, 0, -sc * x0], [0, sc, -sc * y0], [0, 0, 1]]) @ Hp; info.update(H=Hout, size=size, f=f, conf=min(s1, s2) if min(s1, s2) > 0 else max(s1, s2) / 2)
    return warp(im, info), warp(fg, info, nearest=True), info

def to_frame(im, fg, info, W=1024, H=768, top=0.06):
    """Put the rectified picture on a W x H canvas, same scale as the photo (rectify keeps the tower's width), tower centred sideways and its top `top` of the frame down.
    Nothing is cut off below: the tower mask can be short (the lower part is often missing), so only the top and the sides are used to place it. -> (picture, fg mask, info)."""
    ys, xs = np.where(warp(fg, info, nearest=True) > 0)
    T = np.array([[1, 0, W / 2 - (xs.min() + xs.max()) / 2], [0, 1, top * H - ys.min()], [0, 0, 1]]); out = dict(info, H=T @ info['H'], size=(W, H))
    return warp(im, out), warp(fg, out, nearest=True), out

def warp(arr, info, nearest=False):
    """Apply a rectification to any picture or mask of the same frame (ids, labels...)."""
    a = arr.astype(np.float32) if arr.dtype not in (np.uint8, np.float32) else arr
    out = cv2.warpPerspective(a, info['H'], info['size'], flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE if not nearest else cv2.BORDER_CONSTANT)
    return out.astype(arr.dtype) if arr.dtype != np.float32 else out
