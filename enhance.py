# Glare flattening + local contrast + sharpening, for the SHAPE models (cutter v3, namer v3). Colour is read from the original photo.
import cv2, numpy as np
def enhance(img, amount=0.8, denoise=0):
    """BGR uint8 -> BGR uint8. Takes out slow brightness change (glare, shadow), boosts local contrast (CLAHE), then unsharp-masks.
    The white-out background of a real tower photo (pure white) is left white: the brightness is estimated from tower pixels only,
    otherwise the white background pulls the estimate up and leaves a glow around the tower (the first version had this bug).
    denoise: strength of a light non-local-means denoise of the lightness channel before sharpening (0 = off)."""
    fg = cv2.erode((~(img >= 250).all(2)).astype(np.float32), np.ones((3, 3), np.uint8)); s = 25 * img.shape[1] / 1100   # white-out pixels are outside the tower. shortcut: ANY pure white pixel counts, so a white brick or blown glare is skipped too; cutter v3 and the namers were trained on this exact output, so change it only together with a retrain
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); l = lab[..., 0].astype(np.float32)
    bg = cv2.GaussianBlur(l * fg, (0, 0), s) / np.maximum(cv2.GaussianBlur(fg, (0, 0), s), 1e-3)   # brightness of the tower only
    l = cv2.createCLAHE(3.0, (8, 8)).apply(np.clip(l - bg + 128, 0, 255).astype(np.uint8))
    if denoise: l = cv2.fastNlMeansDenoising(l, None, denoise, 5, 15)
    out = cv2.cvtColor(np.dstack([l, lab[..., 1], lab[..., 2]]), cv2.COLOR_LAB2BGR); out = cv2.addWeighted(out, 1 + amount, cv2.GaussianBlur(out, (0, 0), 3), -amount, 0)
    out[fg == 0] = img[fg == 0]; return out
