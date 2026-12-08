# Photo tips. pre_tips looks at the raw photo (cheap, runs when the photo arrives); post_tips reads the numbers the pipeline measured on the photo.
# Every limit below is a first guess from a handful of photos, not a tuned value: the numbers are always put in the text so you can judge them, and a limit is easy to change here.
import cv2, numpy as np

SHARP_MIN = 60.0     # variance of the Laplacian of the grey photo at 1000 px wide; below this the photo looks soft. Guess.
DARK_MEAN, BRIGHT_MEAN = 70, 190   # mean grey (0..255) of the whole photo. Guess.
CLIP_MAX = 0.03      # share of near-white pixels (>= 250) above which glare or a blown-out light is likely. Guess.
FILL_MIN = 0.35      # tower height / photo height below this: the tower is small in the frame. Guess.
ROLL_MAX = 3.0       # degrees of tilt of the fitted grid above which the phone was not level. Guess.
PERSP_MAX = 1.25     # stud size at the top / at the bottom of the tower (or the reverse) above this: a very steep view. The solver comment says 3-20% was seen on the 5 real towers (shot from above, the way the Fusion app does it), so only more than that is flagged. Guess.
SIDEWAYS_NAMED = 0.2 # share of named outlines below which the photo is probably sideways or upside down (a sideways tower got 0 of 14 named). Guess.
TRAIN_EL_MAX = 31.5   # the training scenes look down 3 to 34 degrees (digital_scenes.py: el 0.05 to 0.6 rad); the solver's fit stops at about 32, so a value at the cap means 'at least that'.
UNNAMED_MAX = 0.25  # share of outlines without a part name above which the photo is probably too soft or too small. Guess.

def pre_tips(img):
    """img: BGR photo -> list of {level: 'ok' | 'warn', text}."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); h, w = g.shape; s = 1000 / max(w, 1); g = cv2.resize(g, (1000, max(1, int(h * s)))) if s < 1 else g
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var()); mean = float(g.mean()); clip = float((g >= 250).mean()); out = []
    out.append(dict(level='warn' if sharp < SHARP_MIN else 'ok', text=f'sharpness {sharp:.0f}' + (f' (under {SHARP_MIN:.0f}): the photo looks soft, hold still or tap the screen to focus' if sharp < SHARP_MIN else ' : fine')))
    out.append(dict(level='warn' if mean < DARK_MEAN or mean > BRIGHT_MEAN else 'ok', text=f'brightness {mean:.0f} of 255' + (': dark, add more light from the side' if mean < DARK_MEAN else ': very bright, move the light back or away from the lens' if mean > BRIGHT_MEAN else ': fine')))
    out.append(dict(level='warn' if clip > CLIP_MAX else 'ok', text=f'{clip:.1%} of the photo is pure white' + (' : glare or a blown-out light, turn the tower or the light a little, or switch the flash off' if clip > CLIP_MAX else ': fine')))
    if min(h, w) < 1200: out.append(dict(level='warn', text=f'the photo is only {w} x {h} px: use the phone camera at full size'))
    return out

def post_tips(r):
    """r: the result dict of runner.process -> list of {level, text}."""
    out = []; fh, fw = r['frame']; x0, y0, x1, y1 = r['tower_box']
    if not r['bricks']: return [dict(level='warn', text='no bricks were found: the tower is not in the photo, or the mask lost it')]
    if r.get('auto_turn'): out.append(dict(level='ok', text=f'the photo was lying on its side or upside down: it was turned {r["auto_turn"]} degrees automatically'))
    if r.get('mask') == 'none': out.insert(0, dict(level='ok', text='test run WITHOUT the mask model: the cutter and the namer saw the whole photo with its background'))
    fill = (y1 - y0) / fh
    if r.get('mask') != 'none': out.append(dict(level='warn' if fill < FILL_MIN else 'ok', text=f'the tower is {fill:.0%} of the photo height' + (f' (under {FILL_MIN:.0%}): move closer so the studs are bigger' if fill < FILL_MIN else ' : fine')))
    edge = [n for n, c in (('left', x0 <= 0.01 * fw), ('right', x1 >= 0.99 * fw), ('top', y0 <= 0.01 * fh), ('bottom', y1 >= 0.99 * fh)) if c]
    if edge and r.get('mask') != 'none': out.append(dict(level='warn', text='the tower touches the ' + ' and '.join(edge) + ' edge of the photo: leave a margin, a cut-off piece cannot be read'))
    if r.get('roll_deg') is not None: out.append(dict(level='warn' if abs(r['roll_deg']) > ROLL_MAX else 'ok', text=f'the tower is tilted {r["roll_deg"]:+.1f} degrees' + (f' (over {ROLL_MAX:.0f}): hold the phone level with the horizon' if abs(r['roll_deg']) > ROLL_MAX else ' : fine')))
    if r.get('elev_deg') is not None: out.append(dict(level='warn' if r['elev_deg'] >= TRAIN_EL_MAX else 'ok', text=f'the view is about {r["elev_deg"]:.0f} degrees from above (estimated from how short the rows look)' + (f': at the edge of or beyond what the models saw in training (3 to 34 degrees, drawn without perspective); expect more misses' if r['elev_deg'] >= TRAIN_EL_MAX else ' : inside the training range')))
    if r.get('persp') is not None:
        p = max(r['persp'], 1 / r['persp']); out.append(dict(level='warn' if p > PERSP_MAX else 'ok', text=f'studs are {100 * (p - 1):.0f}% bigger at the {"top" if r["persp"] > 1 else "bottom"} than at the other end' + (f' (over {100 * (PERSP_MAX - 1):.0f}%): a very steep view from above, a little less steep will read the top rows better' if p > PERSP_MAX else ' : fine, shooting from above is expected')))
    if r.get('gain') and abs(r['gain'] - 1) > 1e-6: out.append(dict(level='warn' if r['gain'] >= 1.5 else 'ok', text=f'the colours were corrected for exposure (gain {r["gain"]:.2f})' + (': the photo is much darker than the colour tables, more even light helps' if r['gain'] >= 1.5 else '')))
    if r['outlines'] and r['named'] / r['outlines'] < SIDEWAYS_NAMED: out.append(dict(level='warn', text=f'only {r["named"]} of {r["outlines"]} pieces were named: the tower may be lying on its side or upside down. Look at picture 1, and if it is, use Turn left / Turn right below and run again'))
    elif r['outlines'] and 1 - r['named'] / r['outlines'] > UNNAMED_MAX: out.append(dict(level='warn', text=f'{r["outlines"] - r["named"]} of {r["outlines"]} pieces could not be named (orange in picture 2): they were rebuilt as plain bricks; a closer, sharper photo helps'))
    if r.get('dropped'): out.append(dict(level='warn', text=f'{r["dropped"]} outlines were dropped by the solver (red in picture 2)'))
    if r.get('base_y') is not None: out.append(dict(level='ok', text='everything below the lowest recognised piece was cut off (a base plate, the table edge or a shadow); no plate is needed'))
    for w in r.get('warn') or []: out.append(dict(level='warn', text='solver: ' + w))
    return out
