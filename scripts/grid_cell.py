# 2g-fix. Run in pipeline.ipynb AFTER 2g:  %run -i scripts/grid_cell.py
# Fixes the pitch search of 2g, which hit its floor (15 px) on 'image copy' / 'image copy 2' and gave 9-18 'studs' for a 9-stud wall.
# New floor = tower width / 16 (a tower is at most 16 studs wide), and a hard override for photos where the profile is still wrong.
# Prints the pitch + width (in studs) of the whole tower, which must be an integer <= 16; only loose.png is skipped (not a tower).
PITCH_PX = {}   # e.g. {'image copy.png': 32}: px per stud at 1000 px wide, overrides the search
for f in sorted(glob.glob('real/*.[jJpP][pPnN]*[gG]')):
    base = os.path.basename(f)
    if base.startswith('loose'): continue
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); im = cv2.resize(im, (1000, int(1000 * im.shape[0] / im.shape[1]))); fg = foreground_v2(im, RECT.get(base, RECT['default']))
    vx, hy = facade_profiles(im, fg); xs = np.where(fg.any(0))[0]; x0, x1 = xs.min(), xs.max()
    pitch, _ = period(vx[x0:x1], max(15, (x1 - x0) / 16), min(70, (x1 - x0) / 4)); pitch = PITCH_PX.get(base, pitch)
    print(f'{base}: tower {x1 - x0} px wide | pitch {pitch} px/stud | = {(x1 - x0) / pitch:.1f} studs wide' if pitch else f'{base}: no pitch')
