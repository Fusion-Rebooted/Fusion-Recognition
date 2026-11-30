# Run from the repo root: .venv/bin/python tests/test_recognize.py   (or pytest). Hand-made gallery, no model or photos needed.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, lego_lookup as L

def gallery(shapes, colors, labs):   # unit vectors: shape A = axis 0, shape B = axis 1
    v = np.array([[1, 0, 0] if s == 'A' else [0, 1, 0] for s in shapes], np.float32)
    return dict(vec=v, lab=np.array(labs, np.float32), shape=np.array(shapes), color=np.array(colors), src=np.array([''] * len(shapes)))

g = gallery(['A', 'A', 'B', 'B'], ['1', '1', '2', '2'], [[90, 0, 0], [92, 0, 0], [20, 0, 0], [22, 0, 0]])
q, ql = np.array([[1, 0, 0]], np.float32), np.array([[91, 0, 0]], np.float32)
assert L.recognize(g, q, ql)[0][:3:2] == ('A', '1')                                   # known shape + colour
assert L.recognize(g, np.array([[0, 0, 1]], np.float32), ql)[0][0] == 'unknown'       # far from every shape -> unknown
assert L.recognize(g, q, ql, shape_min_sim=-1)[0][0] == 'A'                            # -1 = never unknown

# 2-2 colour tie must go to the closer colour, the same on every run (it used to depend on string hash order)
t = gallery(['A'] * 4, ['1', '1', '2', '2'], [[50, 0, 0], [52, 0, 0], [60, 0, 0], [62, 0, 0]])
assert {L.recognize(t, q, np.array([[53, 0, 0]], np.float32), k=4)[0][2] for _ in range(20)} == {'1'}
print('ok')
