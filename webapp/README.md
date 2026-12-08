# Tower web app

The phone sends a photo, this PC runs `notebooks/full_pipeline_v2.ipynb` on it, the phone shows the result, tips and a 3D model you can turn.

```
.venv/bin/python webapp/server.py            # http, same wifi: open the address it prints on the phone
.venv/bin/python webapp/server.py --https    # also the live camera guide + tilt sensor (made a self-signed certificate with openssl; accept the warning once)
```

- One photo is processed at a time (a queue). The first photo loads the models: a few minutes.
- Everything is kept in `webapp_data/<id>/` (photo, `result.ldr`, 4 pictures, `job.json` with tips and your note). Delete a job in the app or delete the folder.
- `runner.py` runs the code cells of the v2 notebook as they are, so a fix in the notebook is a fix here. `tips.py` holds the tip limits (all first guesses).
- The 3D page loads three.js from a CDN (the phone needs internet); the model and the LDraw parts come from the PC. Anyone on your wifi can open the app: do not use it on a shared network.
