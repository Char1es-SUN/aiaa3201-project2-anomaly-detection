# Interactive inspection demo

A local single-page demo for the AIAA 3201 project: pick a product image on the
left and the page shows an **image-level anomaly score**, an **OK / NG decision**
and a **pixel-level heatmap** — the three outputs the course brief asks for.

All three methods now run **live on the selected image**:

| Method | Backend | Needs |
| --- | --- | --- |
| Template difference | `project2.template` on the shared references | numpy + opencv |
| AnomalyDINO | official code, DINOv2 ViT-S/14, full patch bank | torch + faiss + timm |
| Ours, 25% bank | same, greedy k-center coreset | torch + faiss + timm |

If the AnomalyDINO environment is missing, those two methods fall back to the
exported runs in `outputs/` (clearly labelled "exported run" in the stage badge),
so the UI never goes dark.

## Run it

```sh
# template works in the shared environment
.venv\Scripts\activate            # Windows
python -m demo.app --open         # http://127.0.0.1:8000
```

For live AnomalyDINO, use the environment the sweep already needs (Python 3.11,
torch, faiss, timm; see the repository README):

```sh
.venv-anomalydino\Scripts\activate
python -m demo.app --open --prewarm
```

`--prewarm` builds the backbone, the memory bank and the calibration threshold
for the current default selection in a background thread, so the first click is
fast. Without it the first AnomalyDINO request pays that cost (seconds on CPU,
longer for 8 references) behind the spinner.

No extra packages, no build step, no CDN: the server is `http.server` and the
page is plain HTML/CSS/JS.

## How a session works

1. Pick a method, a product, a reference count and a seed.
2. The left column lists that run's test images as numbered chips, balanced
   between good and bad; NG images carry a red **NG** badge.
3. Click a chip to preview the photo, then **Inspect image** (or Ctrl/Cmd+Enter).
4. The stage shows the photo crossfaded with the heatmap; the blend slider
   trades photo against heatmap. The result card shows the raw score, the
   95th-percentile calibration threshold, the OK/NG decision, latency and the
   method details.

## Live inference details

- The DINOv2 backbone is loaded once and kept on the best available device
  (`cuda:0` when torch sees a GPU, otherwise CPU).
- One exact 1-NN memory bank is built per (category, shots, seed) and cached, so
  changing the image does not rebuild it; changing the shot count or seed does.
- The threshold is recomputed once per bank as the 95th percentile over the 20
  reserved calibration images, then cached.
- `score_one` is upstream's own scoring path, so a live score is comparable with
  the sweeps in `outputs/` (same masking, rotation augmentation, metric).
- Latency is measured around `score_one` only. The one-time work (weights, bank,
  calibration threshold) is timed separately and shown as "+N s setup" on the
  first call, matching the report protocol that excludes bank construction.
- The compressed method uses `keep_ratio = 0.25`, matching `outputs/compressed25`.

## Files

```
demo/
├── app.py              CLI entry point, banner, optional prewarm
├── server.py           stdlib HTTP server, routing, validation, JSON
├── config.py           paths, categories, methods, colour scales, defaults
├── render.py           preview PNG + opaque heatmap PNG
├── data_io.py          tiny JSON helper (no heavy imports)
├── engine/
│   ├── base.py         InspectRequest / Prediction / PredictorError
│   ├── registry.py     live-vs-replay dispatch, /api/meta payload
│   ├── replay.py       exported predictions and maps (fallback)
│   ├── template.py     live template difference
│   └── dino.py         live AnomalyDINO / compressed bank, model + bank cache
└── web/
    ├── index.html      single page
    ├── style.css       dark theme, no framework
    └── app.js          canvas compositing, fetch calls, keyboard shortcut
```

## HTTP contract

`GET /api/meta` returns categories, shots, seeds, per-method `live` / `replay`
availability with a reason, the fixed display range, and a probe of the
AnomalyDINO environment.

`GET /api/samples?method=&category=&shots=&seed=` returns up to 24 test images as
`{id, label}`, interleaved good/bad.

`GET /api/image?path=capsules/test/bad/001.JPG` returns a PNG preview, with the
path restricted to the six categories under `DATA_ROOT`.

`POST /api/inspect`:

```json
{
  "method": "anomalydino",
  "category": "capsules",
  "shots": 1,
  "seed": 0,
  "imageId": "capsules/test/bad/001.JPG"
}
```

The response carries `score`, `threshold`, `decision`, `latencyMs`, `mode`
(`live` / `replay`), `unit`, `displayMax`, `notes`, and two data URLs: `image`
(preview) and `heatmap`. Errors use `{"ok": false, "error": {"message": ...}}`
with 4xx/422 for user mistakes.

## Design decisions worth reviewing

1. **Fixed colour scale per method.** The heatmap is never normalised per image;
   `display_max` is a constant (128 for template, 0.5 for the distance methods).
   A fixed gamma (0.7) lifts mid-range values; it is monotonic, so ordering and
   the units on the scale are unchanged.
2. **One canvas, one coordinate system.** Photo and heatmap are drawn into the
   same `<canvas>` at the same pixel size, so they cannot drift or scale
   differently. The photo is painted opaque, then the opaque heatmap at
   `alpha = t`: `photo (1 - t) + heat t`, a true crossfade.
3. **Live first, replay as fallback.** Live inference is the point of the demo;
   exported runs keep it usable on a machine without torch.
4. **The decision rule is one comparison.** `score > threshold` -> NG; the
   threshold always comes from calibration images, never from the test image.
5. **Template maths is imported, not copied** from `project2.template`, so the
   demo cannot drift from the reported numbers.

## Limits / next steps

- CPU inference for AnomalyDINO is seconds per image; the demo is meant for a
  GPU when recording the video.
- Only dataset test images are listed. The strip is capped at 24 chips; raise the
  limit in `Engines.samples` if a category needs more.
- Record the presentation clip from this page, then pack the video plus a few
  representative `outputs/demo` frames into `anomaly_demo.zip`.
