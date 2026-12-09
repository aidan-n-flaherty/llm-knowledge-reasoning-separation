# KRS results web UI

Results, trained models, a live inference playground (memory ON vs OFF) and a synthetic-data info bank
for the from-scratch pretraining runs (`runs/pretrain/*`, code in `experiments/pretrain/`).

Start (from the project root; uses the GPU if available, otherwise the CPU):

    HF_HUB_OFFLINE=1 .venv/bin/python experiments/webui/server.py --port 7860

then open http://127.0.0.1:7860.

- `server.py`: a stdlib HTTP server with no extra dependencies. It imports `model.py`/`synth.py` from `experiments/pretrain`.
  Models load lazily from `runs/pretrain/<run>/final.pt`, at most 2 at a time (LRU). `--preload ''` skips preloading main_C.
- `static/`: index.html, app.js, style.css, plus vendored Chart.js 4.4.4 and marked 12.
- API: `/api/runs`, `/api/log/<run>`, `/api/evals/<run>`, `/api/note/{results,plan,control}`, `/api/synth?cfg=main|pilot`,
  `/api/people?cfg=&q=&split=`, `/api/person?cfg=&id=`, `/api/status`, `POST /api/generate`, `POST /api/probe`.
