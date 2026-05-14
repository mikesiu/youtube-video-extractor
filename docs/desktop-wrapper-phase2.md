# Phase 2 — Desktop wrapper / installer (stub)

Phase 1 covers **one terminal** via [Honcho](https://github.com/nickstenning/honcho) ([`Procfile`](../Procfile)) or **Docker Compose** ([`compose.yaml`](../compose.yaml)), with **Ollama** and **Redis** still provided by the host (or Redis inside Compose).

Phase 2 would add a **native shell** so non-developers never run a terminal at all:

- **Tauri or Electron** app that opens `http://localhost:3000` (or embeds the webview), spawns `honcho start` or `docker compose up` on launch, and tears down child processes on quit.
- **Platform installers** (`.msi`, `.dmg`, AppImage) that bundle the repo, a prebuilt Python environment, or that require **Docker Desktop** as the only heavy prerequisite.
- **OS services** instead of a shell: systemd user units (Linux) or Task Scheduler / NSSM (Windows) for `uvicorn`, `rq worker`, and optionally Redis.

Trade-offs: bundling Python + WhisperX + CUDA is large and fragile; **“install Docker Desktop + one compose command”** or **“double-click to run Honcho”** is usually the first shipping step before full offline bundles.

When you are ready to implement Phase 2, pick one track (Tauri + Honcho vs installer + Compose) and scope GPU / Ollama expectations per platform.
