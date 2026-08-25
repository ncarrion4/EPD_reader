# Render deployment

## Option A — use render.yaml
1. Push this folder to GitHub.
2. In Render, create a Blueprint from the repository.
3. Render will create the Docker web service and a 10 GB persistent disk.
4. Set `EPD_APP_PASSWORD` in the service environment if you want password protection.

## Option B — create the Web Service manually
Runtime: Docker
Dockerfile: `./Dockerfile`
Health Check Path: `/health`
Environment:
- `EPD_STORAGE_DIR=/var/data`
- `MAX_UPLOAD_MB=50`
- `EPD_MAX_BACKGROUND_JOBS=2`
- `EPD_SESSION_SECRET=<random secret>`
- `EPD_APP_PASSWORD=<optional>`

Persistent Disk:
- Mount path: `/var/data`

The Dockerfile installs Tesseract plus English/French/German language data and starts:
`uvicorn app:app --host 0.0.0.0 --port $PORT`

After deploy, open:
`https://YOUR-SERVICE.onrender.com/health`

You should get JSON showing `status: ok` and `tesseract: true`.
