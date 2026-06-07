# DCA Simulator

FastAPI and React application for scenario-based DCA contribution optimization.

## Setup

Install Python dependencies into the existing project virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install project-local Node/npm into `.venv`, then install the frontend packages:

```powershell
.venv\Scripts\nodeenv.exe -p
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd install
```

If `nodeenv` cannot create a `nodejs.exe` alias on Windows, `node.exe` and `npm.cmd` are still enough as long as `.venv\Scripts` is on `PATH`.

## Run

Start the backend:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend dev server in another shell:

```powershell
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd run dev
```

Open `http://127.0.0.1:5173`.

## Build

Build the React app for FastAPI static serving:

```powershell
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd run build
```

After `frontend/dist` exists, the FastAPI app serves the built UI from `http://127.0.0.1:8000`.

## Tests

Run backend tests:

```powershell
.venv\Scripts\python.exe -m pytest
```

Run the frontend build check:

```powershell
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
cd frontend
..\.venv\Scripts\npm.cmd run build
```

Live simulations use `yfinance`; network access is required for real market-data runs.
