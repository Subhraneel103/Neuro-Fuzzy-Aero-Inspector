"""
ml/run_api.py
Launcher script to run the Neuro-Fuzzy Aero-Inspector FastAPI backend with Uvicorn.

Usage:
  python ml/run_api.py
  python ml/run_api.py --port 8080 --host 127.0.0.1
"""

import argparse
import sys
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the Neuro-Fuzzy Aero-Inspector Uvicorn server")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--reload", action="store_true", default=True, help="Enable auto-reload on code change")
    args = parser.parse_args()

    print(f"🚀 Starting Neuro-Fuzzy Aero-Inspector API on http://{args.host}:{args.port}")
    print(f"📖 Interactive Swagger API Documentation: http://localhost:{args.port}/docs")
    print(f"📑 Redoc Documentation: http://localhost:{args.port}/redoc\n")

    uvicorn.run("api.main:app", host=args.host, port=args.port, reload=args.reload, app_dir=str(ML_ROOT))
