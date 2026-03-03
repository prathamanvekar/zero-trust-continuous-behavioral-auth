"""
Run the complete Zero Trust Behavioral Authentication System
Starts both backend (FastAPI) and frontend (static server)
"""
import subprocess
import sys
import os
import threading
import time
import webbrowser
from pathlib import Path

# Get project root
PROJECT_ROOT = Path(__file__).parent

def run_backend():
    """Run FastAPI backend on port 8000"""
    backend_dir = PROJECT_ROOT / "backend"
    os.chdir(backend_dir)

    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload"
    ])

def run_frontend():
    """Run static file server for frontend on port 3000"""
    frontend_dir = PROJECT_ROOT / "frontend"
    os.chdir(frontend_dir)

    subprocess.run([
        sys.executable, "-m", "http.server", "3000"
    ])

def main():
    print("=" * 60)
    print("🔐 Zero Trust Behavioral Authentication System")
    print("=" * 60)

    # Check if models exist
    model_path = PROJECT_ROOT / "models" / "best_model.pt"
    if not model_path.exists():
        print("\n⚠️  WARNING: ML model not found!")
        print("   Run training first: python ml/train.py")
        print("   System will use fallback similarity calculation.\n")
    else:
        print("✓ ML model found")

    # Check directories exist
    backend_dir = PROJECT_ROOT / "backend"
    frontend_dir = PROJECT_ROOT / "frontend"

    if not backend_dir.exists():
        print(f"✗ Backend directory not found: {backend_dir}")
        sys.exit(1)

    if not frontend_dir.exists():
        print(f"✗ Frontend directory not found: {frontend_dir}")
        sys.exit(1)

    print("✓ Backend directory found")
    print("✓ Frontend directory found")

    print("\n" + "-" * 60)
    print("Starting servers...")
    print("-" * 60)
    print(f"\n📡 Backend API:  http://localhost:8000")
    print(f"📡 API Docs:     http://localhost:8000/docs")
    print(f"🌐 Frontend:     http://localhost:3000")
    print(f"\n👉 Open http://localhost:3000 in your browser")
    print("\n" + "-" * 60)
    print("Press Ctrl+C to stop both servers")
    print("-" * 60 + "\n")

    # Start frontend in a separate thread
    frontend_thread = threading.Thread(target=run_frontend, daemon=True)
    frontend_thread.start()

    # Give frontend a moment to start
    time.sleep(1)

    # Open browser automatically
    try:
        webbrowser.open("http://localhost:3000")
    except:
        pass  # Browser open is optional

    # Run backend in main thread (this blocks)
    try:
        run_backend()
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down servers...")
        print("Goodbye!")
        sys.exit(0)

if __name__ == "__main__":
    main()
