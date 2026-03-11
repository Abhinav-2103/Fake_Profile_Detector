"""
run.py  —  One-click launcher
Generates dataset → trains model → launches GUI
"""
import subprocess, sys, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

steps = [
    ("Training model...",      [sys.executable, "train_model.py"]),
    ("Launching GUI...",       [sys.executable, "app.py"]),
]

for msg, cmd in steps:
    print(f"\n{'='*50}\n  {msg}\n{'='*50}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"❌ Failed at: {msg}")
        sys.exit(1)
