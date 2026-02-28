#!/usr/bin/env python3
"""
Simple script to run the Streamlit dashboard
Ensures it runs from the project root directory
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    """Run the Streamlit dashboard"""
    # Get the project root (two levels up from this script)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    dashboard_path = script_dir / "app.py"
    
    if not dashboard_path.exists():
        print(f"❌ Dashboard not found at {dashboard_path}")
        sys.exit(1)
    
    # Change to project root directory
    os.chdir(project_root)
    
    print(f"🚀 Starting AI Trading System Dashboard...")
    print(f"📂 Working directory: {project_root}")
    print(f"📊 Dashboard will open in your browser")
    print(f"🔄 Press Ctrl+C to stop\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(dashboard_path),
            "--server.port", "8501",
            "--server.address", "localhost"
        ], check=True, cwd=str(project_root))
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running dashboard: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()