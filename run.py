"""
RadixAI Launcher
Starts the Uvicorn server on http://127.0.0.1:8000 and automatically opens the browser.
"""

import sys
import time
import webbrowser
import threading
import uvicorn


def open_browser():
    """Wait briefly for server spin-up, then launch the default web browser."""
    time.sleep(1.2)
    print("\n[+] Opening RadixAI Medical Workstation in your default browser...")
    webbrowser.open("http://127.0.0.1:8000")


def main():
    print("=" * 65)
    print("   RADIX-AI: MEDICAL X-RAY SCANNING & PACS WORKSTATION")
    print("=" * 65)
    print(" [+] Engine: FastAPI + Uvicorn + OpenCV + Pydicom")
    print(" [+] Address: http://127.0.0.1:8000")
    print(" [+] Features: Multi-modality AI (Chest/Bone/Dental), Grad-CAM Heatmaps,")
    print("               Calibrated Calipers, DICOM 3.0 Inspector, PDF Reports")
    print("=" * 65)

    # Launch browser thread
    threading.Thread(target=open_browser, daemon=True).start()

    # Start FastAPI server
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False, log_level="info")


if __name__ == "__main__":
    main()
