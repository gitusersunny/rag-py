"""server.py — Entry point for the mini RAG pipeline.

Run:  python3 server.py
Serves on 0.0.0.0:3000 so the sandbox preview gateway can reach it.
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=3000,
        reload=False,
        log_level="info",
        access_log=True,
    )
