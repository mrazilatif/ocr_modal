from app.app import app  # Expose FastAPI app for Uvicorn (uvicorn main:app)

# Optional: allow running this file directly
def main():
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")


if __name__ == "__main__":
    main()
