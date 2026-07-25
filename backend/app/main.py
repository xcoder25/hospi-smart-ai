from fastapi import FastAPI

app = FastAPI(
    title="Ibom Smart Hospital AI",
    version="1.0.0"
)

@app.get("/")
async def root():
    return {
        "status": "running",
        "message": "Ibom Smart Hospital AI Backend"
    }
