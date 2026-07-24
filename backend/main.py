from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .api.routes import router as api_router

app = FastAPI(
    title="Virtual Music Model - 虚拟音乐模型",
    description="基于混沌采样点与虚拟电的全新音乐生成系统",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/")
async def root():
    return {
        "name": "Virtual Music Model",
        "version": "1.0.0",
        "description": "混沌采样点 + 虚拟电 + 全新音乐模型",
        "docs": "/docs",
        "api_prefix": "/api/v1",
        "endpoints": {
            "status": "GET /api/v1/status",
            "presets": "GET /api/v1/presets",
            "systems": "GET /api/v1/systems",
            "scale": "GET /api/v1/scale/{scale_name}",
            "generate": "POST /api/v1/generate",
            "generate_hybrid": "POST /api/v1/generate/hybrid",
            "generate_stream": "POST /api/v1/generate/stream",
            "configure": "POST /api/v1/configure",
            "preset": "POST /api/v1/preset/{preset_name}",
        }
    }
