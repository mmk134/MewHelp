from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routers import after_sales, chat
from app.sessions import SessionStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(*, validate_settings: bool = True) -> FastAPI:
    @asynccontextmanager
    async def app_lifespan(app: FastAPI) -> AsyncIterator[None]:
        if validate_settings:
            get_settings()
        yield

    app = FastAPI(
        title="MewHelp Customer Service",
        lifespan=app_lifespan,
    )
    app.state.session_store = SessionStore()
    app.include_router(chat.router)
    app.include_router(after_sales.router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def chat_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
