from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.routers import after_sales, chat
from app.sessions import SessionStore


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
    return app


app = create_app()
