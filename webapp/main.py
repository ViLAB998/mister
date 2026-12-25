import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Mount, Route
from starlette.types import Scope

from mister.adapters.inbound import main

STATIC_DIR = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


class FreshFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers.update(NO_CACHE)
        return response


def home(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers=NO_CACHE)


def with_web_app(app: FastAPI) -> FastAPI:
    app.router.routes[0:0] = [
        Route("/", home, include_in_schema=False),
        Mount("/static", app=FreshFiles(directory=STATIC_DIR), name="static"),
    ]
    return app


def create() -> FastAPI:
    return with_web_app(main.create())
