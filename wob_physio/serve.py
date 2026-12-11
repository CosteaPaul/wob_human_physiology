"""Multi-app ASGI server (`marimo run` Tier 1) for `wob_human_physiology`."""

import os
from pathlib import Path
import marimo
from starlette.applications import Starlette
from starlette.responses import RedirectResponse
from starlette.routing import Mount, Route
import uvicorn


def build_app() -> Starlette:
    base_url = os.getenv("WOB_BASE_URL", "/adaptations").rstrip("/")
    app_root = Path(os.getenv("WOB_APP_ROOT", Path(__file__).resolve().parent.parent)).resolve()
    nb_dir = app_root / "notebooks"
    lit_papers_dir = Path(os.getenv("WOB_LITERATURE_PAPERS", app_root / "literature" / "papers"))

    builder = (
        marimo.create_asgi_app(quiet=True, include_code=False, session_ttl=120)
        .with_app(path="", root=str(nb_dir / "index.py"))
        .with_app(path="/planner", root=str(nb_dir / "vo2max_planner.py"))
        .with_app(path="/priors", root=str(nb_dir / "adaptation_priors.py"))
    )

    if lit_papers_dir.is_dir():
        for view_py in sorted(lit_papers_dir.glob("*/view_paper.py")):
            paper_slug = view_py.parent.name
            builder = builder.with_app(path=f"/papers/{paper_slug}", root=str(view_py))

    marimo_asgi = builder.build()
    if not base_url:
        return marimo_asgi  # type: ignore[return-value]

    async def _redirect_slash(request):
        return RedirectResponse(url=f"{base_url}/", status_code=307)

    return Starlette(
        routes=[
            Route(base_url, endpoint=_redirect_slash),
            Mount(base_url, app=marimo_asgi),
        ]
    )


app = build_app()


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    uvicorn.run(app, host=host, port=port, proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":
    main()
