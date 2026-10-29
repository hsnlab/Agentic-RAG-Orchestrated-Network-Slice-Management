"""`python -m orchestrator`: start the API, and with it the pipeline loop."""

import logging

import uvicorn

from .api import create_app
from .settings import load_settings


def main():
    settings = load_settings()
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(settings.state_dir / "orchestrator.log", encoding="utf-8")],
    )
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
