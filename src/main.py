import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from routes import base, data, nlp
from routes.classification import classification_router


logger = logging.getLogger("docnexus")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Configure application logging for the FastAPI lifespan.

    Resolve the DocNexus logger level from DOCNEXUS_LOG_LEVEL and fall back to INFO for
    invalid values. Log startup and shutdown around the application lifetime.

    Args:
        _app: FastAPI application supplied by the framework. Currently unused.

    Yields:
        None while the application is running.
    """
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    log_level = os.getenv("DOCNEXUS_LOG_LEVEL", "INFO").strip().upper()
    try:
        logger.setLevel(log_level)
    except ValueError:
        logger.setLevel(logging.INFO)
        logger.warning("Invalid DOCNEXUS_LOG_LEVEL %r. Using INFO.", log_level)

    logger.info("DocNexus started")
    try:
        yield
    finally:
        logger.info("DocNexus stopped")


app = FastAPI(lifespan=lifespan)
app.include_router(base.base_router)
app.include_router(data.data_router)
app.include_router(nlp.nlp_router)
app.include_router(classification_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=5050, reload=True)

