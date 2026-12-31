"""Celery worker entry point for Redis-backed processing."""

import os

from celery import Celery

from .Jobs import JobStore

app = Celery("docnexus", broker=os.environ.get("DOCNEXUS_REDIS_URL", "redis://localhost:6379/0"))
app.conf.update(task_ignore_result=True, task_acks_late=True, task_reject_on_worker_lost=True)


@app.task
def process_job(project_id, job_id):
    """Execute a persistent job from a Celery worker.

    Args:
        project_id: Project storage identifier.
        job_id: Persistent job identifier.

    Raises:
        FileNotFoundError: If the job is absent.
        ValueError: If the project identifier is invalid.
        SQLAlchemyError: If job storage fails.

    Notes:
        The job database holds the result and failure state.
    """
    JobStore(project_id).run(job_id)
