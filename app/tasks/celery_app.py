from celery import Celery

from app.core.config import get_settings

settings = get_settings()
celery_app = Celery("ragbot", broker=settings.redis_url, backend=settings.redis_url)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    broker_connection_retry_on_startup=True,
    broker_connection_timeout=5,
    broker_transport_options={"socket_timeout": 5, "socket_connect_timeout": 5, "visibility_timeout": 7200},
    task_publish_retry=False,
    timezone="UTC",
    imports=("app.tasks.jobs",),
)

if settings.scheduled_sync_enabled:
    celery_app.conf.beat_schedule = {"sync-enabled-sources": {
        "task": "app.tasks.jobs.schedule_sync", "schedule": settings.sync_poll_interval_seconds}}
