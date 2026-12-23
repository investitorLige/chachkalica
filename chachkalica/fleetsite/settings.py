"""
Django settings for fleetsite — the Label Studio annotator-fleet manager.

Configuration is environment-driven so the web process, the rq worker, and the
webhook receiver can all share one Postgres + Redis instance. Defaults match
the bundled docker-compose services, so a local checkout runs with no env vars
once `docker compose up -d postgres redis` is running.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load a local .env (if present) into the environment before reading settings.
# Real values for env vars below override these; in containers, compose's
# `environment:` takes precedence over anything here.
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# An attached front takes its database, Redis and service addresses from the data
# machine (datamachine/state.py), over whatever the environment says.
from datamachine import state as _front_state  # noqa: E402

_data_machine = _front_state.load()
DATA_MACHINE_ATTACHED = bool(_data_machine["attached"] and _data_machine["server"])
if DATA_MACHINE_ATTACHED:
    _front_state.apply_to_environment(_data_machine)

# SECURITY WARNING: set DJANGO_SECRET_KEY in production.
SECRET_KEY = os.getenv(
    "DJANGO_SECRET_KEY",
    "django-insecure-f0laaiqr$0%ddyayg_0vl+6^_95v*bl)k1_3$m(c37z88@2=h*",
)

DEBUG = _env_bool("DJANGO_DEBUG", True)

# host.docker.internal is included by default: Label Studio containers POST
# annotation webhooks to http://host.docker.internal:9000/hook, so that Host
# header must be trusted or the /hook receiver 400s with DisallowedHost.
ALLOWED_HOSTS = os.getenv(
    "DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1,0.0.0.0,host.docker.internal"
).split(",")

# The webhook is hit by Label Studio containers via the docker host gateway, so
# its POSTs arrive with a Host header we must trust for CSRF-exempt POSTs.
CSRF_TRUSTED_ORIGINS = [
    o for o in os.getenv("DJANGO_CSRF_TRUSTED_ORIGINS", "").split(",") if o
]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django_rq",
    "fleet",
    "training",
    "eval_pipelines",
    "videos",
    "marketing_studio",
    "cameras",
    "benchmarks",
    "vlm",
    "genaug",
    "synthgen",
    "admin_sections",
    # After admin_sections — wraps the section_site registrations it mirrors.
    "admin_folders",
    # After admin_folders — adds "Delete with files (to trash)" to the admins it wraps.
    "trash",
    # The React console at /app/ and its JSON API at /api/.
    "console",
    # Attaching this front to the machine that holds every project's data.
    "datamachine",
]

# Videos are the one thing operators upload through the browser (the VLM Videos
# tab). Django spools any file part past this to a temp file instead of holding
# it in memory; set explicitly so that behaviour is deliberate rather than
# incidental. Note this does not cap the upload — there is no proxy in front of
# gunicorn — but gunicorn's own --timeout does bound a slow one.
FILE_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024

MIDDLEWARE = [
    # Before anything that reads the database or data/: see datamachine/guard.py.
    "datamachine.guard.DataMachineMiddleware",
    "django.middleware.security.SecurityMiddleware",
    # Serves static files (admin CSS + the fleet theme) under gunicorn, where
    # Django would not on its own. Must sit right after SecurityMiddleware.
    "whitenoise.middleware.WhiteNoiseMiddleware",
    # Routes /admin/s/<slug>/... to the per-project admin front — must run
    # before URL resolution, so as early as possible. See admin_sections/middleware.py.
    "admin_sections.middleware.SectionAdminMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "datamachine.guard.DatabaseDownMiddleware",
]

ROOT_URLCONF = "fleetsite.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        # Project templates win over app templates, so this overrides the
        # admin's own base_site.html (admin is listed before fleet in apps).
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
                "admin_sections.context_processors.admin_sections_nav",
            ],
        },
    },
]

WSGI_APPLICATION = "fleetsite.wsgi.application"


# Database — Postgres. The webhook + provisioning both write, and the rq worker
# is a separate process; Postgres handles the concurrent writers cleanly.
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("POSTGRES_DB", "fleet"),
        "USER": os.getenv("POSTGRES_USER", "fleet"),
        "PASSWORD": os.getenv("POSTGRES_PASSWORD", "fleet"),
        "HOST": os.getenv("POSTGRES_HOST", "127.0.0.1"),
        "PORT": os.getenv("POSTGRES_PORT", "5432"),
        # A data machine that is switched off must not hold every request for minutes.
        "OPTIONS": {"connect_timeout": 5},
    }
}


# Redis / RQ — the queue that runs the long provisioning + sync jobs.
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")

# RQ_ASYNC=False runs jobs inline (no worker/Redis round-trip) — handy for tests
# and quick local runs.
RQ_ASYNC = _env_bool("RQ_ASYNC", True)

RQ_QUEUES = {
    # First boot runs DB migrations (wait_until_http 180s) then resolves a token
    # (90s); give the job comfortably more than 270s before the worker kills it.
    "default": {"URL": REDIS_URL, "DEFAULT_TIMEOUT": 900, "ASYNC": RQ_ASYNC},
    # GPU-pool jobs (training.services.scheduler): one long-polling worker per
    # running training/eval, kept off "default" so they never starve short jobs.
    "gpu": {"URL": REDIS_URL, "DEFAULT_TIMEOUT": 900, "ASYNC": RQ_ASYNC},
    # Console video-eval scoring (console.eval_metrics.score_video_eval): one
    # worker only (metrics-worker), since one big run needs >12 GB.
    "metrics": {"URL": REDIS_URL, "DEFAULT_TIMEOUT": 3 * 3600, "ASYNC": RQ_ASYNC},
}
RQ_SHOW_ADMIN_LINK = True

# Carry the admin section a job was enqueued from into the job itself, so rows
# the job creates land on that section too. See admin_sections/rq.py.
RQ = {
    "QUEUE_CLASS": "admin_sections.rq.SectionQueue",
    "JOB_CLASS": "admin_sections.rq.SectionJob",
}


AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

# Label Studio is Django too and also runs on localhost; browsers share cookies
# across ports, so the default names would make each app log the other out.
SESSION_COOKIE_NAME = "chackalica_sessionid"
CSRF_COOKIE_NAME = "chackalica_csrftoken"

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

# WhiteNoise compresses + serves collected static files from STATIC_ROOT.
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"},
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"


# ---------------------------------------------------------------------------
# Fleet-specific settings
# ---------------------------------------------------------------------------
# Label Studio fleet state records each instance as http://localhost:<port>,
# which is correct from the host. The webhook receiver, however, reaches the
# instances via the docker host gateway, so it rewrites localhost -> LS_HOST.
LS_HOST = os.getenv("FLEET_LS_HOST", "host.docker.internal")

# When the worker runs inside a container, `docker run -v` mount sources must be
# HOST paths, not the worker's /app/data. Set this to the host's ./data dir
# (compose passes ${PWD}/data). Empty when running on the host — the resolved
# path is already correct there.
FLEET_HOST_DATA_DIR = os.getenv("FLEET_HOST_DATA_DIR", "")

# What belongs to this front alone: its SSH key, data machine settings and cache
# (datamachine/). Never inside data/, which becomes the data machine's mount.
# FRONT_HOST_DIR is the same folder as the docker host sees it.
FRONT_DIR = os.getenv("FRONT_DIR", str(BASE_DIR / "front"))
FRONT_HOST_DIR = os.getenv("FRONT_HOST_DIR", "")
FRONT_ID = os.getenv("FRONT_ID", "main")

# This front's own names for its CPU queues: django-rq looks settings up by queue name.
from datamachine.queues import PER_FRONT as _PER_FRONT, name_for as _name_for  # noqa: E402

RQ_QUEUES.update({_name_for(name, FRONT_ID): RQ_QUEUES[name] for name in _PER_FRONT})

# "Delete with files" moves a row's files into data/.trash and purges them
# after this many days (trash/services.py). The worker runs with
# --with-scheduler so the purge it schedules fires on its own.
TRASH_RETENTION_DAYS = int(os.getenv("TRASH_RETENTION_DAYS", "7"))

# Queue a duplicate-image check (within the dataset and against every other
# one) whenever a Dataset row is added, and re-check its overlaps on delete.
FLEET_AUTO_DUPLICATE_CHECK = _env_bool("FLEET_AUTO_DUPLICATE_CHECK", True)

# Queue a browser-playable copy check whenever a Video gets a new file: copies
# clips in codecs a browser lacks and clips with corrupt frames (videos.services.playback).
VIDEOS_AUTO_PLAYBACK_COPY = _env_bool("VIDEOS_AUTO_PLAYBACK_COPY", True)
