import os
from pathlib import Path

import dotenv

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent

dotenv.load_dotenv()


ENVIRONMENT = os.environ.get("ENVIRONMENT", "production")

if ENVIRONMENT == "development":
    SECRET_KEY = os.environ.get(
        "SECRET_KEY", "django-insecure-dev-fallback-key-do-not-use-in-production"
    )
else:
    SECRET_KEY = os.environ.get("SECRET_KEY")
    if not SECRET_KEY:
        raise RuntimeError(
            "SECRET_KEY environment variable must be set in non-development environments."
        )

if ENVIRONMENT == "development":
    DEBUG = True
else:
    DEBUG = False

    # HTTPS hardening for production. Render terminates TLS at its proxy and
    # forwards the original scheme in X-Forwarded-Proto.
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SECURE_SSL_REDIRECT = os.environ.get("SECURE_SSL_REDIRECT", "true") == "true"
    # Platform health checks may call over plain HTTP; don't redirect them.
    SECURE_REDIRECT_EXEMPT = [r"^api/health/$"]
    SECURE_HSTS_SECONDS = int(os.environ.get("SECURE_HSTS_SECONDS", "31536000"))
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True

ALLOWED_HOSTS: list[str] = [
    "localhost",
    "127.0.0.1",
    "lucidtree.onrender.com",
    "api.lucidtree.org",
]


# Application definition

INSTALLED_APPS = [
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "corsheaders",
    "api.game_api",
    "api.common",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
]

STORAGES = {
    "default": {
        "BACKEND": "django.core.files.storage.FileSystemStorage",
    },
    "staticfiles": {
        "BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage",
    },
}

ROOT_URLCONF = "api.api.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "api.api.wsgi.application"


# Database
# https://docs.djangoproject.com/en/6.0/ref/settings/#databases

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}


# Password validation
# https://docs.djangoproject.com/en/6.0/ref/settings/#auth-password-validators

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]


# Internationalization
# https://docs.djangoproject.com/en/6.0/topics/i18n/

LANGUAGE_CODE = "en-us"

TIME_ZONE = "Asia/Singapore"

USE_I18N = True

USE_TZ = True


# Static files (CSS, JavaScript, Images)
# https://docs.djangoproject.com/en/6.0/howto/static-files/

STATIC_URL = "/static/"

STATIC_ROOT = BASE_DIR / "staticfiles"


# CORS Settings

CORS_ALLOWED_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "https://lucidtree.onrender.com",
    "https://api.lucidtree.org",
]

CORS_ALLOW_CREDENTIALS = True


# Request limits for the public, unauthenticated analysis API.
# Each can be overridden with an environment variable of the same name.


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


LUCIDTREE_LIMITS = {
    # Upper bound on params.num_simulations for MCTS.
    "MAX_NUM_SIMULATIONS": _env_int("LUCIDTREE_MAX_NUM_SIMULATIONS", 5000),
    # Upper bound on params.depth for minimax.
    "MAX_MINIMAX_DEPTH": _env_int("LUCIDTREE_MAX_MINIMAX_DEPTH", 3),
    # Upper bound on output.include_top_moves.
    "MAX_TOP_MOVES": _env_int("LUCIDTREE_MAX_TOP_MOVES", 20),
    # Upper bound on the length of the moves list (/analyze and /winrate).
    "MAX_MOVES": _env_int("LUCIDTREE_MAX_MOVES", 1000),
    # Wall-clock budget for one /analyze request, prediction graphs included.
    # Keep it below the gunicorn worker timeout (30 s by default).
    "REQUEST_TIME_BUDGET_MS": _env_int("LUCIDTREE_REQUEST_TIME_BUDGET_MS", 20_000),
}


# Rate limiting (per client IP) for the expensive endpoints.

# Shared secret for a trusted backend (LucidGo). Requests that send it in the
# X-LucidTree-Service-Key header skip the per-IP rate limit, because all of
# that backend's users reach LucidTree from one IP; the backend applies its own
# per-user limits instead. Empty (the default) disables the exemption.
LUCIDTREE_SERVICE_KEY = os.environ.get("LUCIDTREE_SERVICE_KEY", "")

REST_FRAMEWORK = {
    "DEFAULT_THROTTLE_RATES": {
        "analyze": os.environ.get("LUCIDTREE_ANALYZE_RATE", "30/min"),
        "winrate": os.environ.get("LUCIDTREE_WINRATE_RATE", "30/min"),
    },
    # Number of reverse proxies in front of the app; DRF then takes the client
    # IP from that position in X-Forwarded-For instead of trusting the whole
    # (client-controlled) header. Set it to match the hosting setup.
    "NUM_PROXIES": _env_int("LUCIDTREE_NUM_PROXIES", 1),
}
