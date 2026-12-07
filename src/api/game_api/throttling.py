import hmac
from typing import Any

from django.conf import settings
from rest_framework.request import Request
from rest_framework.throttling import ScopedRateThrottle

# Header a trusted backend (LucidGo) sends with LUCIDTREE_SERVICE_KEY.
SERVICE_KEY_HEADER = "X-LucidTree-Service-Key"


def is_trusted_service(request: Request) -> bool:
    """
    Check whether a request carries the configured service key

    Args:
        request (Request): the incoming request

    Returns:
        bool: True if LUCIDTREE_SERVICE_KEY is set and the request's
            X-LucidTree-Service-Key header matches it
    """
    expected: str = getattr(settings, "LUCIDTREE_SERVICE_KEY", "")
    if not expected:
        return False
    supplied = request.headers.get(SERVICE_KEY_HEADER, "")
    return hmac.compare_digest(supplied.encode(), expected.encode())


class ServiceAwareScopedRateThrottle(ScopedRateThrottle):
    """
    The per-IP scoped rate limit, except for a trusted service

    A backend such as LucidGo sends every one of its users' requests from
    one IP, so a per-IP limit makes all of them share a single quota. That
    backend identifies itself with the service key and applies its own
    per-user limits, so it is not throttled here.
    """

    def allow_request(self, request: Request, view: Any) -> bool:
        if is_trusted_service(request):
            return True
        return super().allow_request(request, view)
