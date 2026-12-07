# fmt: off

import logging
from typing import Any

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView, Request

from api.game_api import services
from api.game_api.serializers import (
    AnalyzeRequestSerializer,
    AnalyzeResponseSerializer,
    WinrateRequestSerializer,
    WinrateResponseSerializer,
)
from api.game_api.throttling import ServiceAwareScopedRateThrottle
from lucidtree.go.exceptions import BadRequestError

# fmt: on

logger = logging.getLogger(__name__)


class HealthView(APIView):
    authentication_classes: list[Any] = []
    permission_classes: list[Any] = []

    def get(self, request: Request) -> Response:
        # Report the model too: a server that cannot load its checkpoint
        # answers every analysis request with a 500, so it is not healthy.
        if services.model_available():
            return Response(
                {"status": "ok", "service": "lucidtree-api", "model": "ok"},
                status=status.HTTP_200_OK,
            )
        return Response(
            {"status": "degraded", "service": "lucidtree-api", "model": "unavailable"},
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class ModelsView(APIView):
    """The checkpoint names a client can send as params.model."""

    authentication_classes: list[Any] = []
    permission_classes: list[Any] = []

    def get(self, request: Request) -> Response:
        return Response(services.list_models(), status=status.HTTP_200_OK)


class AnalyzeView(APIView):
    authentication_classes: list[Any] = []
    permission_classes: list[Any] = []
    throttle_classes = [ServiceAwareScopedRateThrottle]
    throttle_scope = "analyze"

    def post(self, request: Request) -> Response:
        request_serializer = AnalyzeRequestSerializer(data=request.data)
        request_serializer.is_valid(raise_exception=True)

        try:
            result = services.analyze(request_serializer.validated_data)
        except BadRequestError as e:
            return Response({"detail": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception:
            logger.exception("Unexpected error during position analysis")
            return Response(
                {"detail": "An internal server error occurred."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        response_serializer = AnalyzeResponseSerializer(data=result)
        response_serializer.is_valid(raise_exception=True)

        return Response(response_serializer.data, status=status.HTTP_200_OK)


class WinrateView(APIView):
    authentication_classes: list[Any] = []
    permission_classes: list[Any] = []
    throttle_classes = [ServiceAwareScopedRateThrottle]
    throttle_scope = "winrate"

    def post(self, request: Request) -> Response:
        request_serializer = WinrateRequestSerializer(data=request.data)
        request_serializer.is_valid(raise_exception=True)

        try:
            result = services.winrate(request_serializer.validated_data)
        except BadRequestError as e:
            return Response({"detail": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception:
            logger.exception("Unexpected error while generating winrate")
            return Response(
                {"detail": "An internal server error occurred."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        response_serializer = WinrateResponseSerializer(data=result)
        response_serializer.is_valid(raise_exception=True)

        return Response(response_serializer.data, status=status.HTTP_200_OK)
