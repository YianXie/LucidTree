from django.urls import include, path

# No /admin/: the API has no users or models to administer, and an exposed
# admin login is attack surface for nothing.
urlpatterns = [
    path("api/", include("api.game_api.urls")),
]
