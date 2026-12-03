"""Credential-bearing dashboard HTTP transport."""
from urllib.parse import urlsplit
import requests
from .dashboard_training import safe_training_api_base


class DashboardSession(requests.Session):
    """Only send credentials to the configured origin; never follow redirects."""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = safe_training_api_base(base_url)
        self._origin = urlsplit(self.base_url)
        super().__init__()
        self.trust_env = False
        self.headers.update({"X-API-Key": api_key})

    def request(self, method, url, **kwargs):
        destination = urlsplit(url)
        if (destination.scheme, destination.netloc) != (self._origin.scheme, self._origin.netloc):
            raise ValueError("Dashboard request must use configured API origin")
        kwargs["allow_redirects"] = False
        kwargs.setdefault("timeout", (5, 180))
        response = super().request(method, url, **kwargs)
        if 300 <= response.status_code < 400:
            raise requests.HTTPError("API redirect refused")
        return response
