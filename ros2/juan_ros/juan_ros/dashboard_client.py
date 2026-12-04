"""A small client for Juan's dashboard HTTP API (robot/dashboard.py): the only way this package talks to the robot.

The dashboard keeps every safety rule (temperature locks, joint-limit clamping, tilt stop, link timeouts, the
policy's own command ranges), so nothing here can bypass them. Standard library only: no ROS needed, so it can be
tested on its own against `python -m robot.dashboard --fake`.

    c = DashboardClient("http://<your-pi>.local:8000")
    state = c.state()                       # GET /api/state
    c.act("policy/cmd", vx=0.2, wz=0.0)     # POST /api/policy/cmd -> None or an error message
"""
import json
import urllib.error
import urllib.request


class DashboardError(RuntimeError):
    """The dashboard could not be reached, or answered with something that isn't JSON."""


class DashboardClient:
    def __init__(self, url="http://localhost:8000", timeout=1.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:   # the dashboard answers errors as JSON too (400, 404, ...)
            try:
                return json.loads(e.read() or b"{}")
            except ValueError as bad:
                raise DashboardError(f"{method} {path}: HTTP {e.code}") from bad
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            raise DashboardError(f"{method} {path}: {e}") from e

    def state(self):
        """Everything the dashboard knows (joints, IMU, walker, gestures, ...), as a dict."""
        return self._request("GET", "/api/state")

    def actions(self):
        """Every action the dashboard offers: name, label, group, parameters."""
        return self._request("GET", "/api/actions")

    def act(self, action, **params):
        """Do one action (robot/actions.py). Returns None when done, else the dashboard's error message."""
        reply = self._request("POST", f"/api/{action}", {k: v for k, v in params.items() if v is not None})
        return reply.get("error") if isinstance(reply, dict) else None
