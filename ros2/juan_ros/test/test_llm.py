"""llm.py: requests for Ollama and OpenAI-compatible local servers, against a stand-in server (no ROS, no model)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from juan_ros.llm import LocalLLM


def serve(reply):
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


@pytest.mark.parametrize("api,reply,path", [
    ("ollama", {"message": {"content": '{"steps": []}'}}, "/api/chat"),
    ("openai", {"choices": [{"message": {"content": '{"steps": []}'}}]}, "/v1/chat/completions"),
])
def test_chat_with_a_local_server(api, reply, path):
    srv, seen = serve(reply)
    try:
        llm = LocalLLM(api, f"http://127.0.0.1:{srv.server_port}", "some-model")
        assert llm.chat("system text", "walk forward") == '{"steps": []}'
    finally:
        srv.shutdown()
    p, body = seen[0]
    assert p == path and body["model"] == "some-model"
    assert body["messages"] == [{"role": "system", "content": "system text"}, {"role": "user", "content": "walk forward"}]


def test_unknown_api_is_refused():
    with pytest.raises(ValueError):
        LocalLLM("cloud")
