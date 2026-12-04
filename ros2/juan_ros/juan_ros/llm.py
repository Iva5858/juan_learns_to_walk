"""A client for a language model running on your own computer (no cloud, no ROS imports, standard library only).

Two kinds of local server are supported:
  * "ollama": Ollama (https://ollama.com), POST {url}/api/chat, e.g. url http://localhost:11434, model "qwen2.5:7b";
  * "openai": any OpenAI-compatible server: llama.cpp's llama-server, LM Studio, vLLM, ...,
    POST {url}/v1/chat/completions, e.g. url http://localhost:8080.
Both are asked for JSON output; plan.parse_plan() checks whatever comes back.
"""
import json
import urllib.request


class LocalLLM:
    def __init__(self, api="ollama", url="http://localhost:11434", model="qwen2.5:7b", timeout=60.0, temperature=0.2):
        if api not in ("ollama", "openai"):
            raise ValueError(f"api must be 'ollama' or 'openai', not {api!r}")
        self.api, self.url, self.model = api, url.rstrip("/"), model
        self.timeout, self.temperature = timeout, temperature

    def request(self, system, user):
        """(path, JSON body) of one chat request."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.api == "ollama":
            return "/api/chat", {"model": self.model, "messages": messages, "stream": False, "format": "json",
                                 "options": {"temperature": self.temperature}}
        return "/v1/chat/completions", {"model": self.model, "messages": messages, "temperature": self.temperature,
                                        "response_format": {"type": "json_object"}}

    @staticmethod
    def reply_text(api, reply):
        """The model's text from a server reply."""
        if api == "ollama":
            return reply["message"]["content"]
        return reply["choices"][0]["message"]["content"]

    def chat(self, system, user):
        path, body = self.request(system, user)
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return self.reply_text(self.api, json.loads(r.read()))
