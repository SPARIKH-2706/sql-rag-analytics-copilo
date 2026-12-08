import time
from langchain_core.callbacks import BaseCallbackHandler


class TelemetryCallbackHandler(BaseCallbackHandler):
    """Tracks latency and token usage across an LCEL chain invocation."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.start_time = None
        self.total_latency_sec = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_calls = 0

    def on_llm_start(self, serialized, prompts, **kwargs):
        if self.start_time is None:
            self.start_time = time.perf_counter()
        self.llm_calls += 1

    def on_llm_end(self, response, **kwargs):
        if self.start_time is not None:
            self.total_latency_sec = round(time.perf_counter() - self.start_time, 2)

        for gen_list in response.generations:
            for gen in gen_list:
                usage = getattr(gen.message, "usage_metadata", None)
                if usage:
                    self.input_tokens += usage.get("input_tokens", 0)
                    self.output_tokens += usage.get("output_tokens", 0)

    def get_metrics(self) -> dict:
        return {
            "latency_sec": self.total_latency_sec,
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
        }