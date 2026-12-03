"""Offline stand-ins so the pipeline can be tested without downloads or API keys."""
import re
import zlib

import numpy as np

STOP = set("the a an is are of to in for on and or what how many much who does do be by at with from can per it "
           "as that this before after than must should will which when where there their its company".split())


class FakeEmbedder:
    """Hashed bag-of-words embeddings (deterministic). Real runs use Sentence Transformers."""
    dim = 512

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if w in STOP:
                    continue
                if len(w) > 3:
                    w = w.rstrip("s")
                out[i, zlib.crc32(w.encode()) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


class FakeLLM:
    def __init__(self, reply="According to sample.pdf, page 2: 18 days."):
        self.reply, self.calls, self.last_prompt, self.last_system = reply, 0, None, None

    def generate(self, prompt, system):
        self.calls += 1
        self.last_prompt, self.last_system = prompt, system
        return self.reply
