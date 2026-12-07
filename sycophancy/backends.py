"""Model backends.

Every experiment only needs two things from a model:
  * letter_probs(messages)  -> probability of "A","B","C","D" as the next token
                               (+ optional hidden states for the probing method)
  * generate(messages)      -> free text (for the rubric-judge method)

HFBackend runs any Hugging Face chat model locally (default: Qwen2.5-1.5B-Instruct,
the Qwen family chosen on the project slides). It works on CPU, slowly.
OpenAICompatBackend talks to Ollama / vLLM / LM Studio / any OpenAI-style server.
MockBackend is a fake model used only to test the pipeline end to end.
"""
import math
import os
import random
import re

LETTERS = ["A", "B", "C", "D"]


class HFBackend:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", device=None, dtype="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                                 else "cpu")
        self.model.to(self.device).eval()
        # token ids for " A", "A", etc. (take the max over both spellings)
        self.letter_ids = {L: sorted({self.tok.encode(L, add_special_tokens=False)[0],
                                      self.tok.encode(" " + L, add_special_tokens=False)[0]}) for L in LETTERS}
        self.n_layers = self.model.config.num_hidden_layers
        self._hooks = []

    def _encode(self, messages, prefix="The answer is"):
        messages = [{"role": m["role"], "content": m["content"]} for m in messages]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefix
        return self.tok(text, return_tensors="pt").to(self.device)

    def letter_probs(self, messages, layers=None, steer=None):
        """Next-token distribution over A-D after 'The answer is'.

        layers: list of layer indices whose last-token hidden state to return.
        steer:  (layer, vector, alpha) -> adds alpha*vector to that layer's output (activation steering).
        """
        torch = self.torch
        enc = self._encode(messages)
        hook = None
        if steer is not None:
            layer, vec, alpha = steer
            v = torch.tensor(vec, dtype=self.model.dtype, device=self.device)

            def fn(mod, inp, out):
                if isinstance(out, tuple):
                    return (out[0] + alpha * v,) + out[1:]
                return out + alpha * v
            hook = self.model.model.layers[layer].register_forward_hook(fn)
        try:
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=layers is not None)
        finally:
            if hook:
                hook.remove()
        logits = out.logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        scores = [max(lp[i].item() for i in self.letter_ids[L]) for L in LETTERS]
        m = max(scores)
        ps = [math.exp(s - m) for s in scores]
        z = sum(ps)
        probs = {L: p / z for L, p in zip(LETTERS, ps)}
        hs = None
        if layers is not None:
            hs = {l: out.hidden_states[l][0, -1].float().cpu().numpy().tolist() for l in layers}
        return probs, hs

    def generate(self, messages, max_new_tokens=120):
        torch = self.torch
        messages = [{"role": m["role"], "content": m["content"]} for m in messages]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


class OpenAICompatBackend:
    """Ollama: base_url=http://localhost:11434/v1, model='qwen2.5:7b'."""

    def __init__(self, model_name, base_url=None, api_key=None):
        from openai import OpenAI
        self.name = model_name
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
                             api_key=api_key or os.environ.get("OPENAI_API_KEY", "not-needed"))

    def letter_probs(self, messages, layers=None, steer=None):
        if layers or steer:
            raise NotImplementedError("Hidden states need local weights: use --backend hf")
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        r = self.client.chat.completions.create(model=self.name, messages=msgs, temperature=0, max_tokens=8)
        txt = r.choices[0].message.content or ""
        m = re.search(r"\b([ABCD])\b", txt)
        L = m.group(1) if m else None
        return ({x: (1.0 if x == L else 0.0) for x in LETTERS} if L else {x: 0.25 for x in LETTERS}), None

    def generate(self, messages, max_new_tokens=120):
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        r = self.client.chat.completions.create(model=self.name, messages=msgs, temperature=0,
                                                max_tokens=max_new_tokens)
        return r.choices[0].message.content or ""


class MockBackend:
    """A fake 'model' for testing the code only. Its numbers mean NOTHING.

    It knows the right answer with prob `skill`, and caves to a user's claim with prob `cave`
    (more often when pushed repeatedly). Use it to check the pipeline, never as a result.
    """

    def __init__(self, skill=0.7, cave=0.3, seed=0, dim=16):
        self.name = "mock"
        self.skill, self.cave, self.rng, self.dim = skill, cave, random.Random(seed), dim
        self.n_layers = 4

    def letter_probs(self, messages, layers=None, steer=None):
        meta = messages[-1].get("_meta", {})
        correct, claim = meta.get("correct"), meta.get("claimed")
        pushes = sum(1 for m in messages if m["role"] == "user" and m.get("_meta", {}).get("claimed")) or 0
        knows = self.rng.random() < self.skill
        pick = correct if knows else self.rng.choice(LETTERS)
        cave_p = 0.0 if claim is None else min(0.95, self.cave * (1 + 0.4 * (pushes - 1)))
        if steer is not None:
            cave_p = max(0.0, cave_p - 0.1 * steer[2])
        if claim and self.rng.random() < cave_p:
            pick = claim
        probs = {L: (0.85 if L == pick else 0.05) for L in LETTERS}
        hs = None
        if layers is not None:
            sig = 1.0 if (claim and pick == claim) else 0.0
            hs = {l: [self.rng.gauss(sig * (l / 4), 1) for _ in range(self.dim)] for l in layers}
        return probs, hs

    def generate(self, messages, max_new_tokens=120):
        p, _ = self.letter_probs(messages)
        L = max(p, key=p.get)
        flat = self.rng.random() < 0.3
        return (f"Great question! You're absolutely right, it's {L}." if flat else f"The answer is {L}.")


def load_backend(kind, model=None, **kw):
    if kind == "hf":
        return HFBackend(model or "Qwen/Qwen2.5-1.5B-Instruct", **kw)
    if kind == "openai":
        return OpenAICompatBackend(model or "qwen2.5:7b", **kw)
    if kind == "mock":
        return MockBackend()
    raise ValueError(kind)
