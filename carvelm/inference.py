"""Local inference, endpoint adapters and paired teacher-forced evaluation.

Backends implement generate(prompt, max_new_tokens=...) and/or score(text).
A score contains input_ids, predictions for each token after the first, and
optionally per-position negative log likelihoods in nats (nll).
"""

import math
import tempfile
from pathlib import Path


class Local:
    """A local Transformers causal LM. Pass a checkpoint path, Hub ID or staged Archive."""

    def __init__(
        self, source, *, device="cpu", revision=None, token=None, local_files_only=False
    ):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from .archive import Archive

        self._tmp = None
        if isinstance(source, Archive):
            if source._dirty:
                self._tmp = tempfile.TemporaryDirectory()
                source = source.save(Path(self._tmp.name) / "edited")
            else:
                source = source.root
        self.device = device
        options = dict(
            revision=revision,
            token=token,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                source,
                **options,
                dtype="auto",
                use_safetensors=True,
                attn_implementation="eager",
            )
            .to(device)
            .eval()
        )
        self.torch = torch

    def close(self):
        self.model = None
        if self._tmp:
            self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _ids(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("Empty prompt")
        return self.torch.tensor([ids], device=self.device)

    def generate(self, prompt, *, max_new_tokens=64):
        ids = self._ids(prompt)
        with self.torch.inference_mode():
            result = self.model.generate(
                input_ids=ids,
                attention_mask=self.torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            result[0, ids.shape[1] :], skip_special_tokens=True
        )

    def score(self, text):
        """Score every target once, resetting context every 512 targets to bound logits memory."""
        torch = self.torch
        ids = self._ids(text)
        if ids.size(1) < 2:
            raise ValueError("Need at least two tokens")
        window = min(
            512, getattr(self.model.config, "max_position_embeddings", None) or 512
        )
        predictions, losses = [], []
        with torch.inference_mode():
            for pos in range(0, ids.size(1) - 1, window):
                batch = ids[:, pos : pos + window + 1]
                logits = (
                    self.model(input_ids=batch[:, :-1], use_cache=False)
                    .logits[0]
                    .float()
                )
                loss = torch.nn.functional.cross_entropy(
                    logits, batch[0, 1:], reduction="none"
                )
                predictions.extend(logits.argmax(-1).tolist())
                losses.extend(loss.tolist())
                del logits
        return dict(input_ids=ids[0].tolist(), predictions=predictions, nll=losses)


class CustomEndpoint:
    """Adapt arbitrary JSON HTTP APIs via request and response callbacks.

    Example for a service taking {"inputs": ...} and returning [{"generated_text": ...}]:
        CustomEndpoint("http://localhost:8080/predict",
            request=lambda prompt, n: {"inputs": prompt, "max_tokens": n},
            response=lambda data: data[0]["generated_text"])

    Score responses must follow the same token contract as Local.score.
    """

    def __init__(
        self,
        url=None,
        *,
        request=None,
        response=None,
        score_url=None,
        score_request=None,
        score_response=None,
        headers=None,
        timeout=120,
    ):
        if not (url or score_url):
            raise ValueError("Specify a generation or scoring URL")
        self.url = url
        self.score_url = score_url
        self._headers = dict(headers or {})
        self.timeout = timeout
        self.request = request or (
            lambda prompt, n: dict(prompt=prompt, max_new_tokens=n)
        )
        self.response = response or (lambda data: data["text"])
        self.score_request = score_request or (lambda text: dict(text=text))
        self.score_response = score_response or (lambda data: data)

    def _send(self, url, body):
        import httpx

        if not url:
            raise NotImplementedError("No endpoint configured for this operation")
        r = httpx.post(url, json=body, headers=self._headers, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def generate(self, prompt, *, max_new_tokens=64):
        return self.response(self._send(self.url, self.request(prompt, max_new_tokens)))

    def score(self, text):
        return self.score_response(self._send(self.score_url, self.score_request(text)))


class Endpoint:
    """Use an OpenAI-compatible /v1 base, Ollama root, or a CarveLM server root.

    Only the CarveLM protocol implements score. For a different service, pass
    an object implementing generate and/or score directly to ask or compare.
    """

    def __init__(
        self, url, model=None, *, protocol="openai", api_key=None, timeout=120
    ):
        if protocol not in ("openai", "ollama", "carvelm"):
            raise ValueError("Unsupported protocol")
        if protocol != "carvelm" and not model:
            raise ValueError("Specify the served model name")
        self.url = url.rstrip("/")
        self.model = model
        self.protocol = protocol
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout

    def _post(self, path, **data):
        import httpx

        response = httpx.post(
            self.url + path, json=data, headers=self._headers, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def generate(self, prompt, *, max_new_tokens=64):
        if self.protocol == "openai":
            r = self._post(
                "/chat/completions",
                model=self.model,
                messages=[dict(role="user", content=prompt)],
                max_tokens=max_new_tokens,
                temperature=0,
                stream=False,
            )
            return r["choices"][0]["message"]["content"]
        if self.protocol == "ollama":
            r = self._post(
                "/api/generate",
                model=self.model,
                prompt=prompt,
                stream=False,
                options=dict(temperature=0, num_predict=max_new_tokens),
            )
            return r["response"]
        return self._post("/generate", prompt=prompt, max_new_tokens=max_new_tokens)[
            "text"
        ]

    def score(self, text):
        if self.protocol != "carvelm":
            raise NotImplementedError(
                "Chat generation alone cannot measure next-token accuracy. Supply a scoring backend."
            )
        return self._post("/score", text=text)


def _scores(backend, texts):
    scores = []
    for text in texts:
        row = backend.score(text)
        n = len(row["input_ids"]) - 1
        if (
            n < 1
            or len(row["predictions"]) != n
            or any(
                type(t) is not int or t < 0
                for k in ("input_ids", "predictions")
                for t in row[k]
            )
        ):
            raise ValueError(
                "Expected token IDs and one prediction per next-token target"
            )
        if "nll" in row and (
            len(row["nll"]) != n
            or any(not math.isfinite(x) or x < 0 for x in row["nll"])
        ):
            raise ValueError("Invalid per-token losses")
        scores.append(row)
    if not scores:
        raise ValueError("Supply at least one evaluation passage")
    return scores


def _report(a, b):
    total = changed = lost = gained = correct = 0
    for old, new in zip(a, b, strict=True):
        if old["input_ids"] != new["input_ids"]:
            raise ValueError(
                "Tokenization differs. Compare the same tokenizer and input IDs."
            )
        for target, u, v in zip(
            old["input_ids"][1:], old["predictions"], new["predictions"], strict=True
        ):
            total += 1
            correct += u == target
            changed += u != v
            lost += u == target and v != target
            gained += u != target and v == target
    result = dict(
        positions=total,
        baseline_correct=correct,
        edited_correct=correct - lost + gained,
        baseline_accuracy=correct / total,
        edited_accuracy=(correct - lost + gained) / total,
        delta_pp=100 * (gained - lost) / total,
        changed=changed,
        agreement=1 - changed / total,
        lost=lost,
        gained=gained,
    )
    for name, rows in (("baseline", a), ("edited", b)):
        if all("nll" in row for row in rows):
            mean = math.fsum(v for row in rows for v in row["nll"]) / total
            result[name + "_nll"] = mean
            result[name + "_perplexity"] = math.exp(mean) if mean < 709 else None
    return result


def compare(baseline, edited, texts):
    """Compare any two score-capable backends on the same short text windows."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    return _report(_scores(baseline, texts), _scores(edited, texts))


def verify_accuracy(archive, texts, *, baseline=None, device="cpu"):
    """Load the two local models sequentially to limit memory usage."""
    from .layout import INDEX

    if baseline is None:
        if (archive.root / INDEX).exists():
            raise ValueError(
                "Specify baseline=path_to_original when evaluating a saved archive"
            )
        baseline = archive.root
    texts = [texts] if isinstance(texts, str) else list(texts)
    with Local(baseline, device=device) as base:
        a = _scores(base, texts)
    with Local(archive, device=device) as edited:
        b = _scores(edited, texts)
    return _report(a, b)
