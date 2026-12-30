"""Publish a single model revision or read just the requested weight ranges."""

import json
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.utils import build_hf_headers
from .reader import Reader, validate
from .layout import INDEX, RECOVERY


def publish(folder, repo_id, token, private, update, message, dry_run):
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    operations = [
        CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p))
        for p in sorted(folder.iterdir())
    ]
    if dry_run:
        return dict(
            repo_id=repo_id,
            private=private,
            update=update,
            files={op.path_in_repo: op.upload_info.size for op in operations},
            bytes=sum(op.upload_info.size for op in operations),
        )
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id, repo_type="model", private=private, exist_ok=update
    )
    info = api.model_info(repo_id)
    if private and not info.private:
        raise ValueError(
            "The existing repository is public. Pass private=False explicitly to publish."
        )
    # Keep unrelated repo files, but never mix old weight shards with new ones.
    existing = {s.rfilename for s in info.siblings or ()}
    stale = [
        s
        for s in existing
        if "/" not in s
        and (
            s.endswith(".safetensors")
            or s in ("model.safetensors.index.json", INDEX, RECOVERY)
        )
        and not (folder / s).exists()
    ]
    if stale:
        raise ValueError(
            f"Use a new repository to avoid stale model or archive files: {stale}"
        )
    return api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=operations,
        commit_message=message,
        parent_commit=info.sha,
    )


class HTTPReader(Reader):
    """Read a published directory via HTTP Range, including local static servers."""

    def __init__(self, url, *, api_key=None, timeout=60):
        import httpx

        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        url = url.rstrip("/")
        response = httpx.get(url + "/" + INDEX, headers=headers, timeout=timeout)
        response.raise_for_status()
        self._open(url, response.json(), headers, timeout)

    def _open(self, url, manifest, headers, timeout):
        self._base = url
        self._headers = headers
        self._layers = validate(manifest)
        self._files = manifest["files"]
        self.default_layers = tuple(manifest["default_layers"])
        self.bits = manifest["bits"]
        self.timeout = timeout

    def _fetch(self, shard, start, size):
        import httpx

        url = self._base + "/" + shard
        end = start + size - 1
        headers = {
            **self._headers,
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
        }
        with httpx.stream(
            "GET", url, headers=headers, follow_redirects=True, timeout=self.timeout
        ) as response:
            response.raise_for_status()
            if (
                response.status_code != 206
                or response.headers.get("content-range", "").split("/")[0]
                != f"bytes {start}-{end}"
            ):
                raise ValueError("Server did not honor the requested byte range")
            data = bytearray()
            for chunk in response.iter_raw():
                data.extend(chunk)
                if len(data) > size:
                    raise ValueError("Excess range data")
            return data


class HubReader(HTTPReader):
    """Pin a Hub commit, then fetch only the index and needed tensor bytes."""

    def __init__(self, repo_id, *, revision=None, token=None, timeout=60):
        self.repo_id = repo_id
        self.revision = HfApi(token=token).model_info(repo_id, revision=revision).sha
        if not self.revision:
            raise ValueError("Missing Hub commit")
        index = hf_hub_download(repo_id, INDEX, revision=self.revision, token=token)
        with open(index) as f:
            manifest = json.load(f)
        self._open(
            hf_hub_url(repo_id, INDEX, revision=self.revision).rsplit("/", 1)[0],
            manifest,
            build_hf_headers(token=token),
            timeout,
        )
