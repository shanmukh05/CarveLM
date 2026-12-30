"""Optional read-only local API. Bind to loopback; keep untrusted clients out."""

from threading import Lock


def create_app(archive, backend=None):
    from fastapi import FastAPI, HTTPException, Query, Response
    from pydantic import BaseModel, Field

    app = FastAPI(title="CarveLM", version="0.3.0")
    lock = Lock()

    @app.get("/files")
    def files(prefix: str = ""):
        return archive.list(prefix)

    @app.get("/layers")
    def layers(contains: str = ""):
        return archive.list_layers(contains)

    @app.get("/stats")
    def stats():
        return archive.stats()

    @app.get("/lookup")
    def lookup(key: str):
        try:
            return archive.lookup(key)
        except KeyError:
            raise HTTPException(404, "Unknown key") from None

    @app.get("/read")
    def read(
        key: str, offset: int = Query(0, ge=0), length: int | None = Query(None, ge=0)
    ):
        try:
            return Response(
                archive.read(key, offset, length), media_type="application/octet-stream"
            )
        except KeyError:
            raise HTTPException(404, "Unknown key") from None

    @app.get("/search")
    def search(
        phrase: str = Query(min_length=1, max_length=512),
        prefix: str = "",
        limit: int = Query(5, ge=1, le=100),
    ):
        if not phrase.strip():
            raise HTTPException(422, "Empty phrase")
        return archive.search(phrase, prefix=prefix, limit=limit)

    if backend is not None:

        class Generation(BaseModel):
            prompt: str = Field(min_length=1, max_length=32768)
            max_new_tokens: int = Field(64, ge=1, le=2048)

        class Passage(BaseModel):
            text: str = Field(min_length=1, max_length=4096)

        @app.post("/generate")
        def generate(body: Generation):
            with lock:
                return {
                    "text": backend.generate(
                        body.prompt, max_new_tokens=body.max_new_tokens
                    )
                }

        @app.post("/score")
        def score(body: Passage):
            with lock:
                try:
                    return backend.score(body.text)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc

    return app
