"""Index, edit, search, verify and publish floating-point weight archives.

    with Archive("path/to/model") as model:
        print(model.recommend(), model.stats())
        model.write("greeting", "Hello from the weights!")
        print(model.query("greeting"))
        model.save("new-checkpoint")

    with Archive("new-checkpoint") as model:
        model.clean().save("restored-checkpoint")

Keep carvelm.json and carvelm.restore beside the edited weights. The recovery
file stores the original low bits for every touched range, including deletions.
Archives created in v0.1.0 need clean(base="path/to/original") instead.

See python -m carvelm --help for the CLI. Edits live in private memory until saved.
"""

from .archive import Archive
from .hub import HubReader, HTTPReader
from .legacy import import_late2
from .inference import CustomEndpoint, Endpoint, Local, compare, verify_accuracy
from .server import create_app

__all__ = [
    "Archive",
    "HubReader",
    "HTTPReader",
    "import_late2",
    "CustomEndpoint",
    "Endpoint",
    "Local",
    "compare",
    "verify_accuracy",
    "create_app",
]
