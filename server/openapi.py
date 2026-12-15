"""Write the API description the website's types are generated from: ``python -m server.openapi``."""
import json
from pathlib import Path
import tempfile

from .app import create_app

TARGET = Path(__file__).parent / 'openapi.json'


def text():
    with tempfile.TemporaryDirectory() as folder:
        return json.dumps(create_app(Path(folder) / 'empty.sqlite', 0).openapi(), indent=1, sort_keys=True) + '\n'


if __name__ == '__main__':
    TARGET.write_text(text())
