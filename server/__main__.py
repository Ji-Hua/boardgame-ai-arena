"""``python -m server``: serve on LAB_HOST:LAB_PORT (default 127.0.0.1:8890). LAB_SYNC_SECONDS > 0 also copies from the old system."""
import logging
import os

import uvicorn

from .app import create_app

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
uvicorn.run(create_app(), host=os.environ.get('LAB_HOST', '127.0.0.1'), port=int(os.environ.get('LAB_PORT', '8890')), access_log=False)
