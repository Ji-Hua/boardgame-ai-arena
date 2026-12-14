"""The old service entry points refuse to run in this copy; their own tests may still run them on temporary data."""
import os

os.environ.setdefault('QUORIDOR_LEGACY_OK', '1')
