"""Root conftest.py for pytest configuration.

Ensures the project root is on sys.path so that 'src' package imports
resolve correctly regardless of how pytest is invoked.
"""
import sys
from pathlib import Path

import pytest

# Add project root to sys.path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "property: mark test as a property-based test (Hypothesis)"
    )
