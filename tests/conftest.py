"""Pytest configuration for scint-fibre-fastsim.

Tests marked ``slow`` (the long variants of a check that pull-request CI runs in a smaller form) run only with
``--runslow``, as the nightly workflow does."""
import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long variant of a check; runs with --runslow (nightly)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow: pass --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
