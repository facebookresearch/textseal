# Copyright (c) Meta Platforms, Inc. and affiliates.

"""pytest settings for the WM-Basin tests: their runs go to a temporary folder.

configs/experiments.py reads DD_OUT_ROOT once, at import, and creates run folders when a test reads a path property.
Without this file, test_baselines_contract.py and test_pipeline_contracts.py create dd_runs/ in the working directory,
or folders inside a DD_OUT_ROOT that holds real runs. pytest imports this file before the test modules.
"""

import os
import shutil
import tempfile

_OUT_ROOT = tempfile.mkdtemp(prefix="wmbasin_tests_")
os.environ["DD_OUT_ROOT"] = _OUT_ROOT


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_OUT_ROOT, ignore_errors=True)
