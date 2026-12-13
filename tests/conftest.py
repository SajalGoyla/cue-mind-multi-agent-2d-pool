import os

import pytest

os.environ.setdefault("PYTHONIOENCODING", "utf-8")


@pytest.fixture(scope="session", autouse=True)
def _warm_jit():
    """Compile pooltool's Numba kernels once per test session.

    The demo's log-reading tests do not need the simulator at all, so a missing
    pooltool is not fatal here: those tests still run (which is what CI does), and
    anything that genuinely needs the physics fails on its own import, loudly.
    """
    try:
        from cuemind.sim.execute import warm_up
    except ImportError:
        return

    warm_up()
