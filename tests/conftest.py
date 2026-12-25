import os

import pytest

# The A2A SDK opens spans of its own, and asks OpenTelemetry for a tracer in the clean-up
# of its tasks. OpenTelemetry hands tracers out under a lock that is not reentrant. The
# tests drop whole partners with tasks still open, so Python may run that clean-up in a
# garbage collection inside the lock, and the test then waits for itself for ever. Our
# own spans (seamkit/tracing.py) are unaffected. Set before the SDK is first imported.
os.environ["OTEL_INSTRUMENTATION_A2A_SDK_ENABLED"] = "false"


@pytest.fixture
def anyio_backend() -> str:
    # The A2A SDK and LangGraph's async API both run on asyncio.
    return "asyncio"
