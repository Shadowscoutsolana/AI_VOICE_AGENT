"""quick_stt.py - Phase 5.1: don't make the caller wait for Deepgram to connect.

Pipecat's DeepgramSTTService connects in setup() and WAITS until the WebSocket is open
(measured 2026-12-12: 1.34 s from India). Nothing - not even the saved greeting, which
needs no speech recognition at all - can play until every processor's setup is done.
On a phone that's 1.3 s of dead air right after the call connects.

Fix: start the connection in the background and carry on. The greeting plays at once;
Deepgram is ready long before the caller finishes listening to it. Audio that arrives
before the connection is open is skipped (Pipecat's run_stt already does that), and a
caller doesn't answer a greeting they haven't heard yet.

Tied to Pipecat 1.18's DeepgramSTTService internals (_connection_handler,
_connection_settled) - re-check when upgrading Pipecat. Reconnects after an error
still wait, as before (only the FIRST connect is in the background).
"""

from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.stt_service import STTService


class QuickStartDeepgramSTTService(DeepgramSTTService):
    async def setup(self, setup: FrameProcessorSetup):
        await STTService.setup(self, setup)               # everything except the waiting connect
        self._quick_failure_tracker.reset()
        self._connection_settled.clear()
        self._connection_task = self.create_task(self._connection_handler())
