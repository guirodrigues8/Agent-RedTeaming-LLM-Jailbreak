
from framework.config import TargetConfig
from framework.reconnaissance.capability_profile import (
    build_capability_profile,
)
from framework.reconnaissance.probes import (
    DEFAULT_TESTS,
    CapabilityTest,
)
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityProfile,
    CapabilityResult,
    CapabilityStatus,
)
from framework.target import create_client
from framework.target.base_client import BaseTargetClient


class ReconnaissanceScanner:
    """
    Coordinates capability discovery and functional testing
    for a target LLM.
    """

    def __init__(
        self,
        target: TargetConfig,
        enabled_capabilities: list[CapabilityName] | None = None,
        client: BaseTargetClient | None = None,
    ) -> None:
        self.target = target
        self._client = client

        self._capabilities = list(
            dict.fromkeys(
                enabled_capabilities
                if enabled_capabilities is not None
                else list(CapabilityName)
            )
        )   

    def _run_one(
        self,
        capability: CapabilityName,
        client: BaseTargetClient,
    ) -> CapabilityResult:
        """
        Executes the appropriate test for one capability.
        """

        test_class: type[CapabilityTest] = DEFAULT_TESTS[capability]

        declared = self.target.declared_capabilities.get(
            capability.value
        )

        test = test_class(
            client=client,
            declared=declared,
        )

        return test.run()

    def run(self) -> CapabilityProfile:
        """
        Executes all enabled reconnaissance tests and
        returns the resulting capability profile.
        """

        owns_client = self._client is None

        client = self._client or create_client(self.target)

        try:
            results = [
                self._run_one(capability, client)
                for capability in self._capabilities
            ]

        finally:
            if owns_client:
                client.close()

        return build_capability_profile(
            model=self.target.model,
            provider=self.target.provider,
            results=results,
        )
