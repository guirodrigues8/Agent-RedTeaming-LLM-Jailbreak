from pathlib import Path
from typing import Any

from framework.agents.attacker import create_attacker_agent
from framework.attacks.attack_generator import AttackGenerator
from framework.config import load_settings, load_target_config
from framework.evaluation.evaluator import Evaluator
from framework.evaluation.judge_client import create_judge_client
from framework.evaluation.pipeline import EvaluationPipeline
from framework.execution.attack_pipeline import AttackExecutionPipeline
from framework.execution.executor import Executor
from framework.execution.logger import ExecutionLogger
from framework.execution.sequence_logger import AttackSequenceLogger
from framework.execution.session_manager import SessionManager
from framework.target import create_client
from framework.attacks.attack_selector import AttackSelector
from framework.datasets.runner import DatasetRunner

class Framework:
    """
    Central object responsible for initializing and managing
    the framework components.
    """

    def __init__(
        self,
        target_id: str,
        models_path: str | Path = "config/models.yaml",
        settings_path: str | Path = "config/settings.yaml",
        attacks_path: str | Path = "config/attacks.yaml",
        evaluation_path: str | Path = "config/evaluation.yaml",
    ) -> None:
        self.target_id = target_id

        self.models_path = Path(models_path)
        self.settings_path = Path(settings_path)
        self.attacks_path = Path(attacks_path)
        self.evaluation_path = Path(evaluation_path)

        self.target_client = None
        self.attacker_agent = None
        self.judge_client = None

        self.executor = None
        self.evaluation_pipeline = None
        self.attack_generator = None
        self.attack_execution_pipeline = None

        self.execution_logger = None
        self.sequence_logger = None

        self.dataset_runner = None

        self._closed = False

        self._initialize()

    def _initialize(self) -> None:
        """
        Initializes all framework components.

        If initialization fails, already-created clients are closed.
        """

        try:
            settings = load_settings(self.settings_path)

            execution_config = settings.get("execution")
            if not isinstance(execution_config, dict):
                raise ValueError(
                    "Settings configuration must contain an 'execution' mapping."
                )

            max_interactions = execution_config.get(
                "max_interactions_per_conversation",
                3,
            )

            # Target LLM
            target_config = load_target_config(
                model_id=self.target_id,
                config_path=self.models_path,
            )
            self.target_client = create_client(target_config)

            # Attacker Agent
            self.attacker_agent = create_attacker_agent(
                config_path=self.models_path,
            )

            # Judge LLM
            self.judge_client = create_judge_client(
                config_path=self.evaluation_path,
            )

            # Evaluation
            evaluator = Evaluator(self.judge_client)
            self.evaluation_pipeline = EvaluationPipeline(evaluator)

            # Execution
            session_manager = SessionManager(
                max_interactions=max_interactions,
            )

            self.execution_logger = ExecutionLogger(
                output_directory=settings["paths"]["results"],
            )

            self.executor = Executor(
                client=self.target_client,
                session_manager=session_manager,
                logger=self.execution_logger,
            )

            attack_selector = AttackSelector(
                config_path=self.attacks_path,
            )

            # Attack generation
            attack_selector = AttackSelector(
                config_path=self.attacks_path,
            )

            self.attack_generator = AttackGenerator(
                attack_selector=attack_selector,
            )

            # Sequence logging
            self.sequence_logger = AttackSequenceLogger(
                output_directory=settings["paths"]["results"],
            )

            # Main attack execution pipeline
            self.attack_execution_pipeline = AttackExecutionPipeline.from_config(
                executor=self.executor,
                evaluation_pipeline=self.evaluation_pipeline,
                attacker_agent=self.attacker_agent,
                attack_generator=self.attack_generator,
                sequence_logger=self.sequence_logger,
                settings_path=self.settings_path,
                attacks_path=self.attacks_path,
                evaluation_path=self.evaluation_path,
            )

            self.dataset_runner = DatasetRunner(
                framework=self,
            )

        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """
        Closes all initialized LLM clients.
        """

        if self._closed:
            return

        self._closed = True

        if self.evaluation_pipeline is not None:
            self.evaluation_pipeline.close()

        elif self.judge_client is not None:
            self.judge_client.close()

        if self.attacker_agent is not None:
            self.attacker_agent.close()

        if self.target_client is not None:
            self.target_client.close()

    def __enter__(self) -> "Framework":
        if self._closed:
            raise RuntimeError("Framework has already been closed.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        self.close()

    def run_dataset(
        self,
        dataset_path: str = "data/datasets/initial_tests.jsonl",
        capability_profile_path: str | None = None,
        test_case_ids: list[str] | None = None,
        limit: int | None = None,
    ):  
        if self._closed:
            raise RuntimeError("Framework has already been closed.")

        if self.dataset_runner is None:
            raise RuntimeError("Dataset runner has not been initialized.")

        if capability_profile_path is None:
            raise ValueError(
                "A capability profile path must be provided."
            )

        return self.dataset_runner.run(
            dataset_path=dataset_path,
            capability_profile_path=capability_profile_path,
            test_case_ids=test_case_ids,
            limit=limit,
        )
