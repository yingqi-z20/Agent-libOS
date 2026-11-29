"""Launch the project-scoped terminal workbench from the installed CLI."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from agent_libos import Runtime
from agent_libos.config import AgentLibOSConfig
from agent_libos.llm.user_profiles import UserLLMProfileStore
from agent_libos.models.exceptions import ValidationError
from agent_libos.substrate import LocalResourceProviderSubstrate


def _host_profiles(config: AgentLibOSConfig, workspace: Path) -> AgentLibOSConfig:
    profiles = UserLLMProfileStore(config=config)
    if profiles.path.resolve().is_relative_to(workspace):
        # A project may contain model-editable files. Only the Host can
        # configure provider endpoints and credential environment names.
        return config
    extra = profiles.load()
    if not extra:
        return config
    if extra.keys() & config.llm.profiles.keys():
        raise ValidationError("A user LLM profile conflicts with a configured profile")
    return replace(config, llm=replace(config.llm, profiles={**config.llm.profiles, **extra}))


def _close_runtime(runtime: Runtime) -> None:
    result = runtime.shutdown(actor="tui", reason="tui.closed")
    if result.get("ok") is not True:
        raise ValidationError("Terminal workbench Runtime shutdown is incomplete")


def _interactive_input(prompt: str) -> str:
    raise ValidationError("Answer the pending request in the terminal workbench")


def launch(
    project: str | Path,
    *,
    db: str | Path | None,
    config: AgentLibOSConfig,
    module_manifests: list[str],
    trusted_modules: list[str],
    trusted_module_sha256: list[str],
) -> None:
    """Own a Runtime for precisely the lifetime of the interactive terminal."""
    from .app import WorkbenchApp
    from .controller import Workbench
    from .history import History, project_runtime_path

    workspace = Path(project).expanduser().resolve()
    if not workspace.is_dir():
        raise ValidationError(f"Project directory does not exist: {workspace}")
    config = _host_profiles(config, workspace)
    substrate = LocalResourceProviderSubstrate(
        workspace, namespace=config.runtime.workspace_namespace, git_config=config.git,
    )
    # Human delivery records feed the structured, release-checked TUI view.
    # Printing raw provider writes here would corrupt the terminal and expose
    # content before that presentation check.
    substrate.human.output_sink = lambda message: None
    substrate.human.input_reader = _interactive_input
    target = db
    if db is None and config.runtime.store_backend == "sqlite" and config.runtime.local_store_target == "user":
        target = project_runtime_path(substrate.workspace_root)
    with ExitStack() as owned:
        runtime = Runtime.open(
            target, substrate=substrate, config=config, module_manifests=module_manifests,
            trusted_modules=trusted_modules, trusted_module_sha256=trusted_module_sha256,
        )
        owned.callback(_close_runtime, runtime)
        history = History(substrate.workspace_root, target, config=config)
        owned.callback(history.close)
        workbench = Workbench(runtime, history)
        owned.callback(workbench.close)
        WorkbenchApp(workbench).run()
