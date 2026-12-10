"""Default-off vLLM registration and the qualified 910B2 worker adapter."""

import hashlib
import inspect
from importlib.machinery import PathFinder, SourceFileLoader
import json
import logging
import os
import sys
from functools import wraps
from importlib.resources import files

LOGGER = logging.getLogger(__name__)
ENV = "VLLM_HUST_FIA_DECODE_REPLAY"
RUNNER_MODULE = "vllm_ascend.worker.model_runner_v1"
RUNNER_PATCH = "_hust_fia_decode_replay_installed"
RUNNER_ATTACH = "_hust_fia_decode_replay_attach"
RUNNER_POLICY = "_hust_fia_decode_replay_policy"


def _flag(name):
    return os.getenv(f"{ENV}_{name}", "0").strip().lower() in {"1", "true", "yes", "on"}


def _evidence(event, **fields):
    if _flag("EVIDENCE"):
        print(
            "FIA_MOD " + json.dumps({"event": event, "pid": os.getpid(), **fields}),
            file=sys.stderr,
            flush=True,
        )


def _verify_host(runner_type, attention_type):
    expected = json.loads(
        files(__package__).joinpath("host_contract.json").read_text(encoding="utf-8")
    )
    for cls, methods in (
        (runner_type, expected["runner"]),
        (attention_type, expected["attention"]),
    ):
        for name, fingerprint in methods.items():
            method = getattr(cls, name, None)
            try:
                source = (
                    inspect.getsource(inspect.unwrap(method))
                    if method is not None
                    else ""
                )
            except (OSError, TypeError):
                source = ""
            signature = hashlib.sha256(source.encode("utf-8")).hexdigest()
            if signature != fingerprint:
                raise RuntimeError(
                    f"FIA decode replay: unsupported host method {cls.__name__}.{name}"
                )


def policy_for(runner):
    """Return the worker policy after the offline engine has initialized its KV cache."""
    policy = getattr(runner, RUNNER_POLICY, None)
    if policy is None and (attach := getattr(runner, RUNNER_ATTACH, None)) is not None:
        policy = attach()
    return policy


def _install_runner(runner_type):
    from vllm.config import CUDAGraphMode
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

    if getattr(runner_type, RUNNER_PATCH, False):
        return
    _verify_host(runner_type, AscendAttentionBackendImpl)

    from .qasper_shared_kv_cache_ab import make_policies

    original_execute = runner_type.execute_model
    reported_routes = set()
    attached = False

    def note_replay(route):
        if route not in reported_routes:
            reported_routes.add(route)
            _evidence("runtime_effective", route=route)

    def attach(self):
        nonlocal attached
        if (policy := getattr(self, RUNNER_POLICY, None)) is not None:
            return policy
        config = self.vllm_config
        if (
            config.model_config.hf_config.model_type != "qwen3"
            or config.parallel_config.world_size != 1
            or config.speculative_config is not None
            or config.model_config.enforce_eager
            or config.compilation_config.cudagraph_mode
            != CUDAGraphMode.FULL_DECODE_ONLY
        ):
            LOGGER.info(
                "FIA decode replay skipped an ineligible model or graph configuration"
            )
            setattr(self, RUNNER_ATTACH, None)
            self.execute_model = original_execute.__get__(self)
            return None
        if attached:
            raise RuntimeError(
                "FIA decode replay supports one qualified worker per process"
            )

        # Capture the native bound method as the fallback. Installing before the
        # runner's own graph warmup can change the attention dispatch in its dummy runs.
        self.execute_model = original_execute.__get__(self)
        policy = make_policies(self, ("singleton",), on_replay=note_replay)["singleton"]
        setattr(self, RUNNER_POLICY, policy)
        policy[0].activate(True)
        attached = True
        _evidence("worker_attached")
        return policy

    @wraps(original_execute)
    def execute_model(self, *args, **kwargs):
        attach(self)
        return self.execute_model(*args, **kwargs)

    setattr(runner_type, RUNNER_ATTACH, attach)
    runner_type.execute_model = execute_model
    setattr(runner_type, RUNNER_PATCH, True)
    _evidence("installed", target=f"{RUNNER_MODULE}.NPUModelRunner.execute_model")


class _RunnerLoader(SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        _install_runner(module.NPUModelRunner)


class _RunnerFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != RUNNER_MODULE:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader):
            raise RuntimeError(
                "FIA decode replay could not locate the compatible Ascend runner"
            )
        spec.loader = _RunnerLoader(fullname, spec.loader.path)
        sys.meta_path.remove(self)
        return spec


def register():
    """Arm the patch without importing Ascend modules ahead of host initialization."""
    if _flag("KILL_SWITCH") or not _flag("ENABLE"):
        return
    if runner_module := sys.modules.get(RUNNER_MODULE):
        _install_runner(runner_module.NPUModelRunner)
    elif not any(isinstance(finder, _RunnerFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _RunnerFinder())
