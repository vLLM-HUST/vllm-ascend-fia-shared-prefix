"""Check import-safe lifecycle and the installed bundle contract on CPU."""

import importlib.metadata
import json
import os
import unittest
from importlib.resources import files
from unittest.mock import patch

from vllm_ascend_fia_decode_replay import plugin


class PluginContractTest(unittest.TestCase):
    def test_wheel_discovery(self):
        name = "org.vllm-hust.ascend-fia-decode-replay"
        (entry,) = importlib.metadata.entry_points(
            group="vllm_hust.extension_bundles", name=name
        )
        manifest = json.loads(
            files(entry.load())
            .joinpath("vllm-hust-extension-v0.3.json")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["extension_id"], name)
        (general,) = importlib.metadata.entry_points(
            group="vllm.general_plugins", name="ascend_fia_decode_replay"
        )
        self.assertIs(general.load(), plugin.register)
        self.assertEqual(
            manifest["activation"]["entry_points"][0]["name"], general.name
        )
        self.assertEqual(len(manifest["resource_claims"]), 3)

    def test_default_off_and_kill_switch_avoid_host_imports(self):
        for env in (
            {},
            {plugin.ENV + "_ENABLE": "1", plugin.ENV + "_KILL_SWITCH": "1"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with patch(
                    "builtins.__import__", side_effect=AssertionError("host import")
                ):
                    plugin.register()

    def test_guard_rejects_unknown_host(self):
        class Runner:
            def load_model(self):
                pass

        with self.assertRaisesRegex(RuntimeError, "unsupported host method"):
            plugin._verify_host(Runner, object)
