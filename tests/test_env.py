"""Offline tests for environment-based provider configuration in env.py."""

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_dependency_stubs() -> None:
    """Install minimal stubs when openai/openai-agents are not installed."""

    openai_module = types.ModuleType("openai")

    class AsyncOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.api_key = kwargs.get("api_key")
            self.base_url = kwargs.get("base_url")

    class AsyncAzureOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.api_key = kwargs.get("api_key")
            self.base_url = kwargs.get("azure_endpoint")

    openai_module.AsyncOpenAI = AsyncOpenAI
    openai_module.AsyncAzureOpenAI = AsyncAzureOpenAI
    sys.modules["openai"] = openai_module

    agents_module = types.ModuleType("agents")
    agents_module.__path__ = []
    models_module = types.ModuleType("agents.models")
    models_module.__path__ = []
    provider_module = types.ModuleType("agents.models.openai_provider")

    class OpenAIProvider:
        def __init__(self, openai_client=None, **kwargs):
            self.openai_client = openai_client
            self.kwargs = kwargs

    provider_module.OpenAIProvider = OpenAIProvider

    run_module = types.ModuleType("agents.run")

    class RunConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            for key, value in kwargs.items():
                setattr(self, key, value)

    run_module.RunConfig = RunConfig

    sys.modules["agents"] = agents_module
    sys.modules["agents.models"] = models_module
    sys.modules["agents.models.openai_provider"] = provider_module
    sys.modules["agents.run"] = run_module


try:
    import openai  # noqa: F401
    import agents  # noqa: F401
    import agents.models.openai_provider  # noqa: F401
    import agents.run  # noqa: F401
except ModuleNotFoundError:
    _install_dependency_stubs()

import env


def _client_base_url(client) -> str:
    base_url = getattr(client, "base_url", None)
    return str(base_url).rstrip("/") if base_url else ""


class ProviderConfigTests(unittest.TestCase):
    def test_orcarouter_client_and_default_model(self):
        with mock.patch.dict(os.environ, {"ORCA_API_KEY": "dummy-orca-key"}, clear=True):
            client = env.get_client()
            self.assertEqual(type(client).__name__, "AsyncOpenAI")
            self.assertEqual(client.api_key, "dummy-orca-key")
            self.assertEqual(_client_base_url(client), env.ORCA_DEFAULT_API_BASE_URL)
            self.assertEqual(env.get_model(), "orcarouter/auto")

    def test_orcarouter_model_and_base_url_overrides(self):
        environment = {
            "ORCA_API_KEY": "dummy-orca-key",
            "ORCA_MODEL": "openai/gpt-5.5",
            "ORCA_BASE_URL": "https://orca.internal.example/",
            "ORCA_API_BASE_URL": "https://api.internal.example/v1/",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            client = env.get_client()
            self.assertEqual(env.get_model(), "openai/gpt-5.5")
            self.assertEqual(_client_base_url(client), "https://api.internal.example/v1")

    def test_orcarouter_shared_base_url_fallback(self):
        environment = {
            "ORCA_API_KEY": "dummy-orca-key",
            "ORCA_BASE_URL": "https://orca.internal.example/",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            client = env.get_client()
            self.assertEqual(
                _client_base_url(client), "https://orca.internal.example/v1"
            )

    def test_orcarouter_rejects_insecure_remote_base_url(self):
        environment = {
            "ORCA_API_KEY": "dummy-orca-key",
            "ORCA_API_BASE_URL": "http://remote.example/v1",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            with self.assertRaises(ValueError):
                env.get_client()

    def test_orcarouter_rejects_credentials_in_base_url(self):
        environment = {
            "ORCA_API_KEY": "dummy-orca-key",
            "ORCA_API_BASE_URL": "https://user:pass@remote.example/v1",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            with self.assertRaises(ValueError):
                env.get_client()

    def test_orcarouter_allows_loopback_http_base_url(self):
        environment = {
            "ORCA_API_KEY": "dummy-orca-key",
            "ORCA_API_BASE_URL": "http://127.0.0.1:8080/v1",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            client = env.get_client()
            self.assertEqual(_client_base_url(client), "http://127.0.0.1:8080/v1")

    def test_orcarouter_precedes_openai_and_leaves_openai_default_model(self):
        environment = {
            "ORCA_API_KEY": "dummy-orca-key",
            "OPENAI_API_KEY": "dummy-openai-key",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            client = env.get_client()
            self.assertEqual(client.api_key, "dummy-orca-key")
            self.assertEqual(env.get_model(), "orcarouter/auto")

        with mock.patch.dict(
            os.environ, {"OPENAI_API_KEY": "dummy-openai-key"}, clear=True
        ):
            client = env.get_client()
            self.assertEqual(type(client).__name__, "AsyncOpenAI")
            self.assertEqual(client.api_key, "dummy-openai-key")
            self.assertEqual(env.get_model(), "gpt-5")

    def test_azure_configuration_keeps_precedence(self):
        environment = {
            "AZURE_OPENAI_ENDPOINT": "https://azure.example",
            "AZURE_OPENAI_API_KEY": "dummy-azure-key",
            "AZURE_API_VERSION": "2024-10-21",
            "AZURE_OPENAI_DEPLOYMENT": "deployment-name",
            "ORCA_API_KEY": "dummy-orca-key",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            client = env.get_client()
            self.assertEqual(type(client).__name__, "AsyncAzureOpenAI")
            self.assertEqual(env.get_model(), "deployment-name")

    def test_missing_configuration_error_mentions_orcarouter(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as context:
                env.get_client()
            self.assertIn("OrcaRouter", str(context.exception))

    def test_tracing_disabled_for_orcarouter_but_not_openai(self):
        with mock.patch.dict(os.environ, {"ORCA_API_KEY": "dummy-orca-key"}, clear=True):
            self.assertTrue(env.is_tracing_disabled())

        with mock.patch.dict(
            os.environ, {"OPENAI_API_KEY": "dummy-openai-key"}, clear=True
        ):
            self.assertFalse(env.is_tracing_disabled())

        with mock.patch.dict(
            os.environ,
            {
                "ORCA_API_KEY": "dummy-orca-key",
                "OPENAI_AGENTS_TRACING_DISABLED": "false",
            },
            clear=True,
        ):
            self.assertFalse(env.is_tracing_disabled())

    def test_setup_agents_config_for_orcarouter(self):
        with mock.patch.dict(os.environ, {"ORCA_API_KEY": "dummy-orca-key"}, clear=True):
            client, model, run_config = env.setup_agents_config()
            self.assertEqual(type(client).__name__, "AsyncOpenAI")
            self.assertEqual(model, "orcarouter/auto")
            self.assertEqual(run_config.model, model)
            self.assertTrue(run_config.tracing_disabled)


if __name__ == "__main__":
    unittest.main()
