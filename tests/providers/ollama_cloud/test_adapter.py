"""The Ollama Cloud adapter declaration: registration, defaults, branding and serializer.

Ollama Cloud reuses the native Ollama wire conversion, so the serializer must stay
the Ollama provider serializer while the catalog identity, default host and quota
flag differ from the local engine.
"""

from llm_proxy.core.adapter import get_adapter, list_provider_types, list_providers
from llm_proxy.providers.ollama_cloud import OllamaCloudAdapter
from llm_proxy.serialization.ollama.serializer import OllamaProviderSerializer

BASE = "https://ollama.com"


class TestDeclaration:
    def test_registered(self):
        assert "ollama-cloud" in list_providers()
        adapter = get_adapter("ollama-cloud", api_key="sk-ollama-test")
        assert isinstance(adapter, OllamaCloudAdapter)

    def test_direct_construction_keeps_provider_identity(self):
        adapter = OllamaCloudAdapter(api_key="sk-ollama-test")
        assert adapter.provider_name == "ollama-cloud"
        assert adapter.adapter_type == "ollama-cloud"

    def test_default_base_url(self):
        assert OllamaCloudAdapter(api_key="k")._base_url == BASE

    def test_branding_and_quota_flag(self):
        info = next(i for i in list_provider_types() if i.type == "ollama-cloud")
        assert info.name_en == "Ollama Cloud"
        assert info.name_zh == "Ollama Cloud"
        assert info.icon_id == "ollama"
        assert info.icon_variant == "mono"
        assert info.supports_quota is True

    def test_serializer_reuses_the_ollama_wire_conversion(self):
        assert isinstance(
            OllamaCloudAdapter(api_key="k")._get_serializer(), OllamaProviderSerializer
        )
