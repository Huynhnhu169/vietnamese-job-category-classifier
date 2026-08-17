import pytest

from src.generation.providers import MockProvider, ProviderError


def test_provider_error_is_sanitized_and_contains_no_secret():
    provider = MockProvider([])
    with pytest.raises(ProviderError) as error:
        provider.generate("system", "user")
    assert "secret" not in str(error.value).casefold()
