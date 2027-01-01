"""Local model allowlists: a loopback Ollama endpoint can still serve cloud aliases."""

import re


_CLOUD_ALIAS = re.compile(r"(?:^|[:/_-])cloud(?:$|[:/@._-])", re.IGNORECASE)


def is_cloud_alias(model: str) -> bool:
    return _CLOUD_ALIAS.search(model) is not None


def trusted_model_names(value: object, defaults: tuple[str, ...]) -> frozenset[str]:
    if value is None:
        return frozenset(defaults)
    if not isinstance(value, list) or any(not isinstance(name, str) or not name or name.strip() != name
                                          for name in value):
        raise ValueError("local_models must be a list of exact local model names")
    return frozenset(value)
