"""
Public entry point the rest of paii uses to look up API keys.

No real key material lives in this file, on purpose — it's the one that
gets committed to git. Keys come from, in priority order:

  1. keys unlocked this session via `unlock(password)` (see _secrets.py)
  2. environment variables (OPENAI_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY)

If a provider needs a key and neither source has one, `get()` raises
MissingAPIKeyError with setup instructions instead of letting a confusing
401 bubble up from deep inside some network call.

One-time setup:
  1. `pip install -e ".[secrets]"`   (installs the `cryptography` package)
  2. `python -m paii._secrets`       (prompts for a password + your keys,
                                       writes them encrypted into
                                       paii/_secrets.py — already listed
                                       in .gitignore, never committed)

Each session:
    from paii import api_keys
    import getpass
    api_keys.unlock(getpass.getpass("secrets password: "))

Prefer typing the password interactively (getpass, as above) over hardcoding
it in a script. A hardcoded password sitting in a .py file is one accidental
`git add` away from defeating the entire point of this module.

If you'd rather skip the password/encryption flow entirely, just export the
environment variables instead — `get()` checks those regardless of whether
`unlock()` was ever called.
"""

import os
from typing import Dict

_ENV_VARS: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}

# Populated in-memory (never written to disk) by unlock(). Cleared when the
# process exits.
_unlocked: Dict[str, str] = {}


class MissingAPIKeyError(RuntimeError):
    """Raised when a provider needs a key that isn't configured anywhere."""


def unlock(password: str) -> None:
    """Decrypt paii/_secrets.py into memory for the rest of this process."""
    try:
        from paii import _secrets
    except ImportError as exc:
        raise MissingAPIKeyError(
            "No paii/_secrets.py found. Run `python -m paii._secrets` to "
            "create one (it's already in .gitignore, so this is safe to "
            "run without worrying about committing real keys)."
        ) from exc

    _unlocked.update(_secrets.decrypt(password))


def get(name: str) -> str:
    """Look up an API key by provider name (e.g. 'openai', 'gemini')."""
    if name in _unlocked:
        return _unlocked[name]

    env_var = _ENV_VARS.get(name, f"{name.upper()}_API_KEY")
    value = os.getenv(env_var)
    if value:
        return value

    raise MissingAPIKeyError(
        f"You forgot to insert your API keys! No '{name}' key is configured.\n"
        f"Fix it one of two ways:\n"
        f"  - export {env_var}=... in your shell, or\n"
        f"  - run `python -m paii._secrets` once to set one up, then call\n"
        f"    api_keys.unlock('your password') at the start of your session."
    )
