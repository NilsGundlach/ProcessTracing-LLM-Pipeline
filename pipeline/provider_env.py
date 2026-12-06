"""Lädt nutzerseitige Provider-Schlüssel aus einer lokalen Projekt-.env."""

from pathlib import Path

from dotenv import load_dotenv


def load_provider_env(project_root: str | Path) -> None:
    """Lädt .env aus Projekt-Root sowie optional ~/.env ohne bestehende Variablen zu überschreiben."""
    env_path = Path(project_root) / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)
    home_env = Path.home() / ".env"
    if home_env.is_file() and home_env != env_path:
        load_dotenv(dotenv_path=home_env, override=False)
