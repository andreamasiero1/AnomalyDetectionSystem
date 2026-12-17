"""Funzioni di utilità condivise (caricamento config e gestione cartelle)."""

from pathlib import Path
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Carica il file di configurazione YAML e lo restituisce come dizionario."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"File di configurazione non trovato: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(dir_path: str) -> Path:
    """Crea la cartella se non esiste e ne restituisce il Path."""
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path
