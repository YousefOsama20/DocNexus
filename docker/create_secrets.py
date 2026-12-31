"""Generate missing local database passwords for Docker Compose."""

from pathlib import Path
from secrets import token_urlsafe

if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[1] / ".secrets"
    directory.mkdir(mode=0o700, exist_ok=True)
    for name in ("admin_password", "app_password"):
        path = directory / name
        if not path.exists():
            with path.open("x", encoding="ascii") as stream:
                stream.write(token_urlsafe(32))
