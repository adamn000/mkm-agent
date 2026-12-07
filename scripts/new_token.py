"""Generuje nowy token dostępu. Token wypisuje raz (do przekazania), na serwer idzie tylko skrót.

Użycie: python scripts/new_token.py <nazwa> <RRRR-MM-DD>
"""

from __future__ import annotations

import hashlib
import secrets
import sys
from datetime import date


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    name, expires = sys.argv[1], sys.argv[2]
    if not name.isidentifier():
        print("Nazwa: tylko litery, cyfry i podkreślnik.")
        return 1
    try:
        date.fromisoformat(expires)
    except ValueError:
        print("Data w formacie RRRR-MM-DD.")
        return 1
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode()).hexdigest()
    print(f"TOKEN (przekaż bezpiecznie, nie zapisuj w repo):\n{token}\n")
    print(f"Wpis do ACCESS_TOKENS w .env na serwerze:\n{name}:{digest}:{expires}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
