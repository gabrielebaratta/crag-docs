import json
import math
import os
import time
from contextlib import nullcontext
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from dotenv import load_dotenv

from app.config import GITHUB_BUGS_PATH, REPO_OWNER, REPO_NAME

load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_API = "https://api.github.com"
HTTP_TIMEOUT = (10, 30)
MAX_ATTEMPTS = 4
MAX_RETRY_WAIT = 120
TRANSIENT_HTTP_STATUS = {408, 500, 502, 503, 504}

RECORD_ID_KEYS    = ("bug_id", "id", "issue_id")
RECORD_TITLE_KEYS = ("title", "name", "summary")
RECORD_URL_KEYS   = ("url", "html_url", "link")


class GitHubFetchError(RuntimeError):
    """Il download non può essere completato."""


def get_headers() -> dict:
    """Genera gli header HTTP, includendo l'autenticazione se disponibile."""
    headers = {"Accept": "application/vnd.github.v3+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"token {GITHUB_TOKEN}"
    return headers


def _retry_after(value: str) -> int | None:
    if value.isascii() and value.isdecimal():
        return int(value)
    try:
        return max(0, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
    except (ValueError, OverflowError):
        return None


def _is_rate_limited(response: requests.Response) -> bool:
    if response.status_code == 429:
        return True
    if response.status_code != 403:
        return False
    if response.headers.get("X-RateLimit-Remaining") == "0" or "Retry-After" in response.headers:
        return True
    try:
        data = response.json()
    except ValueError:
        return False
    message = str(data.get("message", "")).lower() if isinstance(data, dict) else ""
    return "rate limit" in message or "abuse detection" in message


def _get_page(session: requests.Session, url: str, params: dict) -> tuple[list[dict], bool]:
    for attempt in range(MAX_ATTEMPTS):
        delay = 2 ** attempt
        try:
            response = session.get(url, params=params, headers=get_headers(), timeout=HTTP_TIMEOUT)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError) as error:
            reason = type(error).__name__
            if isinstance(error, requests.exceptions.SSLError):
                if "UNEXPECTED_EOF_WHILE_READING" not in str(error).upper():
                    raise GitHubFetchError(f"GitHub {url}: errore TLS non recuperabile.") from None
                reason = "connessione TLS chiusa inaspettatamente (EOF)"
        else:
            with response:
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        raise GitHubFetchError(f"GitHub {url}: risposta JSON non valida.") from None
                    if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
                        raise GitHubFetchError(f"GitHub {url}: attesa una lista di record.")
                    return data, "next" in response.links

                reason = f"HTTP {response.status_code}"
                retry_after = _retry_after(response.headers.get("Retry-After", ""))
                if _is_rate_limited(response):
                    reason += " (limite API GitHub)"
                    reset = response.headers.get("X-RateLimit-Reset", "")
                    reset_wait = 0
                    if response.headers.get("X-RateLimit-Remaining") == "0" and reset.isascii() and reset.isdecimal():
                        reset_wait = max(1, math.ceil(int(reset) - time.time()))
                    delay = max(delay, retry_after or 0, reset_wait)
                    if retry_after is None and not reset_wait:
                        delay = 60 * delay
                elif response.status_code in TRANSIENT_HTTP_STATUS:
                    delay = max(delay, retry_after or 0)
                else:
                    raise GitHubFetchError(f"GitHub {url}: {reason}.")

        if attempt == MAX_ATTEMPTS - 1:
            raise GitHubFetchError(f"GitHub {url}: {reason} dopo {MAX_ATTEMPTS} tentativi.")
        if delay > MAX_RETRY_WAIT:
            raise GitHubFetchError(f"GitHub {url}: {reason}. Riprovare tra almeno {delay} s.")
        print(f"  GitHub: {reason}. Nuovo tentativo tra {delay} s.")
        time.sleep(delay)


def _pages(session: requests.Session, url: str, params: dict):
    page = 1
    while True:
        items, has_next = _get_page(session, url, {**params, "page": page})
        yield items
        if not has_next:
            return
        page += 1


def fetch_issue_comments(
    owner: str, repo: str, issue_number: int, *, session: requests.Session | None = None
) -> list[dict]:
    """Scarica i commenti di una issue."""
    url = f"{GITHUB_API}/repos/{owner}/{repo}/issues/{issue_number}/comments"
    with (requests.Session() if session is None else nullcontext(session)) as client:
        return [
            {
                "author": (comment.get("user") or {}).get("login", "unknown"),
                "body": comment.get("body", ""),
                "created_at": comment.get("created_at"),
            }
            for page in _pages(client, url, {"per_page": 100})
            for comment in page
        ]


def fetch_bugs(owner: str, repo: str, state: str = "all", label: str = "bug", per_page: int = 100) -> list[dict]:
    """
    Scarica tutte le issues con label 'bug' da un repository GitHub.
    """
    print(f"Ricerca bug ({state}) su {owner}/{repo}...")

    url = f"{GITHUB_API}/repos/{owner}/{repo}/issues"
    bugs = []
    params = {"state": state, "labels": label, "per_page": per_page, "sort": "created", "direction": "desc"}
    with requests.Session() as session:
        for page, raw_issues in enumerate(_pages(session, url, params), 1):
            for issue in raw_issues:
                if "pull_request" in issue:
                    continue

                issue_number = issue["number"]
                comments = []
                if issue.get("comments") != 0:
                    comments = fetch_issue_comments(owner, repo, issue_number, session=session)

                # Ordine delle chiavi allineato con RECORD_*_KEYS.
                bugs.append({
                    "bug_id": f"#{issue_number}",
                    "title": issue["title"],
                    "description": issue["body"] if issue["body"] else "No description provided.",
                    "state": issue["state"],
                    "created_at": issue["created_at"],
                    "closed_at": issue.get("closed_at"),
                    "labels": [lbl["name"] for lbl in issue.get("labels", [])],
                    "url": issue["html_url"],
                    "author": (issue.get("user") or {}).get("login", "unknown"),
                    "comments": comments,
                })

            print(f"  Pagina {page} scaricata ({len(raw_issues)} issues grezze)")

    print(f"\nTotale bug trovati: {len(bugs)}")
    return bugs


def save_bugs(bugs: list[dict], output_path: str) -> None:
    """Salva la lista di bug in un file JSON."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            json.dump(bugs, temporary, indent=4, ensure_ascii=False)
            temporary.close()
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
    print(f"Salvati {len(bugs)} bug in: {output_path}")


def load_bugs(json_path: str) -> list[dict]:
    """
    Carica i bug dal JSON salvato dal fetcher.
    Usato dal main per leggere i dati scaricati.
    """
    if not os.path.exists(json_path):
        print(f"File bug non trovato: {json_path}")
        print("Esegui prima: python github_fetcher.py")
        return []

    with open(json_path, "r", encoding = "utf-8") as f:
        bugs = json.load(f)

    print(f"Caricati {len(bugs)} bug da {os.path.relpath(json_path)}")
    return bugs


def format_bug_as_context(bug: dict) -> str:
    """
    Formatta il record in testo strutturato per l'LLM.
    """
    lines = []
    for key, value in bug.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            # Lista di oggetti (es. commenti) → appiattisci
            lines.append(f"\n{key.upper()}:")
            for i, item in enumerate(value, 1):
                for k, v in item.items():
                    lines.append(f"  [{i}] {k}: {v}")
        elif isinstance(value, list):
            lines.append(f"{key}: {', '.join(str(v) for v in value)}")
        else:
            lines.append(f"{key}: {value}")

    return "\n".join(lines)


def main() -> None:
    bugs = fetch_bugs(REPO_OWNER, REPO_NAME, state = "all")
    save_bugs(bugs, GITHUB_BUGS_PATH)


if __name__ == "__main__":
    try:
        main()
    except GitHubFetchError as error:
        raise SystemExit(str(error)) from None
