"""Публикация в GitHub Releases. Токен живёт только в заголовке сессии и не логируется."""
import json, os, re, time
from pathlib import Path

from .utils import sha256_file, write_json

API = "https://api.github.com"
LIMIT = 2 * 1024**3 - 64 * 1024**2  # запас до лимита 2 GiB на файл


class PublishError(RuntimeError):
    pass


class GitHub:
    def __init__(self, token, repo, session=None):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo or ""):
            raise PublishError("репозиторий должен быть в виде owner/name")
        if not token:
            raise PublishError("нет GitHub token")
        if session is None:
            import requests
            session = requests.Session()
        session.headers.update({"Authorization": f"Bearer {token}",
                                "Accept": "application/vnd.github+json"})
        self.s, self.repo = session, repo

    def request(self, method, url, ok=(200, 201), retries=4, **kw):
        if url.startswith("/"):
            url = f"{API}/repos/{self.repo}{url}"
        for attempt in range(retries):
            try:
                r = self.s.request(method, url, timeout=600, **kw)
            except OSError as e:  # requests-исключения наследуются от OSError
                if attempt == retries - 1 or method != "GET":
                    raise PublishError(f"сеть: {type(e).__name__}") from None
                time.sleep(2**attempt)
                continue
            if r.status_code in ok:
                return r
            if r.status_code >= 500 and method == "GET" and attempt < retries - 1:
                time.sleep(2**attempt)
                continue
            raise PublishError(f"GitHub {method} {url.split('?')[0]} -> {r.status_code}: {r.text[:300]}")

    def check_access(self):
        info = self.request("GET", f"{API}/repos/{self.repo}").json()
        # встроенный токен Actions не всегда сообщает permissions; права задаёт workflow
        if os.environ.get("GITHUB_ACTIONS") != "true" and not info.get("permissions", {}).get("push"):
            raise PublishError("token не даёт права записи (нужно Contents: Read and write)")
        return info

    def find_release(self, tag):
        page = 1
        while True:  # список, потому что drafts не видны через /releases/tags
            items = self.request("GET", f"/releases?per_page=100&page={page}").json()
            for r in items:
                if r["tag_name"] == tag:
                    return r
            if len(items) < 100:
                return None
            page += 1

    def assets(self, release_id):
        return {a["name"]: a for a in
                self.request("GET", f"/releases/{release_id}/assets?per_page=100").json()}

    def remote_sha256(self, asset):
        import hashlib
        h = hashlib.sha256()
        r = self.request("GET", asset["url"], headers={"Accept": "application/octet-stream"}, stream=True)
        for chunk in r.iter_content(1 << 20):
            h.update(chunk)
        return h.hexdigest()


def split_file(path, out_dir, limit=LIMIT):
    """Возвращает [path] или части name.part000..."""
    path = Path(path)
    if path.stat().st_size <= limit:
        return [path]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    with open(path, "rb") as f:
        while True:
            part = out_dir / f"{path.name}.part{len(parts):03d}"
            left = limit
            with open(part, "wb") as o:
                while left:
                    chunk = f.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    o.write(chunk)
                    left -= len(chunk)
            if part.stat().st_size == 0:
                part.unlink()
                break
            parts.append(part)
    return parts


def build_manifest(files, work, limit=LIMIT):
    manifest, uploads = {"files": {}}, []
    for f in files:
        f = Path(f)
        parts = split_file(f, Path(work) / "parts", limit)
        entry = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
        if len(parts) > 1:
            entry["parts"] = [{"name": p.name, "sha256": sha256_file(p)} for p in parts]
        manifest["files"][f.name] = entry
        uploads += parts
    path = Path(work) / "manifest.json"
    write_json(path, manifest)
    return manifest, uploads + [path]


def publish(gh, files, work, tag="v0.1.0", name="QorGPT Luna 0.1.0", body="",
            resume_published=False, limit=LIMIT, prerelease=False):
    """Draft -> upload -> скачать и сверить SHA256 -> publish. Ничего не удаляет и не заменяет."""
    gh.check_access()
    _, uploads = build_manifest(files, work, limit)
    release = gh.find_release(tag)
    if release is None:
        release = gh.request("POST", "/releases", json={
            "tag_name": tag, "name": name, "body": body, "draft": True,
            "prerelease": prerelease}).json()
    elif not release["draft"] and not resume_published:
        existing = gh.assets(release["id"])
        same = all(p.name in existing and gh.remote_sha256(existing[p.name]) == sha256_file(p)
                   for p in uploads)
        if same:
            return release["html_url"]
        raise PublishError(f"релиз {tag} уже опубликован и отличается. Ничего не изменено. "
                           "Смените тег или запустите с --resume-published (только добавит недостающее).")
    existing = gh.assets(release["id"])
    upload_url = release["upload_url"].split("{")[0]
    for p in uploads:
        asset = existing.get(p.name)
        if asset is None:
            with open(p, "rb") as fh:
                asset = gh.request("POST", f"{upload_url}?name={p.name}", data=fh, headers={
                    "Content-Type": "application/octet-stream"}).json()
        if asset.get("state", "uploaded") != "uploaded" or gh.remote_sha256(asset) != sha256_file(p):
            raise PublishError(f"asset {p.name} не совпадает с локальным файлом. Релиз {tag} оставлен "
                               "как есть; проверьте его и удалите этот asset вручную.")
        print(f"  проверен: {p.name}", flush=True)
    if release["draft"]:
        release = gh.request("PATCH", f"/releases/{release['id']}", json={"draft": False, "prerelease": prerelease}).json()
    return release["html_url"]


def replace_benchmarks(body, table):
    """Меняет только раздел бенчмарков, остальной текст релиза не трогает."""
    body = (body or "").replace("\r\n", "\n")
    start = body.find("## Бенчмарки")
    if start < 0:
        return f"{body}\n\n{table}".strip()
    ends = [i for i in (body.find(m, start) for m in ("\n\nЭкспериментальная", "\n\nSHA256")) if i >= 0]
    return body[:start] + table + (body[min(ends):] if ends else "")


def replace_asset(gh, release, path):
    """Сначала загружает и проверяет новый файл, и только потом удаляет старый."""
    path = Path(path)
    assets = gh.assets(release["id"])
    temp = path.name + ".new"
    if temp in assets:
        gh.request("DELETE", f"/releases/assets/{assets[temp]['id']}", ok=(204,))
    with open(path, "rb") as f:
        new = gh.request("POST", f"{release['upload_url'].split('{')[0]}?name={temp}", data=f,
                         headers={"Content-Type": "application/octet-stream"}).json()
    if gh.remote_sha256(new) != sha256_file(path):
        raise PublishError(f"{temp} загрузился с ошибкой; старый {path.name} не тронут")
    if path.name in assets:
        gh.request("DELETE", f"/releases/assets/{assets[path.name]['id']}", ok=(204,))
    gh.request("PATCH", f"/releases/assets/{new['id']}", json={"name": path.name})


def update_benchmarks(gh, tag, report, work):
    from .benchmarks import markdown_table
    if not report.get("tasks"):
        raise PublishError(f"новых результатов нет, релиз не изменён: {report.get('errors') or report}")
    if report.get("limit"):
        raise PublishError("это проверочный прогон с limit: релиз не изменён")
    gh.check_access()
    release = gh.find_release(tag)
    if release is None:
        raise PublishError(f"релиза {tag} нет")
    assets = gh.assets(release["id"])

    def download(name):
        if name not in assets:
            return None
        r = gh.request("GET", assets[name]["url"], headers={"Accept": "application/octet-stream"})
        return json.loads(r.content)

    # старые значения остаются для задач, которые в этот раз не посчитались
    old = download("benchmarks.json") or {}
    merged = {"tasks": {**(old.get("tasks") or {}), **report["tasks"]}, "limit": None}
    merged["errors"] = {k: v for k, v in (report.get("errors") or {}).items() if k not in merged["tasks"]}
    work = Path(work)
    write_json(work / "benchmarks.json", merged)
    replace_asset(gh, release, work / "benchmarks.json")
    manifest = download("manifest.json")
    if manifest:
        manifest["files"]["benchmarks.json"] = {"sha256": sha256_file(work / "benchmarks.json"),
                                                "bytes": (work / "benchmarks.json").stat().st_size}
        write_json(work / "manifest.json", manifest)
        replace_asset(gh, release, work / "manifest.json")
    gh.request("PATCH", f"/releases/{release['id']}",
               json={"body": replace_benchmarks(release.get("body"), markdown_table(merged))})
    return release["html_url"]
