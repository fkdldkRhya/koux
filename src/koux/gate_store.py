"""Layer 4 ONNX 게이트 모델 로컬 저장소 관리 (`~/.koux/models/` 및 패키지 내장 번들).

로컬 디렉터리·아카이브(.tar.gz/.tgz/.zip)·HTTPS URL·프라이빗 Hugging Face Hub(`hf://owner/repo`)에서
ONNX 게이트 번들을 설치하고, 활성 모델을 조회·전환·삭제한다.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

from koux.config import Settings
from koux.gate import is_onnx_gate_path

MODELS_DIRNAME = "models"
ACTIVE_FILENAME = "active.txt"
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".zip")
_HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def models_dir(home: Path) -> Path:
    return home / MODELS_DIRNAME


def active_gate_file(home: Path) -> Path:
    return models_dir(home) / ACTIVE_FILENAME


def bundled_gate_dir() -> Path:
    """패키지 내부에 내장된 ONNX 게이트 번들 디렉터리(`koux/bundled/gate`)를 반환한다."""
    return Path(__file__).resolve().parent / "bundled" / "gate"


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """프라이빗 Hugging Face 접근용 토큰을 명시 인자 → 환경변수 → 로컬 캐시 순으로 찾는다."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    tok_file = hf_home / "token"
    if tok_file.is_file():
        try:
            val = tok_file.read_text(encoding="utf-8").strip()
            if val:
                return val
        except OSError:
            pass
    return None


def parse_hf_source(source: str, *, default_revision: str = "main") -> tuple[str, str, str]:
    """`hf://owner/repo[@rev][/subdir]` 형식을 `(repo_id, revision, subdir)`로 파싱한다."""
    if not source.startswith("hf://"):
        raise ValueError(f"hf:// 형식이 아닙니다: {source!r}")
    body = source[len("hf://") :].strip().strip("/")
    parts = [p for p in body.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"유효하지 않은 Hugging Face 경로입니다: {source!r} (예: hf://owner/repo)")
    owner = parts[0]
    repo_part = parts[1]
    revision = default_revision
    if "@" in repo_part:
        repo_part, rev = repo_part.split("@", 1)
        if not rev.strip():
            raise ValueError(f"비어 있는 revision입니다: {source!r}")
        revision = rev.strip()
    if not _HF_REPO_SEGMENT_RE.match(owner) or not _HF_REPO_SEGMENT_RE.match(repo_part):
        raise ValueError(f"유효하지 않은 Hugging Face 저장소 이름입니다: {owner}/{repo_part}")
    subdir = "/".join(parts[2:]).strip("/")
    return f"{owner}/{repo_part}", revision, subdir


def _sanitize_name(raw: str) -> str:
    name = raw.strip()
    for suf in _ARCHIVE_SUFFIXES:
        if name.lower().endswith(suf):
            name = name[: -len(suf)]
            break
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-_")
    if not name or not _SAFE_NAME_RE.match(name):
        raise ValueError(f"유효하지 않은 게이트 모델 이름입니다: {raw!r} (영문·숫자·._- 만 허용)")
    return name


def _read_active_name(home: Path) -> str | None:
    p = active_gate_file(home)
    if not p.is_file():
        return None
    try:
        val = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return val or None


def resolve_gate_model(settings: Settings) -> tuple[Path | None, str]:
    """활성 게이트 모델 경로와 출처(`config` | `installed` | `bundled` | `disabled` | `none`)를 반환한다."""
    if not settings.gate_enabled:
        return None, "disabled"
    if settings.gate_model is not None:
        return settings.gate_model, "config"
    active = _read_active_name(settings.home)
    if active:
        candidate = Path(active) if ("/" in active or "\\" in active) else (models_dir(settings.home) / active)
        if candidate.exists():
            return candidate, "installed"
    bdir = bundled_gate_dir()
    if bdir.is_dir() and inspect_gate_bundle(bdir)["valid"]:
        return bdir, "bundled"
    return None, "none"


def onnx_runtime_status() -> dict[str, Any]:
    """`koux[gate]` 선택 의존성(`onnxruntime`, `tokenizers`, `numpy`) 설치 여부를 점검한다."""
    packages: dict[str, str | None] = {}
    for pkg in ("onnxruntime", "tokenizers", "numpy"):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None

    providers: list[str] = []
    if packages["onnxruntime"] is not None:
        try:
            import onnxruntime as ort

            providers = list(ort.get_available_providers())
        except Exception:
            providers = []

    ready = all(v is not None for v in packages.values())
    return {"ready": ready, "packages": packages, "providers": providers}


def _bundle_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def inspect_gate_bundle(path: Path) -> dict[str, Any]:
    """게이트 모델 경로의 형식·크기·메타데이터·유효성을 점검한다."""
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "valid": False,
        "format": "unknown",
        "onnx_file": None,
        "size_bytes": 0,
        "size_mb": 0.0,
        "meta": {},
        "error": None,
    }
    if not path.exists():
        info["error"] = "경로가 존재하지 않습니다."
        return info

    info["size_bytes"] = _bundle_size_bytes(path)
    info["size_mb"] = round(info["size_bytes"] / (1024 * 1024), 2)

    if is_onnx_gate_path(path):
        info["format"] = "onnx"
        base_dir = path.parent if path.is_file() else path
        meta_path = base_dir / "gate_meta.json"
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    info["meta"] = raw
            except (OSError, ValueError):
                pass
        if path.is_file():
            onnx_file = path
        else:
            cands = []
            if isinstance(info["meta"].get("onnx_file"), str):
                cands.append(base_dir / info["meta"]["onnx_file"])
            cands.extend([base_dir / "model_int8.onnx", base_dir / "model.onnx"])
            onnx_file = next((c for c in cands if c.is_file()), None)
        tok_file = base_dir / "tokenizer.json"
        if onnx_file is None:
            info["error"] = "ONNX 모델 파일(model_int8.onnx / model.onnx)이 없습니다."
            return info
        if not tok_file.is_file():
            info["error"] = "tokenizer.json이 없습니다."
            return info
        info["onnx_file"] = onnx_file.name
        info["valid"] = True
        return info

    # PyTorch 체크포인트 디렉터리
    pt_dir = path / "best_model" if (path.is_dir() and not (path / "config.json").is_file() and (path / "best_model" / "config.json").is_file()) else path
    if pt_dir.is_dir() and (pt_dir / "config.json").is_file():
        info["format"] = "pytorch"
        info["valid"] = True
        return info

    info["error"] = "ONNX 번들 또는 PyTorch 체크포인트 형식이 아닙니다."
    return info


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"보안상 심볼릭 링크를 포함한 아카이브는 설치할 수 없습니다: {member.name}")
            target = (dest / member.name).resolve()
            if dest_resolved != target and dest_resolved not in target.parents:
                raise ValueError(f"경로 탈출(path traversal)이 감지되었습니다: {member.name}")
        tf.extractall(dest, filter="data")


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if dest_resolved != target and dest_resolved not in target.parents:
                raise ValueError(f"경로 탈출(path traversal)이 감지되었습니다: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def _locate_onnx_bundle_dir(root: Path) -> Path:
    """압축 해제된 디렉터리에서 실제 ONNX 번들 루트를 찾는다."""
    if inspect_gate_bundle(root)["valid"] and is_onnx_gate_path(root):
        return root
    children = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "__MACOSX"))]
    if len(children) == 1 and inspect_gate_bundle(children[0])["valid"] and is_onnx_gate_path(children[0]):
        return children[0]
    for sub in sorted(root.rglob("tokenizer.json")):
        cand = sub.parent
        if inspect_gate_bundle(cand)["valid"] and is_onnx_gate_path(cand):
            return cand
    raise ValueError("아카이브 안에서 유효한 ONNX 게이트 번들(model_int8.onnx/model.onnx + tokenizer.json)을 찾을 수 없습니다.")


def _copy_onnx_bundle(src_dir: Path, dst_dir: Path, *, include_fp32: bool = False) -> None:
    info = inspect_gate_bundle(src_dir)
    if not info["valid"] or info["format"] != "onnx":
        raise ValueError(f"유효한 ONNX 게이트 번들이 아닙니다: {src_dir} ({info.get('error')})")

    dst_dir.mkdir(parents=True, exist_ok=True)
    has_int8 = (src_dir / "model_int8.onnx").is_file()
    files_to_copy: list[str] = ["tokenizer.json"]
    if has_int8:
        files_to_copy.append("model_int8.onnx")
        if include_fp32 and (src_dir / "model.onnx").is_file():
            files_to_copy.append("model.onnx")
    elif (src_dir / "model.onnx").is_file():
        files_to_copy.append("model.onnx")
    elif info["onnx_file"]:
        files_to_copy.append(info["onnx_file"])

    for optional in ("gate_meta.json", "export_report.json"):
        if (src_dir / optional).is_file():
            files_to_copy.append(optional)

    for fname in dict.fromkeys(files_to_copy):
        shutil.copy2(src_dir / fname, dst_dir / fname)


def _download_file(
    url: str,
    dst_file: Path,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> int:
    """단일 파일을 스트리밍 다운로드한다. HTTP 상태 코드를 반환하고 2xx가 아니면 예외를 발생시킨다."""
    import httpx

    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=timeout) as resp:
        if resp.status_code == 404:
            return 404
        resp.raise_for_status()
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        with dst_file.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
        return resp.status_code


def _download_archive(
    url: str,
    dst_file: Path,
    *,
    token: str | None = None,
    timeout: float = 300.0,
) -> None:
    import httpx

    headers: dict[str, str] = {}
    resolved_tok = resolve_hf_token(token) if (token or "huggingface.co" in url.lower()) else None
    if resolved_tok:
        headers["Authorization"] = f"Bearer {resolved_tok}"
    with httpx.stream("GET", url, headers=headers or None, follow_redirects=True, timeout=timeout) as resp:
        if resp.status_code in (401, 403):
            raise PermissionError(
                f"원격 모델 다운로드 인증에 실패했습니다(HTTP {resp.status_code}). "
                "프라이빗 저장소라면 `--token` 또는 `HF_TOKEN` 환경변수를 설정하세요."
            )
        resp.raise_for_status()
        with dst_file.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)


def _hf_resolve_url(repo_id: str, revision: str, rel_path: str) -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    rev_q = quote(revision, safe="")
    path_q = quote(rel_path.lstrip("/"), safe="/")
    return f"{endpoint}/{repo_id}/resolve/{rev_q}/{path_q}"


def _download_hf_bundle(
    repo_id: str,
    revision: str,
    subdir: str,
    stage_dir: Path,
    *,
    token: str | None = None,
    sha256: str | None = None,
    include_fp32: bool = False,
    timeout: float = 300.0,
) -> None:
    """프라이빗·퍼블릭 Hugging Face 모델 저장소에서 ONNX 게이트 번들을 내려받는다."""
    import httpx

    resolved_tok = resolve_hf_token(token)
    headers = {"Authorization": f"Bearer {resolved_tok}"} if resolved_tok else None
    stage_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{subdir}/" if subdir else ""

    def _fetch(filename: str, *, required: bool) -> bool:
        url = _hf_resolve_url(repo_id, revision, f"{prefix}{filename}")
        try:
            code = _download_file(url, stage_dir / filename, headers=headers, timeout=timeout)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                raise PermissionError(
                    f"프라이빗 Hugging Face 저장소({repo_id}) 접근 권한이 없습니다(HTTP {exc.response.status_code}). "
                    "`HF_TOKEN` 환경변수, `--token` 옵션, 또는 `hf auth login`으로 인증하세요."
                ) from exc
            raise
        if code == 404:
            if required:
                auth_hint = (
                    " (프라이빗 저장소라면 `HF_TOKEN` 또는 `--token` 인증이 필요합니다.)"
                    if not resolved_tok
                    else ""
                )
                raise FileNotFoundError(
                    f"Hugging Face 저장소({repo_id}@{revision})에서 '{prefix}{filename}'을(를) 찾을 수 없습니다.{auth_hint}"
                )
            return False
        return True

    has_int8 = _fetch("model_int8.onnx", required=False)
    if has_int8:
        primary_onnx = "model_int8.onnx"
        if include_fp32:
            _fetch("model.onnx", required=False)
    else:
        _fetch("model.onnx", required=True)
        primary_onnx = "model.onnx"

    _fetch("tokenizer.json", required=True)
    _fetch("gate_meta.json", required=False)
    _fetch("export_report.json", required=False)

    if sha256:
        actual = _sha256_file(stage_dir / primary_onnx)
        if actual.lower() != sha256.strip().lower():
            raise ValueError(f"SHA-256 불일치({primary_onnx}): 기대={sha256.strip().lower()}, 실제={actual}")

    info = inspect_gate_bundle(stage_dir)
    if not info["valid"] or info["format"] != "onnx":
        raise ValueError(f"내려받은 Hugging Face 번들이 유효하지 않습니다: {info.get('error')}")


def install_gate_bundle(
    source: str,
    home: Path,
    *,
    name: str | None = None,
    sha256: str | None = None,
    activate: bool = True,
    include_fp32: bool = False,
    token: str | None = None,
    revision: str = "main",
) -> tuple[str, Path]:
    """로컬 디렉터리·아카이브·HTTP(S) URL·`hf://owner/repo`에서 ONNX 게이트 번들을 `~/.koux/models/<name>`에 설치한다."""
    is_hf = source.startswith("hf://")
    is_url = source.startswith(("http://", "https://"))
    if is_hf:
        repo_id, hf_rev, hf_subdir = parse_hf_source(source, default_revision=revision)
        default_name = hf_subdir.split("/")[-1] if hf_subdir else repo_id.split("/")[-1]
        raw_name = name or default_name
    elif is_url:
        raw_name = name or Path(source.split("?", 1)[0]).name
    else:
        raw_name = name or Path(source).expanduser().resolve().name
    bundle_name = _sanitize_name(raw_name)

    store = models_dir(home)
    store.mkdir(parents=True, exist_ok=True)
    target_dir = store / bundle_name

    with tempfile.TemporaryDirectory(prefix=".koux-gate-", dir=str(store)) as tmp:
        tmp_path = Path(tmp)
        stage_dir = tmp_path / "stage"

        if is_hf:
            _download_hf_bundle(
                repo_id,
                hf_rev,
                hf_subdir,
                stage_dir,
                token=token,
                sha256=sha256,
                include_fp32=include_fp32,
            )
        elif is_url:
            url_filename = Path(source.split("?", 1)[0]).name or "gate_bundle.tar.gz"
            archive_path = tmp_path / url_filename
            _download_archive(source, archive_path, token=token)
            if sha256:
                actual = _sha256_file(archive_path)
                if actual.lower() != sha256.strip().lower():
                    raise ValueError(f"SHA-256 불일치: 기대={sha256.strip().lower()}, 실제={actual}")
            extract_dir = tmp_path / "extract"
            extract_dir.mkdir()
            if archive_path.name.lower().endswith(".zip"):
                _safe_extract_zip(archive_path, extract_dir)
            else:
                _safe_extract_tar(archive_path, extract_dir)
            src_bundle = _locate_onnx_bundle_dir(extract_dir)
            _copy_onnx_bundle(src_bundle, stage_dir, include_fp32=include_fp32)
        else:
            src_path = Path(source).expanduser().resolve()
            if not src_path.exists():
                raise FileNotFoundError(f"설치할 게이트 모델 경로를 찾을 수 없습니다: {src_path}")
            if src_path.is_dir():
                if sha256:
                    info = inspect_gate_bundle(src_path)
                    onnx_name = info.get("onnx_file")
                    if onnx_name:
                        actual = _sha256_file(src_path / onnx_name)
                        if actual.lower() != sha256.strip().lower():
                            raise ValueError(f"SHA-256 불일치({onnx_name}): 기대={sha256.strip().lower()}, 실제={actual}")
                _copy_onnx_bundle(src_path, stage_dir, include_fp32=include_fp32)
            else:
                if sha256:
                    actual = _sha256_file(src_path)
                    if actual.lower() != sha256.strip().lower():
                        raise ValueError(f"SHA-256 불일치: 기대={sha256.strip().lower()}, 실제={actual}")
                extract_dir = tmp_path / "extract"
                extract_dir.mkdir()
                lower = src_path.name.lower()
                if lower.endswith(".zip"):
                    _safe_extract_zip(src_path, extract_dir)
                elif lower.endswith((".tar.gz", ".tgz", ".tar")):
                    _safe_extract_tar(src_path, extract_dir)
                else:
                    raise ValueError(f"지원하지 않는 파일 형식입니다: {src_path.name} (디렉터리 또는 .tar.gz/.tgz/.zip만 지원)")
                src_bundle = _locate_onnx_bundle_dir(extract_dir)
                _copy_onnx_bundle(src_bundle, stage_dir, include_fp32=include_fp32)

        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(stage_dir), str(target_dir))

    if activate:
        active_gate_file(home).write_text(bundle_name + "\n", encoding="utf-8")

    return bundle_name, target_dir


def list_installed_gates(home: Path) -> list[dict[str, Any]]:
    """`~/.koux/models/`에 설치된 게이트 번들 목록을 반환한다."""
    store = models_dir(home)
    if not store.is_dir():
        return []
    active = _read_active_name(home)
    items: list[dict[str, Any]] = []
    for entry in sorted(store.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        info = inspect_gate_bundle(entry)
        items.append(
            {
                "name": entry.name,
                "active": active == entry.name,
                **info,
            }
        )
    return items


def set_active_gate(home: Path, name: str) -> Path:
    """이미 설치된 게이트 번들을 활성 모델로 전환한다."""
    bundle_name = _sanitize_name(name)
    target = models_dir(home) / bundle_name
    info = inspect_gate_bundle(target)
    if not info["valid"]:
        raise FileNotFoundError(f"설치된 유효한 게이트 모델이 없습니다: {bundle_name} ({info.get('error')})")
    models_dir(home).mkdir(parents=True, exist_ok=True)
    active_gate_file(home).write_text(bundle_name + "\n", encoding="utf-8")
    return target


def remove_gate_bundle(home: Path, name: str | None = None, *, remove_all: bool = False) -> list[str]:
    """설치된 게이트 번들을 삭제한다. `name`이 없으면 현재 활성 모델을 삭제한다."""
    store = models_dir(home)
    if not store.is_dir():
        return []
    active = _read_active_name(home)
    removed: list[str] = []

    if remove_all:
        for entry in sorted(store.iterdir()):
            if entry.is_dir() and not entry.name.startswith("."):
                shutil.rmtree(entry)
                removed.append(entry.name)
        af = active_gate_file(home)
        if af.exists():
            af.unlink()
        return removed

    target_name = _sanitize_name(name) if name else active
    if not target_name:
        return []
    target_dir = store / target_name
    if target_dir.is_dir():
        shutil.rmtree(target_dir)
        removed.append(target_name)
    if active == target_name:
        af = active_gate_file(home)
        if af.exists():
            af.unlink()
    return removed
