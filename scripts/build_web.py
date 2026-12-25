"""Build the browser app into build/web, and optionally serve it.

    python scripts/build_web.py            # write build/web
    python scripts/build_web.py --serve    # build, then serve http://localhost:8000

The site is anasim/web_assets/ plus a zip of the anasim package. Pyodide and numpy
load from the Pyodide CDN.
"""

import argparse
import functools
import hashlib
import html
import http.server
import importlib.util
import io
import json
import marshal
import re
import shutil
import struct
import tempfile
import tokenize
import zipfile
from pathlib import Path

PYODIDE_VERSION = "314.0.7"
# Python 3.14 bytecode magic matching Pyodide 314.0.7 (Python 3.14.2); falls back to .py on other interpreters.
PYODIDE_BYTECODE_MAGIC = bytes.fromhex("2b0e0d0a")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "build" / "web"


BROWSER_EXCLUDED_MODULES = frozenset({"anasim/__main__.py", "anasim/cli.py", "anasim/local.py"})


def _strip_python_source(source: str, filename: str) -> bytes:
    """Strip comments and standalone docstrings from Python source for a smaller Pyodide bundle.

    Preserves ``tokenize.NL`` tokens and emits newline placeholders for dropped
    docstrings so ``tokenize.untokenize`` never synthesizes backslash continuations
    and runtime tracebacks keep exact source line numbers.
    """
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    out: list[tokenize.TokenInfo] = []
    # Track statement starts so only module/class/function docstrings (not data strings) are dropped.
    at_stmt_start = True
    prev_was_header = False
    skipped_comment = False
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        ttype = tok.type
        if ttype == tokenize.COMMENT:
            skipped_comment = True
            i += 1
            continue
        if ttype == tokenize.STRING and at_stmt_start:
            # Look ahead past optional COMMENT to see if this string is a bare expression statement.
            j = i + 1
            while j < n and tokens[j].type == tokenize.COMMENT:
                j += 1
            if j < n and tokens[j].type in (tokenize.NEWLINE, tokenize.ENDMARKER):
                end_row = tokens[j].start[0] if tokens[j].type == tokenize.NEWLINE else tok.end[0]
                # Keep a `pass` if the docstring was the sole body of a class/def/block.
                if prev_was_header:
                    next_k = j + 1
                    while next_k < n and tokens[next_k].type in (tokenize.NL, tokenize.COMMENT):
                        next_k += 1
                    if next_k < n and tokens[next_k].type == tokenize.DEDENT:
                        r0, c0 = tok.start
                        out.append(tokenize.TokenInfo(tokenize.NAME, "pass", (r0, c0), (r0, c0 + 4), tok.line))
                        if tokens[j].type == tokenize.NEWLINE:
                            out.append(tokenize.TokenInfo(tokenize.NEWLINE, "\n", (r0, c0 + 4), (r0, c0 + 5), "\n"))
                            for row in range(r0 + 1, end_row + 1):
                                out.append(tokenize.TokenInfo(tokenize.NL, "\n", (row, 0), (row, 1), "\n"))
                        i = j + 1
                        at_stmt_start = True
                        prev_was_header = False
                        skipped_comment = False
                        continue
                if tokens[j].type == tokenize.NEWLINE:
                    for row in range(tok.start[0], end_row + 1):
                        out.append(tokenize.TokenInfo(tokenize.NL, "\n", (row, 0), (row, 1), "\n"))
                    i = j + 1
                else:
                    for row in range(tok.start[0], tok.end[0]):
                        out.append(tokenize.TokenInfo(tokenize.NL, "\n", (row, 0), (row, 1), "\n"))
                    i = j
                at_stmt_start = True
                skipped_comment = False
                continue
        if ttype == tokenize.NL:
            if skipped_comment:
                row = tok.start[0]
                col = out[-1].end[1] if (out and out[-1].end[0] == row) else 0
                out.append(tokenize.TokenInfo(tokenize.NL, "\n", (row, col), (row, col + 1), "\n"))
            else:
                out.append(tok)
            skipped_comment = False
            i += 1
            continue
        if ttype == tokenize.NEWLINE and skipped_comment:
            row = tok.start[0]
            col = out[-1].end[1] if (out and out[-1].end[0] == row) else 0
            out.append(tokenize.TokenInfo(tokenize.NEWLINE, "\n", (row, col), (row, col + 1), "\n"))
            at_stmt_start = True
            prev_was_header = False
            skipped_comment = False
            i += 1
            continue
        skipped_comment = False
        out.append(tok)
        if ttype == tokenize.INDENT:
            at_stmt_start = True
            prev_was_header = True
        elif ttype in (tokenize.NEWLINE, tokenize.DEDENT):
            at_stmt_start = True
            prev_was_header = False
        elif ttype not in (tokenize.ENCODING, tokenize.ENDMARKER):
            at_stmt_start = False
            prev_was_header = False
        i += 1
    stripped = tokenize.untokenize(out)
    compile(stripped, filename, "exec")
    return stripped.encode("utf-8")


def _emit_bytecode() -> bool:
    """Emit precompiled .pyc files only when the build Python matches Pyodide's bytecode ABI."""
    return PYODIDE_VERSION.startswith("314.") and importlib.util.MAGIC_NUMBER == PYODIDE_BYTECODE_MAGIC


def _compile_python_source(stripped_source: bytes, filename: str) -> bytes:
    """Compile stripped Python source into a deterministic PEP 552 .pyc payload."""
    code = compile(stripped_source, filename, "exec", optimize=0)
    header = importlib.util.MAGIC_NUMBER + struct.pack("<III", 0, 0, len(stripped_source) & 0xFFFFFFFF)
    return header + marshal.dumps(code)


def package_zip() -> bytes:
    """Zip Python modules and the license with fixed timestamps for content-based names."""
    emit_pyc = _emit_bytecode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in [ROOT / "LICENSE", *sorted((ROOT / "anasim").rglob("*.py"))]:
            src_rel = path.relative_to(ROOT).as_posix()
            if src_rel in BROWSER_EXCLUDED_MODULES:
                continue
            if path.suffix == ".py":
                stripped = _strip_python_source(path.read_text(encoding="utf-8"), src_rel)
                if emit_pyc:
                    arc_name = f"{src_rel}c"
                    payload = _compile_python_source(stripped, src_rel)
                else:
                    arc_name = src_rel
                    payload = stripped
            else:
                arc_name = src_rel
                payload = path.read_bytes()
            info = zipfile.ZipInfo(arc_name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, payload, compresslevel=9)
    return buffer.getvalue()


_PACKAGE_NAME_RE = re.compile(r"^anasim-[0-9a-f]{12}\.zip$")
_BUILD_MANIFEST_KEYS = frozenset({"app", "version", "package", "pyodide", "files"})


def _expected_build_patterns(package_name: str) -> tuple[set[str], list[re.Pattern[str]]]:
    exact = {"build.json", ".nojekyll", "LICENSE", "index.html", package_name}
    patterns: list[re.Pattern[str]] = []
    source = ROOT / "anasim" / "web_assets"
    for path in source.iterdir():
        if not path.is_file() or path.name == "runtime.json":
            continue
        exact.add(path.name)
        if path.suffix in {".js", ".css"}:
            patterns.append(
                re.compile(rf"^{re.escape(path.stem)}-[0-9a-f]{{12}}{re.escape(path.suffix)}$")
            )
    return exact, patterns


def _validate_existing_build(out: Path) -> None:
    """Confirm that a non-empty output directory is an unmodified previous AnaSim build."""
    manifest_path = out / "build.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise SystemExit(f"Refusing to replace {out}: it is not empty and is not a previous AnaSim build.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Refusing to replace {out}: build.json is unreadable ({exc}).") from exc
    if not isinstance(manifest, dict) or not set(manifest).issubset(_BUILD_MANIFEST_KEYS):
        raise SystemExit(f"Refusing to replace {out}: build.json is not an AnaSim build manifest.")
    if "app" in manifest and manifest["app"] != "anasim":
        raise SystemExit(f"Refusing to replace {out}: build.json belongs to another app.")
    version = manifest.get("version")
    package = manifest.get("package")
    pyodide = manifest.get("pyodide")
    if (
        not isinstance(version, str) or not version.strip()
        or not isinstance(package, str) or not _PACKAGE_NAME_RE.fullmatch(package)
        or not isinstance(pyodide, str) or not pyodide.startswith("https://cdn.jsdelivr.net/pyodide/")
    ):
        raise SystemExit(f"Refusing to replace {out}: build.json does not match AnaSim manifest fields.")
    for required in (package, "index.html", "LICENSE"):
        req_path = out / required
        if not req_path.is_file() or req_path.is_symlink():
            raise SystemExit(f"Refusing to replace {out}: missing expected AnaSim build file {required!r}.")
    exact_allowed, regex_allowed = _expected_build_patterns(package)
    manifest_files = manifest.get("files")
    recorded_files: set[str] | None = None
    if manifest_files is not None:
        if not isinstance(manifest_files, list) or not all(
            isinstance(name, str) and name and "/" not in name and "\\" not in name and name not in {".", ".."}
            for name in manifest_files
        ):
            raise SystemExit(f"Refusing to replace {out}: invalid file list in build.json.")
        recorded_files = set(manifest_files) | {"build.json", ".nojekyll"}
    for entry in out.iterdir():
        if entry.is_symlink() or not entry.is_file():
            raise SystemExit(f"Refusing to replace {out}: unexpected non-file entry {entry.name!r}.")
        name = entry.name
        matches_known = name in exact_allowed or any(pat.fullmatch(name) for pat in regex_allowed)
        if not matches_known or (recorded_files is not None and name not in recorded_files):
            raise SystemExit(f"Refusing to replace {out}: unexpected file {name!r} in output directory.")


def check_output_dir(out: Path) -> Path:
    """Refuse outputs whose replacement would delete sources or unrelated files."""
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise SystemExit(f"Refusing to replace {out}: target is not a directory.")
    resolved = out.resolve()
    source = (ROOT / "anasim" / "web_assets").resolve()
    root_resolved = ROOT.resolve()
    if (
        resolved == source
        or source in resolved.parents
        or resolved == root_resolved
        or resolved in root_resolved.parents
    ):
        raise SystemExit(f"Refusing to build into {out}: it overlaps the repository or browser sources.")
    if resolved.exists() and any(resolved.iterdir()):
        _validate_existing_build(resolved)
    return resolved


def fingerprint_assets(out: Path) -> None:
    """Give each build's styles, modules, and worker distinct URLs."""
    assets = sorted(path for path in out.iterdir() if path.suffix in {".css", ".js"})
    digest = hashlib.sha256()
    for path in assets:
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    revision = digest.hexdigest()[:12]
    names = {path.name: f"{path.stem}-{revision}{path.suffix}" for path in assets}
    references = re.compile(r'''(["'])(\./)?(''' + "|".join(map(re.escape, names)) + r''')\1''')
    for path in [out / "index.html", *assets]:
        path.write_text(references.sub(
            lambda match: f"{match[1]}{match[2] or ''}{names[match[3]]}{match[1]}",
            path.read_text(),
        ))
    for path in assets:
        path.rename(out / names[path.name])


def _populate_build_dir(
    target: Path,
    *,
    source_url: str | None = None,
    ga_measurement_id: str | None = None,
) -> bytes:
    """Write a complete fingerprinted AnaSim web bundle into an empty target directory."""
    shutil.copytree(
        ROOT / "anasim" / "web_assets",
        target,
        ignore=shutil.ignore_patterns("runtime.json"),
        dirs_exist_ok=True,
    )
    data = package_zip()
    name = f"anasim-{hashlib.sha256(data).hexdigest()[:12]}.zip"
    (target / name).write_bytes(data)
    pyodide_url = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
    worker_path = target / "worker.js"
    worker_src = worker_path.read_text(encoding="utf-8")
    inlined_build = json.dumps({"package": name, "pyodide": pyodide_url}, separators=(",", ":"))
    assert "const INLINED_BUILD = null;" in worker_src
    worker_path.write_text(
        worker_src.replace("const INLINED_BUILD = null;", f"const INLINED_BUILD = {inlined_build};", 1),
        encoding="utf-8",
    )
    index = target / "index.html"
    document = index.read_text()
    preload_tags = (
        '  <meta name="anasim-backend" content="pyodide">\n'
        '  <script>if(!matchMedia("screen and (max-width: 999px)").matches){'
        'const w=new Worker("worker.js",{type:"module"}),q=[];'
        'w.onmessage=e=>q.push(e);'
        'w.onerror=()=>q.push({data:{type:"_worker_error"}});'
        'window.__anasimWorker={w,q};}</script>\n'
        '  <link rel="modulepreload" href="app.js">\n'
        '  <link rel="modulepreload" href="transport.js">\n'
        '  <link rel="modulepreload" href="display.js">\n'
        '  <link rel="modulepreload" href="alarms.js">\n'
        '  <link rel="modulepreload" href="audio.js">\n'
        '  <link rel="modulepreload" href="stepping.js">\n'
        '  <script type="module" src="app.js"></script>'
    )
    document = document.replace('  <script type="module" src="app.js"></script>', preload_tags, 1)
    if source_url is not None or ga_measurement_id is not None:
        if source_url is not None:
            document = document.replace(
                'href="https://github.com/robchiral/AnaSim#citation-and-license"',
                f'href="{html.escape(source_url)}#citation-and-license"',
            )
        if ga_measurement_id is not None:
            tag = f"""<head>
  <script async src="https://www.googletagmanager.com/gtag/js?id={ga_measurement_id}"></script>
  <script>
    window.dataLayer = window.dataLayer || [];
    function gtag() {{ window.dataLayer.push(arguments); }}
    gtag('js', new Date());
    gtag('config', '{ga_measurement_id}');
  </script>"""
            document = document.replace("<head>", tag, 1)
    index.write_text(document)
    fingerprint_assets(target)
    shutil.copyfile(ROOT / "LICENSE", target / "LICENSE")
    # GitHub Pages would otherwise run Jekyll over the site.
    (target / ".nojekyll").touch()
    version = re.search(r'^__version__ = "([^"]+)"$', (ROOT / "anasim" / "__init__.py").read_text(), re.M)
    assert version is not None
    files = sorted({*(p.name for p in target.iterdir()), "build.json"})
    (target / "build.json").write_text(json.dumps({
        "app": "anasim",
        "version": version.group(1),
        "package": name,
        "pyodide": pyodide_url,
        "files": files,
    }, indent=2) + "\n")
    return data


def build(
    out: Path,
    source_url: str | None = None,
    *,
    ga_measurement_id: str | None = None,
) -> None:
    if ga_measurement_id is not None and not re.fullmatch(r"G-[A-Z0-9]+", ga_measurement_id):
        raise SystemExit("Expected a GA4 measurement ID such as G-XXXXXXXXXX.")
    out = check_output_dir(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        data = _populate_build_dir(
            staging,
            source_url=source_url,
            ga_measurement_id=ga_measurement_id,
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    backup: Path | None = None
    try:
        if out.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{out.name}.bak-", dir=out.parent))
            backup.rmdir()
            out.rename(backup)
        staging.rename(out)
    except BaseException:
        if backup is not None and backup.exists() and not out.exists():
            backup.rename(out)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup)
    print(f"Built {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} ({len(data) // 1024} KB package)")


def serve(out: Path, port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Serving http://localhost:{port}/ (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--serve", action="store_true", help="serve the build after writing it")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--source-url", help="URL of the source revision used for the hosted build")
    parser.add_argument("--ga-measurement-id", help="GA4 measurement ID for the hosted build")
    parser.add_argument("--pyodide-version", action="store_true", help="print the Pyodide version and exit")
    args = parser.parse_args()
    if args.pyodide_version:
        print(PYODIDE_VERSION)
        return
    build(args.out, source_url=args.source_url, ga_measurement_id=args.ga_measurement_id)
    if args.serve:
        serve(args.out.resolve(), args.port)


if __name__ == "__main__":
    main()
