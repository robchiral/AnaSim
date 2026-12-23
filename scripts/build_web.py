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


def check_output_dir(out: Path) -> None:
    """Refuse outputs whose replacement would delete sources or unrelated files."""
    source = ROOT / "anasim" / "web_assets"
    if out == source or source in out.parents:
        raise SystemExit(f"Refusing to build into {out}: it is inside the browser sources.")
    if out.exists() and any(out.iterdir()) and not (out / "build.json").is_file():
        raise SystemExit(f"Refusing to replace {out}: it is not empty and is not a previous build.")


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


def build(
    out: Path,
    source_url: str | None = None,
    *,
    ga_measurement_id: str | None = None,
) -> None:
    if ga_measurement_id is not None and not re.fullmatch(r"G-[A-Z0-9]+", ga_measurement_id):
        raise SystemExit("Expected a GA4 measurement ID such as G-XXXXXXXXXX.")
    check_output_dir(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(
        ROOT / "anasim" / "web_assets",
        out,
        ignore=shutil.ignore_patterns("runtime.json"),
    )
    data = package_zip()
    name = f"anasim-{hashlib.sha256(data).hexdigest()[:12]}.zip"
    (out / name).write_bytes(data)
    pyodide_url = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
    worker_path = out / "worker.js"
    worker_src = worker_path.read_text(encoding="utf-8")
    inlined_build = json.dumps({"package": name, "pyodide": pyodide_url}, separators=(",", ":"))
    assert "const INLINED_BUILD = null;" in worker_src
    worker_path.write_text(
        worker_src.replace("const INLINED_BUILD = null;", f"const INLINED_BUILD = {inlined_build};", 1),
        encoding="utf-8",
    )
    index = out / "index.html"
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
    fingerprint_assets(out)
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    version = re.search(r'^__version__ = "([^"]+)"$', (ROOT / "anasim" / "__init__.py").read_text(), re.M)
    assert version is not None
    (out / "build.json").write_text(json.dumps({
        "version": version.group(1),
        "package": name,
        "pyodide": pyodide_url,
    }, indent=2) + "\n")
    # GitHub Pages would otherwise run Jekyll over the site.
    (out / ".nojekyll").touch()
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
    build(args.out.resolve(), source_url=args.source_url, ga_measurement_id=args.ga_measurement_id)
    if args.serve:
        serve(args.out.resolve(), args.port)


if __name__ == "__main__":
    main()
