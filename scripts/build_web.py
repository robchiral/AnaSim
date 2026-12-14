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
import io
import json
import re
import shutil
import zipfile
from pathlib import Path

PYODIDE_VERSION = "314.0.7"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "build" / "web"


BROWSER_EXCLUDED_MODULES = frozenset({"anasim/__main__.py", "anasim/cli.py", "anasim/local.py"})


def package_zip() -> bytes:
    """Zip Python sources and the license with fixed timestamps for content-based names."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in [ROOT / "LICENSE", *sorted((ROOT / "anasim").rglob("*.py"))]:
            rel = path.relative_to(ROOT).as_posix()
            if rel in BROWSER_EXCLUDED_MODULES:
                continue
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes(), compresslevel=9)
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
    shutil.copytree(ROOT / "anasim" / "web_assets", out)
    data = package_zip()
    name = f"anasim-{hashlib.sha256(data).hexdigest()[:12]}.zip"
    (out / name).write_bytes(data)
    index = out / "index.html"
    document = index.read_text()
    preload_tags = (
        '  <meta name="anasim-backend" content="pyodide">\n'
        '  <link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>\n'
        '  <link rel="preload" href="build.json" as="fetch" crossorigin>\n'
        f'  <link rel="preload" href="{name}" as="fetch" crossorigin>\n'
        '  <link rel="modulepreload" href="app.js">\n'
        '  <link rel="modulepreload" href="transport.js">\n'
        '  <link rel="modulepreload" href="display.js">\n'
        '  <link rel="modulepreload" href="alarms.js">\n'
        '  <link rel="modulepreload" href="audio.js">\n'
        '  <link rel="modulepreload" href="case.js">\n'
        '  <link rel="modulepreload" href="controls.js">\n'
        '  <link rel="modulepreload" href="limits.js">\n'
        '  <link rel="modulepreload" href="monitor.js">\n'
        '  <link rel="modulepreload" href="neuromuscular.js">\n'
        '  <link rel="modulepreload" href="stepping.js">\n'
        '  <link rel="modulepreload" href="trends.js">\n'
        '  <link rel="modulepreload" href="worker.js">\n'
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
        "pyodide": f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/",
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
