import hashlib
import importlib
import inspect
import pkgutil
import re
import shutil
import time
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

import mlkit

# GitHub metadata
REPO_SOURCE = Path(__file__).resolve().parents[2]
GITHUB_BLOB_URL = "https://github.com/MarAn13/ml-algorithms/blob/main"

# documentation output paths
DOCS_DIR = Path("docs")
API_DIR = DOCS_DIR / "api"
OVERVIEWS_DIR = DOCS_DIR / "_overviews"
EXAMPLES_DIR = DOCS_DIR / "examples"

# notebooks configuration
NOTEBOOKS_SOURCE = Path("notebooks")
NOTEBOOKS_DIR = EXAMPLES_DIR / "notebooks"
NOTEBOOK_TITLES = {
    "datasets": "Datasets & EDA",
    "estimators": "Estimators",
    "benchmark": "Benchmark",
}

# code snippets configuration
SNIPPETS_SOURCE = Path("examples")
SNIPPETS_DIR = EXAMPLES_DIR / "snippets"


def get_github_source_link(obj: object) -> str:
    """Build a Markdown link pointing to an object's exact source lines on GitHub.

    Args:
        obj: Any Python module, class, or function inspectable via `inspect`.

    Returns:
        A formatted Markdown link with line numbers, or an empty string if source files cannot be resolved.
    """
    try:
        src_file = inspect.getsourcefile(obj)
        if not src_file:
            return ""

        rel_path = Path(src_file).resolve().relative_to(REPO_SOURCE).as_posix()
        lines, start_line = inspect.getsourcelines(obj)
        end_line = start_line + len(lines) - 1
        url = f"{GITHUB_BLOB_URL}/{rel_path}#L{start_line}-L{end_line}"
        return f"[:octicons-mark-github-16: Source]({url}){{ target=_blank }}\n\n"
    except OSError, TypeError, ValueError:
        return ""


def _build_module_overview(
    mod: object,
    mod_name: str,
    rel_dir: Path,
    out_dir: Path,
    leaf_members: list[str],
    child_mods: list[str],
) -> None:
    """Generate `index.md` for a module or subpackage with summary tables.

    Uses a hand-written Markdown template from `OVERVIEWS_DIR` if present (expanding any `{{ table }}` or `{{ table: a, b }}` placeholders), or falls back to the module's `__init__.py` docstring plus an auto-generated summary table.

    Args:
        mod: Imported Python module object.
        mod_name: Fully qualified module path (e.g. `"mlkit.datasets"`).
        rel_dir: Directory path relative to `API_DIR`.
        out_dir: Target output directory where `index.md` will be written.
        leaf_members: Public classes, functions, and constants exposed in `__all__`.
        child_mods: Public child submodules or subpackages.
    """
    custom_overview_path = OVERVIEWS_DIR / f"{rel_dir.as_posix()}.md"
    public_members = leaf_members + child_mods
    child_set = set(child_mods)
    member_set = set(public_members)

    def render_table(names: list[str]) -> str:
        """Render a two-column Markdown table (`Name | Description`) for given members."""
        unknown = [n for n in names if n not in member_set]
        if unknown:
            raise RuntimeError(
                f"[{mod_name}] Custom overview references unknown members: {unknown!r}"
            )
        if not names:
            return ""

        rows = ["| Name | Description |", "| :--- | :--- |"]
        for name in names:
            if name in child_set:
                obj = importlib.import_module(f"{mod_name}.{name}")
                link = f"{name}/index.md"
            else:
                obj = getattr(mod, name, None)
                link = f"{name}.md"

            # extract the first docstring line and escape `|` so it doesn't break table columns
            desc = (
                (inspect.getdoc(obj) or "—").splitlines()[0].strip().replace("|", r"\|")
            )
            rows.append(f"| [`{name}`]({link}) | {desc} |")
        return "\n".join(rows)

    if custom_overview_path.exists():
        body = custom_overview_path.read_text(encoding="utf-8")
        body = re.sub(
            r"\{\{\s*table(?::\s*([^}]+))?\s*\}\}",  # match `{{ table }}` or `{{ table: item1, item2, ... }}`
            lambda m: render_table(
                [x.strip() for x in m.group(1).split(",") if x.strip()]
                if m.group(1)
                else public_members
            ),
            body,
        )
        missing = [
            m for m in public_members if not re.search(rf"\b{re.escape(m)}\b", body)
        ]
        # raise error if not `__all__` members are present in the custom overview
        if missing:
            raise RuntimeError(
                f"[{mod_name}] Custom overview {custom_overview_path.as_posix()!r} is missing members: {missing!r}"
            )
    else:
        body = render_table(public_members) if public_members else ""

    directive = (
        f"[](){{ #{mod_name} }}\n\n"  # register an explicit `autorefs` target
        f"::: {mod_name}\n"
        f"    options:\n"
        f"      members: false\n"
        f"      show_root_heading: false\n"
        f"      show_root_toc_entry: false\n"
    )

    (out_dir / "index.md").write_text(
        f"---\ntitle: {mod_name}\n---\n\n{directive}\n{body.rstrip()}\n",
        encoding="utf-8",
    )


def build_module_docs(
    mod_name: str,
    rel_dir: Path,
    indent: int = 2,
) -> list[str]:
    """Recursively generate API Markdown pages and `.nav.yml` entries for a module tree.

    Args:
        mod_name: Fully qualified module name to document (e.g. `"mlkit.cluster"`).
        rel_dir: Output path relative to `API_DIR`.
        indent: Current YAML indentation level (in spaces) for `.nav.yml` entries.

    Returns:
        A list of formatted YAML navigation lines representing this module and its descendants.
    """
    mod = importlib.import_module(mod_name)
    mod_path = getattr(mod, "__path__", None)
    public_all = getattr(mod, "__all__", [])

    out_dir = API_DIR / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    short_name = mod_name.rsplit(".", 1)[-1]
    pad = " " * indent

    # discover public subpackages/submodules on disk ignoring private files
    submodules = set()
    if mod_path:
        for info in pkgutil.iter_modules([str(p) for p in mod_path]):
            if not info.name.startswith("_"):
                submodules.add(info.name)

    # separate `__all__` into child modules vs. leaf objects (classes, functions, constants)
    child_mods = []
    leaf_members = []

    for name in public_all:
        if name.startswith("_"):
            continue
        obj = getattr(mod, name, None)
        if inspect.ismodule(obj) or name in submodules:
            child_mods.append(name)
        else:
            leaf_members.append(name)

    # include any public subpackages not explicitly listed in `__all__`
    for sub in sorted(submodules):
        if sub not in child_mods:
            child_mods.append(sub)

    has_children = bool(child_mods or leaf_members)

    _build_module_overview(
        mod=mod,
        mod_name=mod_name,
        rel_dir=rel_dir,
        out_dir=out_dir,
        leaf_members=leaf_members,
        child_mods=child_mods,
    )

    # render leaf module with no children as a single clickable navigation link
    if not has_children:
        return [f"{pad}- {short_name}: {rel_dir.as_posix()}/index.md"]

    nav_lines = [f"{pad}- {short_name}:"]
    child_pad = " " * (indent + 4)

    # bind overview page to collapsible section header
    nav_lines.append(f"{child_pad}- {rel_dir.as_posix()}/index.md")

    # generate standalone documentation pages for each public class/function/constant
    for member in leaf_members:
        member_obj = getattr(mod, member, None)
        source_link = (
            get_github_source_link(member_obj) if member_obj is not None else ""
        )
        (out_dir / f"{member}.md").write_text(
            f"---\ntitle: {member}\n---\n\n{source_link}::: {mod_name}.{member}\n",
            encoding="utf-8",
        )
        nav_lines.append(f"{child_pad}- {member}: {rel_dir.as_posix()}/{member}.md")

    # recursive build for child submodules
    for sub in child_mods:
        nav_lines.extend(
            build_module_docs(f"{mod_name}.{sub}", rel_dir / sub, indent + 4)
        )

    return nav_lines


def _extract_py_title(nb_node: nbformat.NotebookNode, fallback_stem: str) -> str:
    """Extract a human-readable page title from a notebook's first Markdown heading.

    Args:
        nb_node: Parsed Jupyter notebook node.
        fallback_stem: Filename stem used if no Markdown heading is found.

    Returns:
        The cleaned heading text, or a title-cased version of `fallback_stem`.
    """
    for cell in nb_node.cells:
        if cell.cell_type == "markdown":
            for line in cell.source.splitlines():
                # strip leading `#` heading markers and any trailing `attr_list` ID block
                cleaned = re.sub(r"\s*\{\s*#[^}]+\}\s*$", "", line.lstrip("# ").strip())
                if cleaned:
                    return cleaned
    return fallback_stem.replace("_", " ").title()


def _format_runtime(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string."""
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes)} minutes {secs:.2f} seconds"


def build_notebooks() -> None:
    """Copy pre-executed `.ipynb` notebooks into `docs/` and write their `.nav.yml`."""
    if NOTEBOOKS_DIR.exists():
        shutil.rmtree(NOTEBOOKS_DIR)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    nav_lines = ["nav:"]

    for stem, title in NOTEBOOK_TITLES.items():
        nb_path = NOTEBOOKS_SOURCE / f"{stem}.ipynb"
        if not nb_path.exists():
            continue

        shutil.copy2(nb_path, NOTEBOOKS_DIR / f"{stem}.ipynb")
        nav_lines.append(f"  - {title}: {stem}.ipynb")

    (NOTEBOOKS_DIR / ".nav.yml").write_text(
        "\n".join(nav_lines) + "\n", encoding="utf-8"
    )


def _file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_snippet_tree(src_dir: Path, out_dir: Path) -> list[str]:
    """Recursively convert and execute `# %%` Python scripts into `.ipynb` notebooks.

    Args:
        src_dir: Source directory containing `# %%` Python example scripts.
        out_dir: Destination directory for executed `.ipynb` files and `.nav.yml`.

    Returns:
        A list of YAML navigation entries for the current directory level.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    nav_entries = []

    py_files = sorted(p for p in src_dir.glob("*.py") if not p.name.startswith("_"))
    expected_notebooks = {f"{p.stem}.ipynb" for p in py_files}

    # remove stale notebooks whose .py source was deleted
    for stale_nb in out_dir.glob("*.ipynb"):
        if stale_nb.name not in expected_notebooks:
            stale_nb.unlink()

    for py_path in py_files:
        out_nb_path = out_dir / f"{py_path.stem}.ipynb"
        current_hash = _file_sha256(py_path)

        # don't rerun the notebooks if .py file has not been changed
        if out_nb_path.exists():
            try:
                cached_nb = nbformat.read(out_nb_path, as_version=4)
                if cached_nb.metadata.get("source_sha256") == current_hash:
                    title = _extract_py_title(cached_nb, py_path.stem)
                    nav_entries.append(f"  - {title}: {out_nb_path.name}")
                    continue
            except Exception:
                # if the notebook is corrupted, rerun it
                ...

        nb_node = jupytext.read(py_path)
        title = _extract_py_title(nb_node, py_path.stem)

        start_time = time.perf_counter()
        client = NotebookClient(
            nb_node,
            timeout=120,
            kernel_name="python3",
            resources={"metadata": {"path": str(py_path.parent)}},
        )
        client.execute()
        elapsed = time.perf_counter() - start_time

        footer_md = (
            f"---\n\n**Total running time of the script:** {_format_runtime(elapsed)}"
        )
        nb_node.cells.append(nbformat.v4.new_markdown_cell(footer_md))
        nb_node.metadata["source_sha256"] = current_hash

        jupytext.write(nb_node, out_nb_path)
        nav_entries.append(f"  - {title}: {out_nb_path.name}")

    sub_dirs = sorted(
        d for d in src_dir.iterdir() if d.is_dir() and not d.name.startswith("_")
    )
    expected_subdirs = {d.name for d in sub_dirs}

    # remove stale subdirectories that no longer exist in src_dir
    for stale_dir in out_dir.iterdir():
        if stale_dir.is_dir() and stale_dir.name not in expected_subdirs:
            shutil.rmtree(stale_dir)

    for sub in sub_dirs:
        sub_out = out_dir / sub.name
        sub_nav = _build_snippet_tree(sub, sub_out)
        if sub_nav:
            (sub_out / ".nav.yml").write_text(
                "nav:\n" + "\n".join(sub_nav) + "\n", encoding="utf-8"
            )
            sub_title = sub.name.replace("_", " ").title()
            nav_entries.append(f"  - {sub_title}: {sub.name}/")
        elif sub_out.exists():
            # remove empty subfolders from navigation
            shutil.rmtree(sub_out)

    return nav_entries


def build_snippets() -> None:
    """Execute `# %%` Python examples and write `.ipynb` pages and `.nav.yml`."""
    SNIPPETS_DIR.mkdir(parents=True, exist_ok=True)

    if not SNIPPETS_SOURCE.exists():
        return

    nav_entries = _build_snippet_tree(SNIPPETS_SOURCE, SNIPPETS_DIR)

    (SNIPPETS_DIR / ".nav.yml").write_text(
        "nav:\n" + "\n".join(nav_entries) + "\n", encoding="utf-8"
    )


def build_examples() -> None:
    """Generate navigation and pages for notebooks and executable code snippets."""
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    (EXAMPLES_DIR / ".nav.yml").write_text(
        "nav:\n  - index.md\n  - Notebooks: notebooks/\n  - Snippets: snippets/\n",
        encoding="utf-8",
    )

    build_notebooks()
    build_snippets()


def main() -> None:
    """Generate API reference, example pages, and `.nav.yml` files for Zensical."""
    if API_DIR.exists():
        shutil.rmtree(API_DIR)
    API_DIR.mkdir(parents=True)

    # top-level docs/.nav.yml sets exact tab titles
    (DOCS_DIR / ".nav.yml").write_text(
        "nav:\n"
        "   - Overview: index.md\n"
        "   - API: api/\n"
        "   - Examples: examples/\n"
        "   - Contributing: contributing.md\n",
        encoding="utf-8",
    )

    build_examples()

    # top-level API tab landing page
    (API_DIR / "index.md").write_text(
        "# API\n\n::: mlkit\n    options:\n      members: false\n",
        encoding="utf-8",
    )

    root = Path(mlkit.__file__).parent
    api_nav_lines = ["nav:"]

    for info in sorted(pkgutil.iter_modules([str(root)]), key=lambda m: m.name):
        if not info.name.startswith("_"):
            api_nav_lines.extend(
                build_module_docs(f"mlkit.{info.name}", Path(info.name), indent=2)
            )

    (API_DIR / ".nav.yml").write_text("\n".join(api_nav_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
