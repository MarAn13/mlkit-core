import importlib
import inspect
import pkgutil
import shutil
import time
from pathlib import Path

import jupytext
import nbformat
from bs4 import BeautifulSoup
from nbconvert import MarkdownExporter
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert.writers import FilesWriter

import mlkit

DOCS_DIR = Path("docs")
API_DIR = DOCS_DIR / "api"


def build_module_docs(
    mod_name: str,
    rel_dir: Path,
    indent: int = 2,
) -> list[str]:
    """Recursively generate docs and `.nav.yml` entries for a module or subpackage."""
    mod = importlib.import_module(mod_name)
    mod_path = getattr(mod, "__path__", None)
    public_all: list[str] = getattr(mod, "__all__", [])

    out_dir = API_DIR / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    short_name = mod_name.rsplit(".", 1)[-1]
    pad = " " * indent

    # discover public subpackages/submodules on disk
    submodules = set()
    if mod_path:
        for info in pkgutil.iter_modules([str(p) for p in mod_path]):
            if not info.name.startswith("_"):
                submodules.add(info.name)

    # separate __all__ into child modules vs. classes/functions/constants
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

    # include any public subpackages not explicitly listed in __all__
    for sub in sorted(submodules):
        if sub not in child_mods:
            child_mods.append(sub)

    has_children = bool(child_mods or leaf_members)

    # module/subpackage landing page (merged into section header via navigation.indexes)
    (out_dir / "index.md").write_text(
        f"---\ntitle: {short_name}\n---\n\n"
        f"::: {mod_name}\n    options:\n      members: {not has_children}\n",
        encoding="utf-8",
    )

    if not has_children:
        return [f"{pad}- {short_name}: {rel_dir.as_posix()}/index.md"]

    nav_lines = [f"{pad}- {short_name}:"]
    child_pad = " " * (indent + 4)

    for member in leaf_members:
        (out_dir / f"{member}.md").write_text(
            f"---\ntitle: {member}\n---\n\n::: {mod_name}.{member}\n",
            encoding="utf-8",
        )
        nav_lines.append(f"{child_pad}- {member}: {rel_dir.as_posix()}/{member}.md")

    for sub in child_mods:
        nav_lines.extend(
            build_module_docs(f"{mod_name}.{sub}", rel_dir / sub, indent + 4)
        )

    return nav_lines


EXAMPLES_DIR = DOCS_DIR / "examples"

NOTEBOOKS_SOURCE = Path("notebooks")
NOTEBOOKS_DIR = EXAMPLES_DIR / "notebooks"
NOTEBOOK_TITLES = {
    "datasets": "Datasets & EDA",
    "estimators": "Estimators",
    "benchmark": "Benchmark",
}

SNIPPETS_SOURCE = Path("examples")
SNIPPETS_DIR = EXAMPLES_DIR / "snippets"


def extract_py_title(nb_node: nbformat.NotebookNode, fallback_stem: str) -> str:
    """Get page title from the first Markdown heading in the notebook, or fall back to filename."""
    for cell in nb_node.cells:
        if cell.cell_type == "markdown":
            for line in cell.source.splitlines():
                cleaned = line.lstrip("# ").strip()
                if cleaned:
                    return cleaned
    return fallback_stem.replace("_", " ").title()


def export_notebook_node(
    nb_node: nbformat.NotebookNode,
    out_dir: Path,
    stem: str,
    exporter: MarkdownExporter,
    runtime_seconds: float | None = None,
) -> None:
    """Clean HTML artifacts, wrap tables, and write Markdown + figure assets."""
    body, resources = exporter.from_notebook_node(nb_node)
    soup = BeautifulSoup(body, "html.parser")

    # remove nbconvert's hardcoded <style scoped> blocks
    for style_tag in soup.find_all("style", scoped=True):
        style_tag.decompose()

    # clean up tables and wrap for horizontal scrolling
    for table in soup.find_all("table"):
        table.attrs.pop("border", None)
        table.attrs.pop("class", None)

        if table.find_parent(class_="md-typeset__scrollwrap"):
            continue

        scrollwrap = soup.new_tag("div", attrs={"class": "md-typeset__scrollwrap"})
        tablewrap = soup.new_tag("div", attrs={"class": "md-typeset__table"})
        table.wrap(scrollwrap)
        table.wrap(tablewrap)

    markdown_output = str(soup).rstrip()
    if runtime_seconds is not None:
        minutes, seconds = divmod(runtime_seconds, 60)
        formatted_time = f"{int(minutes)} minutes {seconds:.2f} seconds"
        markdown_output += (
            f"\n\n---\n\n**Total running time of the script:** {formatted_time}\n"
        )

    writer = FilesWriter(build_directory=str(out_dir))
    writer.write(markdown_output, resources, notebook_name=stem)


def build_notebooks(exporter: MarkdownExporter) -> None:
    if NOTEBOOKS_DIR.exists():
        shutil.rmtree(NOTEBOOKS_DIR)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    nav_lines = ["nav:"]

    for stem, title in NOTEBOOK_TITLES.items():
        nb_path = NOTEBOOKS_SOURCE / f"{stem}.ipynb"
        if not nb_path.exists():
            continue

        nb_node = nbformat.read(nb_path, as_version=4)
        export_notebook_node(nb_node, NOTEBOOKS_DIR, stem, exporter)
        nav_lines.append(f"  - {title}: {stem}.md")

    (NOTEBOOKS_DIR / ".nav.yml").write_text(
        "\n".join(nav_lines) + "\n", encoding="utf-8"
    )


def build_snippet_tree(
    src_dir: Path,
    out_dir: Path,
    exporter: MarkdownExporter,
    executor: ExecutePreprocessor,
) -> list[str]:
    """Recursively convert `# %%` Python scripts into executed Markdown pages and `.nav.yml`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nav_entries = []

    py_files = sorted(p for p in src_dir.glob("*.py") if not p.name.startswith("_"))
    for py_path in py_files:
        nb_node = jupytext.read(py_path)
        title = extract_py_title(nb_node, py_path.stem)

        t0 = time.perf_counter()
        executor.preprocess(nb_node, {"metadata": {"path": str(py_path.parent)}})
        elapsed = time.perf_counter() - t0

        export_notebook_node(
            nb_node, out_dir, py_path.stem, exporter, runtime_seconds=elapsed
        )
        nav_entries.append(f"  - {title}: {py_path.stem}.md")

    sub_dirs = sorted(
        d for d in src_dir.iterdir() if d.is_dir() and not d.name.startswith("_")
    )
    for sub in sub_dirs:
        sub_out = out_dir / sub.name
        sub_nav = build_snippet_tree(sub, sub_out, exporter, executor)
        if sub_nav:
            (sub_out / ".nav.yml").write_text(
                "nav:\n" + "\n".join(sub_nav) + "\n", encoding="utf-8"
            )
            sub_title = sub.name.replace("_", " ").title()
            nav_entries.append(f"  - {sub_title}: {sub.name}/")

    return nav_entries


def build_snippets(exporter: MarkdownExporter) -> None:
    if SNIPPETS_DIR.exists():
        shutil.rmtree(SNIPPETS_DIR)
    SNIPPETS_DIR.mkdir(parents=True, exist_ok=True)

    if not SNIPPETS_SOURCE.exists():
        return

    executor = ExecutePreprocessor(timeout=120, kernel_name="python3")
    nav_entries = build_snippet_tree(SNIPPETS_SOURCE, SNIPPETS_DIR, exporter, executor)

    (SNIPPETS_DIR / ".nav.yml").write_text(
        "nav:\n" + "\n".join(nav_entries) + "\n", encoding="utf-8"
    )


def build_examples() -> None:
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    (EXAMPLES_DIR / ".nav.yml").write_text(
        "nav:\n  - index.md\n  - Notebooks: notebooks/\n  - Snippets: snippets/\n",
        encoding="utf-8",
    )

    exporter = MarkdownExporter()
    build_notebooks(exporter)
    build_snippets(exporter)


def main() -> None:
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
