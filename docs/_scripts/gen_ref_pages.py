import importlib
import inspect
import pkgutil
import shutil
from pathlib import Path

import mlkit

DOCS_DIR = Path("docs")
API_DIR = DOCS_DIR / "api"


def build_module_docs(
    mod_name: str,
    rel_dir: Path,
    indent: int = 2,
) -> list[str]:
    """Recursively generate docs and .nav.yml entries for a module or subpackage."""
    mod = importlib.import_module(mod_name)
    mod_path = getattr(mod, "__path__", None)
    public_all: list[str] = getattr(mod, "__all__", [])

    out_dir = API_DIR / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    short_name = mod_name.rsplit(".", 1)[-1]
    pad = " " * indent

    # discover public subpackages/submodules on disk
    submodules: set[str] = set()
    if mod_path:
        for info in pkgutil.iter_modules([str(p) for p in mod_path]):
            if not info.name.startswith("_"):
                submodules.add(info.name)

    # separate __all__ into child modules vs. classes/functions/constants
    child_mods: list[str] = []
    leaf_members: list[str] = []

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


def main() -> None:
    if API_DIR.exists():
        shutil.rmtree(API_DIR)
    API_DIR.mkdir(parents=True)

    # top-level docs/.nav.yml sets exact tab titles
    (DOCS_DIR / ".nav.yml").write_text(
        "nav:\n  - Overview: index.md\n  - API: api/\n  - Contributing: contributing.md\n",
        encoding="utf-8",
    )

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
