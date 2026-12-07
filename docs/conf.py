"""Configuration file for the Sphinx documentation builder."""

# -- Conversion of GitHub alerts ----------------------------------------------
import re
from typing import Any

_GITHUB_ALERT_RE = re.compile(
    r"(?m)^> \[!(NOTE|WARNING)\]\n((?:^>.*(?:\n|$))+)"
)


def _convert_github_alerts(app: Any, docname: str, source: list[str]) -> None:
    """Convert GitHub-style alerts in Markdown files to Sphinx admonitions."""

    def replace(match: re.Match[str]) -> str:
        """Replace a GitHub alert with a Sphinx admonition."""
        kind = match.group(1).lower()
        body = match.group(2)

        lines = []
        for line in body.splitlines():
            if line.startswith("> "):
                lines.append(line[2:])
            elif line.startswith(">"):
                lines.append(line[1:])
            else:
                lines.append(line)

        body_text = "\n".join(lines).strip()

        if kind == "note":
            css_class = "note-lite"
            title = "Note"
        elif kind == "warning":
            css_class = "warning-lite"
            title = "Warning"
        else:
            css_class = kind
            title = kind.title()

        return f"""```{{admonition}} {title}
:class: {css_class}

{body_text}
```"""

    source[0] = _GITHUB_ALERT_RE.sub(replace, source[0])


def setup(app: Any) -> None:
    """Sphinx extension for github alerts.

    This extension converts GitHub-style alerts in
    Markdown files to Sphinx admonitions.
    """
    app.connect("source-read", _convert_github_alerts)


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "FlowGames"
copyright = "2026, the FlowGames team"
author = "Antonio Terpin"
release = "0.1.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    "sphinxcontrib.mermaid",
]

templates_path = ["_templates"]
exclude_patterns = []


source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
myst_heading_anchors = 3


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
