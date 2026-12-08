"""
Render navigation for the active documentation section.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from sphinx import addnodes
from sphinx.environment.adapters.toctree import TocTree


def page_context(app, pagename, templatename, context, doctree):
    api_section = pagename.startswith("api/")
    section_root = "api/index" if api_section else "index"

    def section_toctree():
        adapter = TocTree(app.env)
        fragments = []
        for tree in app.env.get_doctree(section_root).findall(addnodes.toctree):
            # The hidden API entry connects the Sphinx document tree.
            if not api_section and any(
                doc == "api/index" for _, doc in tree["entries"]
            ):
                continue
            resolved = adapter.resolve(
                pagename,
                app.builder,
                tree,
                maxdepth=2,
                titles_only=True,
                collapse=False,
                includehidden=True,
            )
            if resolved is not None:
                fragments.append(app.builder.render_partial(resolved)["fragment"])
        return "".join(fragments)

    context["section_toctree"] = section_toctree
    context["section_root"] = section_root
    context["section_title"] = "API Reference" if api_section else "User Guide"

    # Previous/next links should stay within the selected section as well.
    for relation in ("prev", "next"):
        link = context.get(relation)
        if link:
            other_root = app.builder.get_relative_uri(pagename, "api/index")
            if not api_section and link["link"] == other_root:
                context[relation] = None
            elif api_section and pagename == "api/index" and relation == "prev":
                context[relation] = None


def setup(app):
    app.connect("html-page-context", page_context)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
