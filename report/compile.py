r"""Compile the report and one-pager with Typst (run with the shared _tools venv python).

Usage, from the repo root:   ..\_tools\.venv\Scripts\python report\compile.py [report|onepager]
The portfolio folder is the Typst root so the shared ../../_templates/ import resolves.
"""

import sys

import typst

TARGETS = {"report": ("report/report.typ", "report/minigpt-report.pdf"),
           "onepager": ("onepager/onepager.typ", "onepager/minigpt-onepager.pdf")}

for name in sys.argv[1:] or TARGETS:
    src, pdf = TARGETS[name]
    try:
        typst.compile(src, output=pdf, root="..")
        print("compiled", pdf)
    except typst.TypstError as e:
        print(e.diagnostic.encode("ascii", "replace").decode())
        sys.exit(1)
