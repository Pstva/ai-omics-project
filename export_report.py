# /// script
# requires-python = ">=3.11"
# dependencies = ["pypandoc_binary==1.17", "typst==0.15.2"]
# ///
"""Export REPORT.md to REPORT.pdf with `uv run export_report.py`."""

from pathlib import Path

import pypandoc
import typst


REPORT_STYLE = """#show figure.where(kind: image): set image(width: 75%)
#show figure.where(kind: table): fig => {
  // Pandoc wraps each table in a centered alignment block.
  let first = fig.body.body.children.first()
  if first.func() != table.header { return fig }
  let heading = first.children.first().body
  if heading == [Partner] { return fig } // Grid of loss plots.
  set table(
    stroke: 0.45pt + rgb("#a7b0ba"),
    fill: (_, row) => if row == 0 { rgb("#e9edf1") },
  )
  let compact = heading in ([Scenario], [Size per assay])
  set table(inset: (x: 3pt, y: 2pt)) if compact
  set text(size: 8.5pt) if compact
  fig
}"""


def main():
    report = Path(__file__).resolve().with_name("REPORT.md")
    document = pypandoc.convert_file(
        str(report),
        to="typst",
        format="markdown+tex_math_single_backslash",
        extra_args=[
            "--standalone",
            "-V", "papersize=a4",
            "-V", "fontsize=10pt",
            '--variable-json=margin:{"x":"15mm","y":"12mm"}',
            "-V", f"include-before={REPORT_STYLE}",
        ],
    )
    pdf = typst.compile(document.encode("utf-8"), root=str(report.parent))
    output = report.with_suffix(".pdf")
    output.write_bytes(pdf)
    print(output)


if __name__ == "__main__":
    main()
