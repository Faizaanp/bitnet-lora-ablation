#!/usr/bin/env python3
"""Build docs/paper-v2-submission.md: draft + embedded tables and figures."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "docs", "paper-v2-draft.md")
TABLES = os.path.join(ROOT, "docs", "tables")
OUT = os.path.join(ROOT, "docs", "paper-v2-submission.md")

TABLE_FILES = [
    "table1_rank.md", "table2_modules.md", "table3_lr.md", "table4_finalists.md",
    "table5_significance.md", "table6_engines.md", "table7_adapter_gap.md",
    "table8_zero_shot.md", "table9_escape_paths.md", "table10_multitask.md",
    "table11_extraction_failures.md", "analysis_summary.md", "PROVENANCE.md",
]
FIGURES = [
    ("fig1_b1_rank_curves.svg",
     "Figure 1. B1 selection curves on the locked 100-example sample."),
    ("fig2_finalist_curves.svg",
     "Figure 2. Finalist seed curves on the locked validation sample."),
    ("fig3_adapter_gap.svg",
     "Figure 3. Per-layer adapter rounding margins (adapter-kernel gap)."),
]


def main():
    paper = open(PAPER, encoding="utf-8").read()
    parts = ["## Appendix B. Full generated tables\n"]
    for name in TABLE_FILES:
        p = os.path.join(TABLES, name)
        if os.path.isfile(p):
            parts.append(open(p, encoding="utf-8").read().strip() + "\n")
    parts.append("## Appendix C. Figures\n")
    for name, caption in FIGURES:
        parts.append(f"![{caption}](figures/{name})\n\n*{caption}*\n")
    appendix = "\n".join(parts)
    if "## References" in paper:
        head, tail = paper.split("## References", 1)
        out = head.rstrip() + "\n\n" + appendix + "\n## References" + tail
    else:
        out = paper.rstrip() + "\n\n" + appendix
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(out.rstrip() + "\n")
    print("wrote", OUT, len(out), "chars")


if __name__ == "__main__":
    main()
