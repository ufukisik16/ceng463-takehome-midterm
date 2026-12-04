"""Build the submission archive CENG463_Midterm_<StudentID>.zip and check it is complete.

    python -m src.package_submission --id 123456789            # checks + zip (warnings do not block)
    python -m src.package_submission --id 123456789 --strict   # refuse to zip if any check fails
    python -m src.package_submission --check                   # checks only, no zip

Included: report/ (LaTeX source + compiled PDF), src/, data/ (raw files + fixed splits + SOURCES.md),
results/ (tables, report_tables, figures, logs, params, environment.txt), README.md, requirements.txt, run_all.sh.
Excluded: caches, LaTeX build by-products, virtualenvs, internal notes (PROGRESS*.md; add --include-notes to keep them),
'Claude outputs/', dist/, the exam PDF, earlier zip bundles.
The archive is written to dist/CENG463_Midterm_<StudentID>.zip.
"""
import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["report", "src", "data", "results"]
INCLUDE_FILES = ["README.md", "requirements.txt", "run_all.sh"]
EXCLUDE_PARTS = {"__pycache__", ".ipynb_checkpoints", ".venv", "venv", ".git", "Claude outputs", "dist"}
EXCLUDE_SUFFIX = {".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex.gz", ".pyc", ".zip", ".DS_Store"}
NOTES = {"PROGRESS.md", "PROGRESS_Q5_update.md"}

REQUIRED = [
    "report/main.tex", "report/main.pdf", "README.md", "requirements.txt", "run_all.sh",
    "results/environment.txt", "data/SOURCES.md", "data/splits/bank_splits.json", "data/splits/housing_splits.json",
    "results/q5_frozen.json", "results/q5_test_log.json", "results/q3_test_log.json",
    "results/tables/q5_test_metrics.csv", "results/tables/q3_test_metrics.csv",
] + [f"src/{m}.py" for m in ("config", "data", "preprocess", "evaluation", "utils", "env_info", "q1_data_prep",
                              "q2_classification", "q3_regression", "q4_trees_ensembles", "q5_model_selection",
                              "q5_criteria", "report_tables")]


def files_to_pack(include_notes):
    out = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]
    if include_notes:
        out += [ROOT / f for f in NOTES if (ROOT / f).exists()]
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or EXCLUDE_PARTS & set(rel.parts) or p.name in NOTES:
                continue
            if any(p.name.endswith(s) for s in EXCLUDE_SUFFIX):
                continue
            out.append(p)
    return out


def checks():
    problems, notes = [], []
    for f in REQUIRED:
        if not (ROOT / f).exists():
            problems.append(f"missing required file: {f}")
    tex = (ROOT / "report/main.tex").read_text() if (ROOT / "report/main.tex").exists() else ""
    body = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())   # drop LaTeX comments
    n_boxes = len(re.findall(r"\\ufuk\{", body))
    if n_boxes > 0:
        problems.append(f"report/main.tex still has {n_boxes} 'TO WRITE (Ufuk)' boxes")
    for macro in ("<Surname>", "<StudentID>", "<GitHub/Colab link>"):
        if macro in tex:
            problems.append(f"report/main.tex placeholder not filled: {macro}")
    if "\\section{LLM Usage Disclosure}" not in tex:
        problems.append("report/main.tex: LLM Usage Disclosure section missing")
    pdf, src = ROOT / "report/main.pdf", ROOT / "report/main.tex"
    if pdf.exists() and src.exists() and pdf.stat().st_mtime < src.stat().st_mtime:
        problems.append("report/main.pdf is older than main.tex - recompile")
    env = (ROOT / "results/environment.txt").read_text() if (ROOT / "results/environment.txt").exists() else ""
    if "Darwin" not in env and "macOS" not in env:
        notes.append("results/environment.txt is not from a Mac run (re-run `python -m src.env_info` / run_all.sh natively)")
    rt = ROOT / "results/report_tables"
    if rt.exists():
        newest_csv = max((p.stat().st_mtime for p in (ROOT / "results/tables").glob("*.csv")), default=0)
        oldest_rt = min((p.stat().st_mtime for p in rt.glob("*.tex")), default=0)
        if oldest_rt < newest_csv:
            problems.append("results/report_tables is older than results/tables - run `python -m src.report_tables`")
    sources = (ROOT / "data/SOURCES.md").read_text() if (ROOT / "data/SOURCES.md").exists() else ""
    if "TODO (Ufuk)" in sources:
        notes.append("data/SOURCES.md still has the TODO about verifying the Bank file SHA-256")
    return problems, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="student ID for the archive name")
    ap.add_argument("--check", action="store_true", help="run the checks only")
    ap.add_argument("--strict", action="store_true", help="do not build the zip if a check fails")
    ap.add_argument("--include-notes", action="store_true", help="also pack PROGRESS*.md")
    a = ap.parse_args()

    problems, notes = checks()
    print("== submission checks ==")
    for p in problems:
        print("  [FAIL]", p)
    for n in notes:
        print("  [note]", n)
    if not problems:
        print("  all required checks passed")
    if a.check:
        return
    if not a.id:
        sys.exit("give --id <StudentID> to build the archive")
    if problems and a.strict:
        sys.exit("--strict: archive NOT built")
    name = f"CENG463_Midterm_{a.id}.zip"
    files = files_to_pack(a.include_notes)
    (ROOT / "dist").mkdir(exist_ok=True)
    out = ROOT / "dist" / name                            # dist/ is excluded, so the archive never packs itself
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path(f"CENG463_Midterm_{a.id}") / p.relative_to(ROOT))
    size = out.stat().st_size / 1e6
    print(f"== wrote {out}  ({len(files)} files, {size:.1f} MB) ==")


if __name__ == "__main__":
    main()
