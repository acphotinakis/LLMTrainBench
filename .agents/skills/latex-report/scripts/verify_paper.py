"""Check the active llm_flow acmart manuscript. No writes unless --build is set.

This static scanner supports literal braced input/include/bibliography commands;
it is not a TeX interpreter. A successful build and visual inspection remain
separate requirements. Uses the Python standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


class InvalidSource(ValueError):
    pass


def uncomment(text: str) -> str:
    lines = []
    for line in text.splitlines():
        for pos, char in enumerate(line):
            if char == "%":
                backslashes = len(line[:pos]) - len(line[:pos].rstrip("\\"))
                if backslashes % 2 == 0:
                    line = line[:pos]
                    break
        lines.append(line)
    return "\n".join(lines)


def executable_tex(text: str) -> str:
    text = uncomment(text)
    text = re.sub(r"\\begin\{(verbatim\*?|lstlisting|minted)\}.*?\\end\{\1\}", "", text, flags=re.S)
    return re.sub(r"\\verb\*?([^\w\s]).*?\1", "", text)


def inside(root: Path, name: str, suffix: str) -> Path:
    if not name.strip() or re.search(r"[\\#$]", name):
        raise InvalidSource(f"Unsupported dynamic path: {name!r}; resolve it explicitly before verification")
    candidate = root / name.strip()
    if not candidate.suffix:
        candidate = candidate.with_suffix(suffix)
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise InvalidSource(f"Input escapes report directory: {name}")
    if not candidate.is_file():
        raise InvalidSource(f"Missing input: {candidate.relative_to(root)}")
    return candidate


def active_sources(root: Path, entry: str) -> dict[Path, str]:
    found: dict[Path, str] = {}
    visiting: set[Path] = set()

    def visit(file: Path) -> None:
        if file in visiting:
            raise InvalidSource(f"Cyclic input: {file.relative_to(root)}")
        if file in found:
            return
        visiting.add(file)
        text = executable_tex(file.read_text(encoding="utf-8"))
        if not text.strip():
            raise InvalidSource(f"Empty source: {file.relative_to(root)}")
        # includeonly and macro/unbraced paths need TeX expansion; never pretend
        # this scanner resolved them by silently scanning the wrong source set.
        if re.search(r"\\includeonly\b", text):
            raise InvalidSource("includeonly is not supported; verify the complete report")
        if re.search(r"\\(?:input|include)\b(?!\s*\{)", text):
            raise InvalidSource("Use literal braced input/include paths for static verification")
        found[file] = text
        includes = list(re.finditer(r"\\(?:input|include)\s*\{([^{}]*)\}", text))
        if len(includes) != len(re.findall(r"\\(?:input|include)\b", text)):
            raise InvalidSource("Unsupported nested/dynamic input path")
        for match in includes:
            # TeX resolves these paths from its build working directory.
            visit(inside(root, match.group(1), ".tex"))
        visiting.remove(file)

    visit(inside(root, entry, ".tex"))
    return found


# BibTeX scanner: handles nested braces, quoted strings, concatenation, @string,
# @preamble, and @comment. It validates structure, not scholarly metadata truth.
def bib_entries(text: str, filename: str) -> dict[str, dict[str, str]]:
    text = uncomment(text)
    entries: dict[str, dict[str, str]] = {}
    i = 0

    def fail(message: str) -> None:
        raise InvalidSource(f"{filename}: {message}")

    def whitespace(pos: int) -> int:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        return pos

    def balanced(pos: int, opening: str, closing: str) -> int:
        depth = 1
        pos += 1
        while pos < len(text):
            char = text[pos]
            if char == "\\":
                pos += 2
                continue
            if char == opening:
                depth += 1
            elif char == closing:
                depth -= 1
                if not depth:
                    return pos + 1
            pos += 1
        fail("Unterminated braced BibTeX value")
        return pos

    def value(pos: int, end: str) -> int:
        pos = whitespace(pos)
        if pos >= len(text):
            fail("Missing BibTeX value")
        if text[pos] == "{":
            pos = balanced(pos, "{", "}")
        elif text[pos] == '"':
            pos += 1
            while pos < len(text):
                if text[pos] == "\\":
                    pos += 2
                elif text[pos] == "{":
                    pos = balanced(pos, "{", "}")
                elif text[pos] == '"':
                    pos += 1
                    break
                else:
                    pos += 1
            else:
                fail("Unterminated quoted BibTeX value")
        else:
            match = re.match(r"[\w:./+\-]+", text[pos:])
            if not match:
                fail("Missing or malformed BibTeX value")
            pos += match.end()
        pos = whitespace(pos)
        if pos < len(text) and text[pos] == "#":
            return value(pos + 1, end)
        return pos

    while i < len(text):
        i = whitespace(i)
        if i == len(text):
            break
        # BibTeX permits free commentary outside entries. Do not interpret it
        # as evidence or keys, but still inspect every @ construct.
        if text[i] != "@":
            next_entry = text.find("@", i)
            if next_entry == -1:
                break
            i = next_entry
        match = re.match(r"@(\w+)\s*([({])", text[i:])
        if not match:
            fail("Malformed BibTeX entry header")
        kind = match.group(1).lower()
        opening = match.group(2)
        end = "}" if opening == "{" else ")"
        i += match.end()
        if kind == "comment":
            i = balanced(i - 1, opening, end)
            continue
        key = None
        if kind not in {"string", "preamble"}:
            match = re.match(r"\s*([^,\s{}()]+)\s*,", text[i:])
            if not match:
                fail("Entry requires a key followed by a comma")
            key = match.group(1)
            if key.casefold() in {k.casefold() for k in entries}:
                fail(f"Duplicate bibliography key: {key}")
            i += match.end()
        fields: dict[str, str] = {}
        if kind == "preamble":
            i = value(i, end)
            i = whitespace(i)
            if i < len(text) and text[i] == ",":
                i = whitespace(i + 1)
        else:
            while True:
                i = whitespace(i)
                if i >= len(text):
                    fail("Unterminated BibTeX entry")
                if text[i] == end:
                    break
                match = re.match(r"([\w-]+)\s*=", text[i:])
                if not match:
                    fail("Expected BibTeX field = value")
                field = match.group(1).lower()
                if field in fields:
                    fail(f"Duplicate field {field} in {key or kind}")
                i += match.end()
                start = whitespace(i)
                i = value(i, end)
                fields[field] = text[start:i]
                if i < len(text) and text[i] == ",":
                    i += 1
                    continue
                if i >= len(text) or text[i] != end:
                    fail("Expected comma or closing delimiter after BibTeX value")
                break
        if i >= len(text) or text[i] != end:
            fail("Unterminated BibTeX entry")
        i += 1
        if key:
            entries[key] = fields
    return entries


def check_report(root: Path, entry: str = "projreport.tex", build: bool = False,
                 source_only: bool = False) -> dict:
    root = root.resolve()
    result = {"report": str(root), "entry": entry, "errors": [], "warnings": [],
              "tex_files": [], "bibliographies": [], "build": "not checked"}
    errors, warnings = result["errors"], result["warnings"]
    try:
        if not root.is_dir():
            raise InvalidSource(f"No report directory: {root}")
        if Path(entry).name != entry or not entry.endswith(".tex"):
            raise InvalidSource("Entry must be a .tex filename in the report root")
        sources = active_sources(root, entry)
        result["tex_files"] = [str(p.relative_to(root)) for p in sources]
        text = "\n".join(sources.values())
        main = sources[root / entry]
        cls = re.search(r"\\documentclass(?:\[([^]]*)\])?\s*\{([^}]+)\}", main)
        if not cls or cls.group(2).strip() != "acmart":
            errors.append("Preserve documentclass[sigconf]{acmart}")
        for match in re.finditer(r"\\usepackage(?:\[[^]]*\])?\s*\{([^}]+)\}", text):
            forbidden = {"geometry", "titlesec", "biblatex"} & set(re.split(r"\s*,\s*", match.group(1)))
            if forbidden:
                errors.append("Incompatible packages: " + ", ".join(sorted(forbidden)))
        if re.search(r"\\chapter\*?\b", text):
            errors.append("Use the existing acmart sections, not chapter-based scaffolding")
        if not re.search(r"\\begin\{document\}", main) or not re.search(r"\\end\{document\}", main):
            errors.append("Entry must contain begin{document} and end{document}")
        if not re.search(r"\\bibliographystyle\s*\{ACM-Reference-Format\}", text):
            errors.append("Preserve bibliographystyle{ACM-Reference-Format}")
        declared = [name.strip() for m in re.finditer(r"\\bibliography\s*\{([^}]+)\}", text) for name in m.group(1).split(",")]
        if declared != ["projreport"]:
            errors.append("Load bibliography{projreport}")
        entries: dict[str, dict[str, str]] = {}
        bib_files = []
        for name in declared:
            file = inside(root, name, ".bib")
            bib_files.append(file)
            try:
                bibliography = file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                if file.name != "IEEEabrv.bib":
                    raise
                # The vendored IEEE abbreviation file contains Latin-1 comments.
                # Preserve the upstream bytes; never silently replace characters.
                bibliography = file.read_text(encoding="latin-1")
            parsed = bib_entries(bibliography, file.name)
            existing = {k.casefold(): k for k in entries}
            for key in parsed:
                if key.casefold() in existing:
                    raise InvalidSource(f"Duplicate bibliography key across files: {key}")
            entries.update(parsed)
        result["bibliographies"] = [str(p.relative_to(root)) for p in bib_files]
        cited = {k.strip() for m in re.finditer(r"\\(?:full|text|paren|auto|foot|no)?cite[a-z]*\*?(?:\[[^]]*\])*\s*\{([^}]+)\}", text) for k in m.group(1).split(",") if k.strip() != "*"}
        for key in sorted(cited - entries.keys()):
            errors.append(f"Citation has no entry in loaded bibliographies: {key}")
        for key in sorted(cited & entries.keys()):
            if not {"doi", "url", "eprint", "isbn", "howpublished"} & entries[key].keys():
                warnings.append(f"Cited entry has no locator; inspect source: {key}")
        labels = re.findall(r"\\label\s*\{([^}]+)\}", text)
        if len(labels) != len(set(labels)):
            errors.append("Duplicate source labels")
        for match in re.finditer(r"\\(?:ref|eqref|[cC]ref|autoref)\*?\s*\{([^}]+)\}", text):
            for key in match.group(1).split(","):
                if key.strip() not in labels:
                    errors.append(f"Reference has no active label: {key.strip()}")
        for file, source in sources.items():
            for match in re.finditer(r"\\begin\{(?:table|figure)\*?\}\s*\[[^]]*\]\s*\[[^]]*\]", source):
                line = source[:match.start()].count("\n") + 1
                warnings.append(f"{file.relative_to(root)}:{line}: duplicate float placement argument may render literal bracket text")
            for match in re.finditer(r"\[CLAIM NEEDS EVIDENCE\]|PLACEHOLDER_|\bTODO\b|\bXXX\b", source):
                errors.append(f"{file.relative_to(root)}: unresolved rendered marker {match.group()}")
        if errors:
            return result
        if build:
            proc = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", entry], cwd=str(root), capture_output=True, text=True)
            result["build_exit_code"] = proc.returncode
            result["build_output"] = (proc.stdout + proc.stderr)[-12000:]
            if proc.returncode:
                errors.append(f"Report build failed (exit {proc.returncode}); old PDFs do not count")
                result["build"] = "failed"
                return result
        if source_only:
            result["build"] = "not requested (source-only; not report acceptance)"
            return result
        stem = Path(entry).stem
        output = root
        pdf, log = output / f"{stem}.pdf", output / f"{stem}.log"
        result["pdf"] = str(pdf)
        if not pdf.is_file() or not log.is_file():
            errors.append("Missing compiled PDF/log; run the report build")
            return result
        with pdf.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                errors.append("Output is not a PDF")
        generated_names = {f"{stem}.{ext}" for ext in ("pdf", "log", "blg", "bbl", "fls", "aux", "out", "toc", "fdb_latexmk", "synctex.gz")}
        inputs = list(sources) + bib_files + [p for p in (root / "acmart.cls", root / "ACM-Reference-Format.bst") if p.is_file()]
        recorder = output / f"{stem}.fls"
        if recorder.is_file():
            for line in recorder.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("INPUT "):
                    dependency = (root / line[6:]).resolve()
                    if dependency.is_file() and dependency.is_relative_to(root) and dependency.name not in generated_names:
                        inputs.append(dependency)
        newest = max(p.stat().st_mtime_ns for p in inputs)
        if min(pdf.stat().st_mtime_ns, log.stat().st_mtime_ns) < newest:
            errors.append("Stale PDF/log: manuscript or bibliography is newer than the build")
        logfile = log.read_text(encoding="utf-8", errors="replace")
        bad_log = re.compile(r"^!|LaTeX Error|Package .* Error|Fatal error|Emergency stop|undefined (?:references|citations)|(?:Citation|Reference).*undefined|Label\(s\) may have changed|Rerun to get cross-references right", re.I)
        for line in logfile.splitlines():
            if bad_log.search(line):
                errors.append("Build log: " + line.strip())
            elif re.search(r"(?:Overfull|Underfull) \\[hv]box|LaTeX Warning:|Package .* Warning:", line):
                warnings.append("Layout review: " + line.strip())
        blg = output / f"{stem}.blg"
        bbl = output / f"{stem}.bbl"
        if not blg.is_file() or not bbl.is_file():
            errors.append("Missing BibTeX .blg/.bbl output")
        else:
            for line in blg.read_text(encoding="utf-8", errors="replace").splitlines():
                if re.search(r"I couldn't open|I found no|Repeated entry|Warning--I didn't find|---while reading|\((?:There (?:was|were) )?[1-9]\d* error messages?\)", line, re.I):
                    errors.append("BibTeX log: " + line.strip())
        result["build"] = "checked" if not errors else "failed"
    except (OSError, UnicodeError, InvalidSource) as exc:
        errors.append(str(exc))
    return result


def default_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "Fine-Tuning-Report/projreport.tex").is_file():
            return parent / "Fine-Tuning-Report"
    raise InvalidSource("Cannot find Fine-Tuning-Report/projreport.tex; provide report_dir explicitly")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", nargs="?", type=Path)
    parser.add_argument("--entry", default="projreport.tex")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", action="store_true", help="Run latexmk and check generated artifacts")
    group.add_argument("--source-only", action="store_true", help="Check source structure only; not report acceptance")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = args.report_dir or default_root()
        result = check_report(root, args.entry, args.build, args.source_only)
    except InvalidSource as exc:
        result = {"errors": [str(exc)], "warnings": [], "build": "not checked"}
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Active manuscript: {len(result.get('tex_files', []))} TeX files, {len(result.get('bibliographies', []))} loaded bibliographies")
        for kind in ["errors", "warnings"]:
            for item in result[kind]:
                print(f"{kind.upper()}: {item}")
        if result.get("build_exit_code"):
            print(result.get("build_output", ""))
        print("FAIL" if result["errors"] else "PASS: " + result["build"])
        print("Citation truth, scientific evidence, and visual PDF review still require inspection.")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
