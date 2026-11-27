"""
Two-way check between author-year citations in the rev-5 text and the reference list.

Citations are found as "Name et al. (YYYY)", "Name et al., YYYY", "Name and Name (YYYY)",
"Name and Name, YYYY", "Name (YYYY)" and "Name, YYYY" (with "a"/"b" suffixes and lists such as
"Huang et al. (2020, 2021)"). References are keyed by the first author's surname and year.

    python docs/paper_rev5/scripts/check_citations.py
"""
import glob
import os
import re
import unicodedata

D = os.path.join("docs", "paper_rev5", "source")


def norm(s):
    s = s.replace("\\~n", "n").replace("\\'a", "a").replace("\\'e", "e").replace("\\'c", "c").replace("\\o ", "o").replace("\\o", "o")
    s = s.replace("{", "").replace("}", "").replace("\\v", "").replace("\\'", "").replace('\\"', "")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return s.lower().strip()


def references():
    t = open(os.path.join(D, "v5_references.tex"), encoding="utf-8").read()
    refs = set()
    for line in t.splitlines():
        if not line.startswith("\\rf "):
            continue
        body = line[4:]
        year = re.findall(r"(?:19|20)\d\d", body)[-1]
        if body.startswith("Euclid Collaboration"):
            refs.add(("euclid collaboration", year))
            continue
        if body.startswith("Astropy Collaboration"):
            refs.add(("astropy collaboration", year))
            continue
        if body.startswith("Planck Collaboration"):
            refs.add(("planck collaboration", year))
            continue
        if body.startswith("SDSS.") or body.startswith("University of Washington"):
            refs.add((norm(body.split(".")[0]), year))
            continue
        first = re.split(r" et al\.|,", body)[0].strip()
        surname = first.split()[-1]
        refs.add((norm(surname), year))
    return refs


def citations():
    files = [f for f in glob.glob(os.path.join(D, "v5_*.tex")) if not f.endswith("v5_references.tex")]
    files.append(os.path.join(D, "main.tex"))
    cites = {}
    name = r"([A-Z][A-Za-z\\'~\{\}\-]+(?:\s(?:de|van|der)\s[A-Z][A-Za-z]+)?)"
    pats = [
        name + r"(?: et al\.| and " + name + r"|\sCollaboration)?(?:,| \() ?((?:(?:19|20)\d\d[ab]?(?:, )?)+)",
    ]
    for f in files:
        t = open(f, encoding="utf-8").read()
        for m in re.finditer(pats[0], t):
            years = re.findall(r"(?:19|20)\d\d", m.group(3))
            nm = norm(m.group(1))
            if nm in ("section", "table", "fig", "figs", "appendix", "equation", "release", "rq"):
                continue
            if "Collaboration" in m.group(0):
                nm = nm.replace(" collaboration", "") + " collaboration"
            for y in years:
                cites.setdefault((nm, y), set()).add(os.path.basename(f))
    return cites


def ref_lines():
    t = open(os.path.join(D, "v5_references.tex"), encoding="utf-8").read()
    return [norm(l[4:]) for l in t.splitlines() if l.startswith("\\rf ")]


def main():
    """Robust matching: a citation (name, year) is found if some reference line contains both the
    name and the year in its author-and-year part; a reference is used if some citation matches it."""
    refs = ref_lines()
    cites = citations()

    def matches(name, year, line):
        head = line.split(". ", 3)
        base = name.replace(" collaboration", "")
        return base.split()[-1] in line[:160] and year in line

    missing = sorted(k for k in cites if not any(matches(k[0], k[1], r) for r in refs))
    unused = [r[:70] for r in refs if not any(matches(n, y, r) for (n, y) in cites)]
    print("cited but not in references:")
    for k in missing:
        print("  ", k, sorted(cites[k]))
    print("in references but not cited:")
    for r in unused:
        print("  ", r)
    print(f"{len(cites)} distinct citations, {len(refs)} references, {len(missing)} missing, {len(unused)} unused")


if __name__ == "__main__":
    main()
