# Target journal: Astronomy and Computing (Elsevier, ISSN 2213-1337)

Chosen by the authors on 25 Nov 2026. Requirements were read from the journal's Guide for
Authors (sciencedirect.com/journal/astronomy-and-computing/publish/guide-for-authors) on
25 Nov 2026, 20:30 IST, and are summarised here in my own words. Check the live guide again
before submitting.

## Article types

* **Full Length Article.**
* **Software Release Paper.** Software described, professionally packaged and documented,
  source code at a stable public URL.
* **Data Release Paper.** Data in community formats at a stable public URL.
* **Note on Practice.** Focused on the lessons learned in the course of an astronomical
  computing project. The journal's aims call these "reports on practice": outcomes,
  positive and negative, of applying informatics techniques in astronomy.
* Review and White Papers: contact an editor first.

### Recommendation: Full Length Article

The manuscript makes scientific claims backed by experiments:
* pre-registered controlled re-training (RQ-B);
* an independent, frozen evaluation set;
* a deflector-only baseline and a matching analysis (RQ-A);
* a blind search with graded candidates;
* resolution limits (RQ-C).

That is the work of a regular article, and a Note on Practice would undersell it and leave
little room for the statistics referees will ask for. Two related works in this journal frame
the bar: Jacobs et al. (2022), a perturbation probe of lens finders, and Donatiello et al.
(2026, LUMA), a compact CNN lens finder.

The "lessons learned" character of the paper (an AUC that meant nothing; a unit bug found by
a probe; a calibration set that was also the test set; a test set reused for model choice)
is real and worth keeping as the **Discussion's framing**, not as the article type.

Choose Note on Practice instead only if the authors want a shorter paper centred on those
lessons, with the controlled experiments in an appendix. I don't recommend it, because RQ-B's
answer needs the main text.

## Hard requirements for submission

| Item | Requirement | Status / owner |
|---|---|---|
| Abstract | ≤ 250 words, stands alone, no references, abbreviations defined | rev 4 abstract is ~420 words: **rewrite** (agent, Day 4) |
| Keywords | 1–7, English, avoid multi-word "and/of" keywords | agent drafts (Day 4) |
| Highlights | encouraged: 3–5 bullets, ≤ 85 characters each, separate file named "highlights" | agent drafts (Day 4) |
| Graphical abstract | encouraged, optional | optional, after the figures are settled |
| Source files | editable `.tex` (PDF is not a source); double-column allowed only in LaTeX; the Elsevier LaTeX template is encouraged | rev 5 moves to `elsarticle` if time allows on Day 4; otherwise the current class, converted after approval |
| Title page | concise title (avoid abbreviations), full author names, affiliations, corresponding author | authors confirm the corresponding author |
| References | author–year (name and year in the text); the journal style is applied at proof | current style is already author–year |
| Units | SI, with SI equivalents for anything else | arcsec and nanomaggies appear: add an SI or flux-density equivalent at first use |
| Acknowledgements | separate section directly before the references; include help with language and writing | authors paste the survey texts |
| **Generative-AI declaration** | **mandatory** when AI tools were used: its own section before the references, titled "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process", with the journal's template wording | agent drafts from the true record; **authors edit and approve** |
| CRediT statement | required from the corresponding author: roles per author | **authors** |
| Funding | disclose funding, or state that the research received no specific grant | **authors** |
| Competing interests | declaration (a separate file at submission) | **authors** |
| Research data | "Option C": deposit data (including software, code and models) in a repository and give the link at submission, or explain why sharing is not possible (the statement is published) | **the repository is currently private** and the licence is undecided. Authors decide between a public release (e.g. GitHub plus a Zenodo DOI) and a statement |
| Peer review | single anonymised, at least two reviewers | — |
| Preprint | allowed | arXiv needs an endorser (authors) |

## Consequences for Saturday's restructure

1. **Abstract ≤ 250 words**, built around RQ-A/B/C, with operational numbers only.
2. A **Declaration of generative AI** section before the references, and a CRediT statement.
3. A **data and code availability** statement that matches whatever the authors decide about
   the licence; Option C needs a link or an explanation.
4. The **highlights** file (3–5 lines, ≤ 85 characters each).
5. No length limit, but the referee-facing core should stay short. The rev-4 detail on model S
   (regression, Grad-CAM, probes) moves to appendices, as the plan already says.
