# Review notes, round 6 (27 Nov 2026): Manan's decisions

Read this with rounds 4 and 5. Where it differs from them, this file wins.

## Done by the reviewer
- **CRediT statement** is now written in `v5_declarations.tex`, from Manan's list. Elsevier spelling is used. It compiles. Only the corresponding author and e-mail remain red.
  - Manan Mathur Chakravarthy: Conceptualization, Methodology, Software, Investigation, Data curation, Resources, Visualization, Writing – original draft, Writing – review & editing, Project administration.
  - Vihaan Kshirsagar: Conceptualization, Validation, Formal analysis, Supervision, Visualization, Writing – original draft, Writing – review & editing, Project administration.

## Manan's decisions (these settle D8 and D9 of round 5)
1. **Licence: MIT**, with copyright "Manan Mathur Chakravarthy and Vihaan Kshirsagar", 2026.
2. **Commit e-mail: Manan's GitHub no-reply address**, `309096330+ShuriShoto@users.noreply.github.com`. The GitHub user id 309096330 was looked up from the public API. Manan will confirm in his session which address he wants. If he confirms the no-reply:
   - Set it as this repository's local `user.email`. Do not change the global setting.
   - Rewrite the existing 20 commits to it with `git filter-repo --mailmap`, mapping the old personal address to the no-reply. Do this before the repository goes public. Back up `.git` first, as a zip outside OneDrive.
   - Then do D1: commit this week's work on a new branch.
   - Pushing a rewritten history needs a force-push. **Ask Manan before any push.**
   - Do not make the repository public and do not create a release. Manan does both.

## Still open (authors)
Title, corresponding author and e-mail, and SLED (Manan is registering now).

## Addendum (later on 27 Nov)
- **Supervision has been removed from Vihaan's CRediT roles.** The project was supervised by the authors' physics teacher, so the first line of the Acknowledgements now thanks him. Edited in `v5_declarations.tex`, and it compiles. CRediT lists authors only, so he does not appear there.
- **Commit e-mail is still to be confirmed by Manan.** He has been told the GitHub no-reply format can't be shortened. Use whichever address he confirms in his session.
- **Corresponding author: Manan Mathur Chakravarthy, manan.m.chakravarthy@gmail.com.** Both authors' e-mail addresses now appear under the byline in `main.tex` and `main_clean_preview.tex`, and the corresponding-author line in `v5_declarations.tex` is filled in. These edits were made by the reviewer and compile; keep them. In `elsarticle`, use `\cortext` and `\ead` for the same information. The title is still being chosen.
- **Correction (supersedes the line above about the authors' physics teacher):** the authors have decided not to name their teacher. The first line of the Acknowledgements now reads "We thank our physics teacher for feedback and oversight during this project." Edited by the reviewer; it compiles. Keep it as it is, and do not add his name anywhere.
- **Vihaan has agreed to his e-mail address appearing on the paper.** He has no clone of the repository, so the history rewrite affects no one else.
- **§5.1 "Software and AI assistance" and the AI declaration were rewritten by the reviewer at the authors' request** (in `v5_s5_protocol.tex` and `v5_declarations.tex`; backups are the `*.before_ai_rewrite.tex` files). The new text names only Claude Opus 5.5 and drops the [P15] marker on the declaration. Keep both texts word for word; do not expand them or re-add detail. The name split is confirmed: "Mathur" is a middle name, so CITATION.cff stays as it is.
- **The title is final: "Doppel: how CNN strong-lens finders are fooled by look-alikes and lens galaxies, and how to test for it".** The reviewer has set it in `main.tex` and `main_clean_preview.tex`, removing the old subtitle line, the title's [P15] marker and "(title provisional…)", and in `CITATION.cff` (preferred-citation) and `.zenodo.json`. The software's own title in CITATION.cff is deliberately unchanged. Also update the revision record (P15) and the README to match, and keep the title word for word everywhere.
