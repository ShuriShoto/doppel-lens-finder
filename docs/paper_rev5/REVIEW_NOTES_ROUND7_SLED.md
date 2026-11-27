# SLED check (27 Nov 2026): done by the reviewer in Manan's signed-in session

SLED (https://sled.amnh.org) holds 19,431 lens entries. Searched as a registered user (ShuriShoto); entries private to other users would not be visible.

The cone-search radius on the site is in **degrees**. That was verified with a positive control: SDSSJ0000+2832 (RA 0.106460, Dec 28.536650) at r = 0.0056° returns exactly that one entry.

| Candidate (search rank) | RA, Dec | Within 20″ (0.0056°) | Within 5′ (0.0833°) |
|---|---|---|---|
| 6 | 229.8140, +11.8850 | 0 | 0 |
| 27 | 205.5375, +17.0537 | 0 | 0 |
| 41 | 201.9019, +53.4273 | 0 | 0 |

**Result: SLED lists no lens, candidate or contaminant within 5′ of any of the three candidates.**

## For the agent
1. Replace the SLED sentence in §6.4 ("The SLED database … requires a login and was not checked.[P14]") with a statement of this result. Suggested wording: "Nor does the Strong Lens Database (SLED; https://sled.amnh.org), searched on 27 November 2026, list any lens, candidate or contaminant within 5′ of any of the three."
2. Remove P14 from the open items. Add SLED to the list of catalogues checked wherever that list appears, including conclusion 7's "none in any catalogue we checked".
3. Cite the SLED paper: Vernardos et al. (2024), MNRAS. Check the record on Crossref before adding it.
4. Rebuild both PDFs and rerun the three checks. Commit and push (to the private origin only). Record this in the decision log.
