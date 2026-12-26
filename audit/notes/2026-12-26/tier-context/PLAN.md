# Does the merge checker judge better when it sees the files and not only the diff?

Fixed 2026-12-26 before any verdict. Author: Claude Opus 5.6, chat with the owner.

**Why.** Of 214 refusals by the tier's model since 1 December, 79 rest on something "not shown" (counted by a word pattern): keys another function returns, a class that may
exist already, a test that may not have run. The prompt holds the diff alone and says "when in doubt, reject".

**Cases** (`build.py`, `cases.json`): 30 worker PRs judged since 5 December, none used in Q100's proxy: a 14 refused on something not shown, b 8 refused otherwise, c 8 merged.
**Arms:** *diff*: today's text. *files*: the same, plus the changed files after the change and the files the job names (at most 20,000 characters), and the fact that the tests passed.
**Judges:** Claude Haiku agents of this chat as a stand-in for the tier (Haiku 5.5 on paid credit), two an arm, 15 cases each, the same split in both arms.
**Truth:** a separate Claude Sonnet agent reads each change in the repository, without the groups, the old verdicts or the arms, and says whether merging was right.

**Rule.** Good = right to merge by the truth reading.
- adopt: with files, good changes approved rise by at least 3 and bad changes approved rise by at most 1.
- too_mild: good rise by at least 3, but bad by more than 1.
- does_not_help otherwise. too_few if the truth holds under 6 good or under 6 bad among all 30.
The same rule is applied to a cascade (files only after a refusal on the diff), reported second and not decisive.
**Amended before any verdict:** the first build (d2aaf39) excluded old cases by number and not by job; rebuilt.
**Limits:** one answer a case; many cases in one sitting; every judge is of one family.
