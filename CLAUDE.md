# Project rules

## Git
- `main` is the only long-lived branch. Pull `main` before starting work, then branch from it; never commit directly to `main`.
- Open a pull request into `main` for every branch, and delete the branch after it is merged.
- Name branches `<type>/<short-description>`: lowercase, words joined by hyphens, 2–4 words.

  | Type | Use for | Example |
  |---|---|---|
  | `feat/` | New functionality | `feat/telegram-bot` |
  | `fix/` | Bug fixes | `fix/thin-image-crash` |
  | `refactor/` | Code changes that keep behavior the same | `refactor/split-blur-module` |
  | `docs/` | README, reports, experiment write-ups | `docs/reused-work-table` |
  | `data/` | Dataset, labels, splits | `data/relabel-square-boxes` |
  | `exp/` | Training experiments and model changes | `exp/grid-half-width` |
  | `chore/` | Dependencies, config, cleanup | `chore/pin-requirements` |

- Keep one kind of change per branch. If the work turns out to be a different type than the name says, rename the branch.

## Code style
- Write code that is easy to read: clear names, short functions, simple control flow.
- Do not add unnecessary comments. Comment only what the code cannot say itself (a reason, a non-obvious constraint), never what a line does.
- Keep each member's folder (`scraper/`, `preprocessing/`, `training/`, `bot/`) self-contained, and document how to run it in that folder's README.
