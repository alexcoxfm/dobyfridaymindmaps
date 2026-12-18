# Do By Friday topic maps — notes for Claude

Interactive D3 force-directed maps of what's discussed in each episode of Do By Friday. Static site on GitHub Pages: plain HTML/CSS/JS, no build step. Owner is technically literate but not a programmer: prefer simple, working fixes over new frameworks or tooling.

## Layout
- `index.html` landing page; fetches `episodes.json` and renders a card per episode.
- `episodes.json` the episode registry: one entry per map (`number`, `title`, `date`, `description`).
- `episodes/{number}.html` one self-contained map per episode (D3 loaded from a CDN).
- `css/style.css` landing page styles · `404.html` custom 404 · `.nojekyll` tells Pages to skip Jekyll.
- `generate_maps.py` (with `episode_template.html`) makes maps from the transcripts on the Do By Friday Archives site. By default it runs Claude through Claude Code on the Mac (`claude -p`), not the billed API.

## Rules
- New maps come from `generate_maps.py`, not hand-written HTML. Change the look of every map in `episode_template.html`, then regenerate with `--force`.
- Keep every page working when served from the `/dobyfridaymindmaps/` subpath on GitHub Pages: use relative links.
- Caches (`.transcripts/`, `.audio_cache/`) and debug output stay out of git (see `.gitignore`).

## Checks before committing
- `python3 -m http.server 8000`, open the landing page, and open at least one episode map on desktop and at phone width.
- After generating, check the new entry appears in `episodes.json` and its card links to the right file.

## Workflow
- Work on a branch and open a pull request into `main`; don't push straight to `main`.
