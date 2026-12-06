# Anime Recommender

> A fast way to turn "I liked this" into "watch this next."

Anime Recommender is a portfolio project that helps viewers discover their next
show from the anime they already enjoy. Pick up to three titles, get a focused
shortlist, and see a plain-language reason behind every suggestion.

![Anime Recommender interface](docs/screenshots/anime-recommender.png)

## The experience

Finding a new anime can be noisy. A long catalog and a generic popularity list
do not tell someone why a title fits their taste.

This project makes that decision easier:

- Search a catalog of more than 27,000 anime titles.
- Start with familiar favourites instead of a blank search box.
- Receive visual recommendations with poster artwork.
- Read a clear explanation such as shared genres, themes, or story signals.
- Fall back to well-rated, widely watched titles when a close match is not
  available.

## What this project demonstrates

This is not just a UI mockup. It demonstrates how a recommendation experience
can be made understandable and dependable:

- Product thinking: the flow starts from a viewer's existing taste.
- Explainable recommendations: every result gives a human-readable reason.
- Thoughtful edge cases: invalid, duplicate, unknown, empty, and fallback
  states are covered.
- Reproducible delivery: a fresh clone can build and run a small demo without
  pre-generated files from a developer machine.
- Offline recommendation evaluation with ranking metrics and catalog quality
  checks, using genre overlap as a documented relevance proxy.
- Responsible data handling: generated indexes, large catalog exports, local
  settings, and credentials stay out of version control.

## Built for a portfolio conversation

The interesting question behind this project is not only "Can it recommend an
anime?" It is "Can a user understand why?"

The interface deliberately avoids presenting a mysterious percentage as a
promise. Instead, it connects a recommendation to familiar signals such as
shared Action, Fantasy, or Sci-Fi tags, and explains when the system has used
a broader popularity-based fallback.

## Data credit

The larger local catalog is sourced through the
[Tenrai API](https://api.tenrai.org/documentation). Tenrai is a beta public API
with data from third-party sources. Anime titles, descriptions, and artwork
remain the property of their respective rights holders. See the
[Tenrai Terms of Service](https://tenrai.org/terms) before using a full catalog
outside this portfolio project.

## Explore the project

For local setup, data refreshes, testing, CI, and implementation details, see
[the development guide](docs/DEVELOPMENT.md).

## Current scope

This is a content-based recommender and does not store user accounts, watch
history, or personal ratings. Recommendation quality depends on the available
catalog descriptions and tags.
