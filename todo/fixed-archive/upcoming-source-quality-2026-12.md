### [FIXED] Upcoming projections conflated verified exceptions and game-day decisions with source failures

The 2026 Week 16 board showed five warnings. Replaying the 24 scheduled teams
on identical inputs kept all 388 active players and resolved one retired
Detroit player still listed by ESPN. New England's season-labelled club chart
supplied the sole missing tight end rank. The other 345 ranks were unchanged.
Of 346 projected skill players, 279 had eligible contract terms and 67 had only
verified first-year contracts that the model must defer.

The [live builder](../../src/prediction/upcoming.py) records corroborating
evidence. [Read-time checks](../../src/contracts/upcoming_status.py) keep
both Kansas City kickers and explain the first listing while the current
charts agree. A matched Dallas event without an explicit roof decision keeps
the weather issue and model defaults. Each refresh checks for a decision.
Conflicting or missing evidence still warns. See
[ADR-0018](../../docs/adr/0018-live-upcoming-week-predictions-espn.md) and
the [response tests](../../tests/test_app_upcoming_status.py).
