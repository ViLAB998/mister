# Decision log
 
Each entry records a decision, why it was taken and what it changes. Newest first.

## 2026-12-05 · Live data source: GOAL API instead of API-Football
 
**Context.** Predictions must be made on the current season (2026/27). Transfermarkt Datasets stops on 6 July 2026 and DataHub at 2025/26.
 
**Tested.**
 
- **API-Football, free plan:** the fixtures request for season 2026 fails with *"Free plans do not have access to this season, try from 2022 to 2024."*, thus the api was rejected.
- **GOAL API, free plan** (notebook `1.1-vl-goal-api-test`):
  - round 13 complete (10 matches)
  - starters with role, age and player key; goals, cards and substitutions with minute
  - field presen

**Decision.** GOAL API is the source for the current season.

**Consequences.**
 
- Players must be matched between Transfermarkt and GOAL API (different ids)
- Minutes played are reconstructed from lineups and substitutions (e.g. starter replaced at 37' → 37 minutes; substitute in at 37' → 53 minutes).
- **Terms of use:** GOAL API grants no license on the underlying data, and fantasy sports "may require additional licenses from the relevant rights holders". This is an academic, non-commercial project: data stays on a private DVC remote and is never redistributed. Stated in the Dataset Card.
---
 
## 2026-12-05 · Training window 2021/22–2025/26
 
**Context.** Transfermarkt Datasets covers many Serie A seasons; older seasons reflect a different game.
 
**Evidence** (notebook `1.0-vl-data-check`): the share of called-up players who take the field rises from **0.63** (2018/19) to **0.67–0.68** from 2020/21, consistent with the five-substitution rule (introduced in 2020, permanent since 2022). Older seasons would bias P(plays) downward for bench players.
 
**Decision.** Train on 2021/22–2025/26 (~88,000 called-up player rows). DataHub results start in 2015/16 only to warm up the team Elo ratings.

---
 
## 2026-12-05 · Process: milestone branches
 
**Decision.** Work branches are merged through pull requests into `milestones/milestone-N`; at the end of each milestone, the milestone branch is merged into `main`.