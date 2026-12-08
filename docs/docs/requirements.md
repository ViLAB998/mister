# Mister-lite — Requirements
 
## Context
 
Mister-lite helps a fantasy-football manager playing a Serie A league. It predicts how each player is likely to perform in the next round and turns these predictions into practical advice: which players to field and how much to bid at auction.
 
## Functional requirements
 
### Player predictions
 
For every player in a Serie A squad, the system estimates the chance that he plays in the next round, the goals and assists he is expected to contribute, and the chance that he is booked. These estimates are combined into a single expected fantasy score that follows the league's scoring rules.
 
### Rankings
 
The system ranks the players of each role by their expected fantasy score for the next round, so that the user can quickly see who is worth considering.
 
### Best lineup
 
Given the squad the user sends with the request, the system suggests the starting lineup with the highest total expected score, choosing among the formations allowed by the game.
 
### Auction advice
 
During an auction, the system tells the user how much each available player is worth to them, given the remaining budget and the players they already own, both sent with the request, and which players are the best targets.
 
### Model information
 
The system states which version of the model is producing the predictions and how recent the data behind them is, so that the user knows how much to trust them.
 
### Three ways to use it
 
The same features are offered through a REST API for applications, an MCP server for AI assistants, and a web interface for direct use. All three rely on the same underlying logic.
 
### Continuous update
 
After every round, the system collects the new results, retrains its models and puts a new model into use only when it performs at least as well as the current one.
 
## Data requirements
 
### Enough history
 
The models are trained on several recent seasons of player-level data. The data must include not only the players who took the field but also those who were called up and stayed on the bench, otherwise the chance of playing cannot be learned.
 
### Current season
 
The results of each new round must become available shortly after the round ends, so that the predictions for the following round are based on up-to-date information.
 
### Consistent players
 
The same player appears in different sources under different identifiers and spellings. The system must recognize him as one person, so that his history and his current season are combined correctly.
 
### Valid data
 
Before being used, the data is checked for impossible values and for incomplete rounds, so that errors in the sources do not silently reach the models.
 
### No look-ahead
 
The predictions for a round must use only information that was available before that round started. Anything learned afterwards would make the evaluation look better than reality.
 
### Clear provenance
 
Every data source is documented together with its license and terms of use. Data that cannot be redistributed is kept private and is never published with the project.
 
## Model quality
 
### Recent behaviour matters most
 
A player's chances change over the season: a new coach, an injury in the squad or a change of role can turn a regular starter into a substitute, or the other way round. Predictions must therefore give more weight to what happened in the most recent rounds than to older history. For example, a player who spent the last ten matches on the bench is more likely to stay there than his career average suggests.
 
### Better than a simple baseline
 
Each prediction must be more accurate than a simple rule based on the player's recent average; otherwise the model adds no value.
 
### Calibrated probabilities
 
When the system says that something happens with a given probability, it must happen about that often. Advice built on probabilities is only reliable if the probabilities themselves are.
 
### Useful advice
 
Being accurate is not enough: the lineups suggested by the system must earn more fantasy points than lineups chosen with the simple baseline.
 
### Fair evaluation
 
Models are evaluated on rounds they have never seen, in chronological order, as they would be used in reality.
 
## Quality attributes
 
### Responsiveness
 
Answers must be fast enough for interactive use, both from the web interface and from an AI assistant.
 
### Zero running cost
 
The system must run entirely on free services, from data collection to hosting.
 
### Reproducibility
 
Data, code and models are versioned together, so that any result can be reproduced later exactly as it was obtained.
 
### Traceability
 
Every model in use can be traced back to the code, the data and the parameters that produced it, and to the experiments it was compared against.
 
### Explainability
 
Each prediction comes with the main factors that drove it, so that the user can understand why a player is recommended.
 
### Fairness
 
Model performance is reported separately by role and by team strength, so that systematic errors on some groups of players are visible rather than hidden in an average.
 
### Privacy
 
The system has no user accounts and stores no user data: squads and budgets are sent with each request and discarded after the answer. No health or injury data about players is collected.
 
### Security
 
Credentials for external services and for the database are kept outside the repository and are never published.
 
### Maintainability
 
The code is kept consistent and readable through automatic linting and formatting, and its behaviour is protected by automated tests.
 
### Observability
 
The running service is monitored for availability, response times, errors and changes in the incoming data, so that problems are noticed before users report them.
 
## Regulatory classification
 
Mister-lite is a recommendation system for a game. Under the EU AI Act it is a minimal-risk system: it takes no decisions affecting health, safety or fundamental rights, and the user is always free to ignore its suggestions.