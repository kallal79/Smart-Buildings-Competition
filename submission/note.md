# Smart Buildings: checked public controller

The policy in this notebook is Rishabh Bafna's, from [Smart Buildings Competition | Beginner Friendly](https://www.kaggle.com/code/rishabhbafnaiiitd/smart-buildings-competition-beginner-friendly); all credit for it goes there and to the
authors that notebook credits. I have not changed the controller.

I picked it by running the strongest public controllers through the round 2 simulator on 6 of the
training scenarios (every training building, all five climates, full 30-day episodes), scored the way the
gateway does: mean of |mean per-step reward| over scenarios, lower is better.

| controller | mean | b1/fairbanks_1 | b2/singapore_1 | b4/atlanta_5 | b5/denver_3 | b7/phoenix_3 | b8/fairbanks_8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Smart Buildings Competition | Beginner Friendly** | 0.01371 | 0.0422 | 0.0046 | 0.0063 | 0.0035 | 0.0054 | 0.0203 |
| sbx-ctrl-y | 0.01413 | 0.0433 | 0.0046 | 0.0063 | 0.0035 | 0.0055 | 0.0217 |
| Smart Buildings Cold Standby 282 | 0.01459 | 0.0452 | 0.0047 | 0.0063 | 0.0034 | 0.0054 | 0.0225 |
