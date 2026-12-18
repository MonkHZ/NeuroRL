# Can the agent use a good feeding opportunity while danger persists?

This exploratory follow-up uses a finding from the [meal diagnosis](recovery.md). Most skipped attempts occurred at a rich patch, often with four energy and a predator present. Faster recovery after quiet returned could therefore only address part of the problem. We set the following rules before training the follow-up seeds.

Train 96 new memory policies (seeds 13100–13195) exactly as in the recovery study. Keep each policy frozen. Compare ordinary memory, fast recovery, fast recovery plus each of the following three readout rules, and a policy reading zero throughout.

At a rich patch with energy at most four and health at least two, let the policy read zero recent load for this one decision. It still sees current danger, location, food, health and energy. It may still choose shelter. Carry forward the real stress history after the action. Test this override separately when a predator is present, when it is absent and in both cases. No other decision changes. No policy receives a bonus for eating.

The main follow-up contrast is the **predator-present override versus fast recovery alone**. Use all seeds. Report exact survival and deaths by cause for the three evaluation worlds, plus the same successful strategy measures on the standard world. Report the incidence of taking a different action from the fast policy at otherwise identical physical states and loads. Compare food attempts with deferrals. Retain the original bootstrap method and diversity tolerances. These thresholds are descriptive here because the hypothesis came from examining earlier runs. This is a test on fresh training seeds in the same world, not a new task.
