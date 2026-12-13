# TA feedback and how we addressed it

The TA discussion (October 16-23, 2026) raised no specific technical issues. The feedback was general: **try several strategies** rather than commit to a single design, and **carry the work out as planned**. We folded it into the October 26 final proposal, which staged the work as a sequence of systems that could each be measured.

| Feedback | What we did | Where it shows |
|---|---|---|
| Try different strategies | Beyond the single agent vs team comparison, we tested five techniques against the same baseline and opponent: showing or hiding the simulator's numbers, game memory, model size (3B, 14B, 32B), **LoRA fine-tuning** per agent role, and a **shot-test tool** that lets an agent try shots in the simulator before choosing. Fine-tuning and the tool are the two that raised the win rate. | [README results](../README.md#results), [`results/headline.md`](../results/headline.md), [`README.md`](README.md) experiment list |
| Do things as per the plan | Every experiment had a written plan with numbered predictions and a decision rule **before** any of its games were played, and a results write-up that scores those predictions. Design changes are recorded with their reasons. | [`plans/`](plans/), `RESULTS_*.md`, [`decisions.md`](decisions.md), [README "Proposal vs delivered"](../README.md#proposal-vs-delivered) |
