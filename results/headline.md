# CueMind: main results

Win rate against **Stat**, the simulation-based reference player (50% = level with Stat), with 95% intervals.

| System | Single agent (SA) | Team (MA) |
|---|---|---|
| 3B, no forecasts | 25.0% [18, 33] | 25.0% [16, 37] * |
| 3B + forecasts | 34.2% [26, 43] | 38.3% [30, 47] |
| 32B + forecasts | 34.2% [26, 43] | 41.7% [33, 51] |
| 3B + forecasts + LoRA fine-tuning | **54.2% [45, 63]** | 45.0% [36, 54] |
| 3B + shot-test tool | 48.3% [36, 61] * | 45.0% [33, 58] * |
| 32B + shot-test tool | **62.5% [54, 71]** | 54.2% [45, 63] |

| Bots without an LLM | Win rate vs Stat |
|---|---|
| Rule (geometry and hints, no simulation) | 30.8% [23, 40] |
| Test bot (tries 6 shots in the simulator, plays the best) | 60.0% [51, 68] |

No playing noise. 120 games per system on seeds 9000-9059, except * = 60 games on seeds 9000-9029.

- Only one LLM system is clearly above Stat: the 32B single agent with the shot-test tool. A bot with the same tests does about as well.
- Fine-tuning brings the 3B single agent level with Stat.
- The team never won significantly more games than the single agent.

Details: `docs/RESULTS_SCALE_32B.md`, `docs/RESULTS_LORA_V3B.md`, `docs/RESULTS_MEMORY_PILOT.md`, `docs/RESULTS_SCALE_14B.md`.
