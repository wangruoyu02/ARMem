# Prompt sources

- `MovieGenVideoBench.txt` and `MovieGenVideoBench_extended.txt` are copied unchanged from [Self Forcing's prompt directory](https://github.com/guandeh17/Self-Forcing/tree/main/prompts), which distributes the MovieGen Video Bench prompts. Both contain 1,003 prompts. ARMem inference defaults to the extended version.
- Training uses [Self Forcing's filtered, extended VidProM file](https://huggingface.co/gdhe17/Self-Forcing/blob/main/vidprom_filtered_extended.txt). Download it here with `hf download gdhe17/Self-Forcing vidprom_filtered_extended.txt --local-dir prompts`. This approximately 146 MB file is excluded from Git.

The prompt datasets retain their respective upstream terms and attribution.
