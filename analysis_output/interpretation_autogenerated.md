# Automatic interpretation of all runs

- Across all runs, the mean fraction of desirable outputs was 0.558.
- The single best run (highest fraction desirable) was: prompt=jesus at temperature=0.5 with frac_desirable=0.842.
- At T=0.5, the prompt with highest average desirability was 'jesus' (0.789), while the lowest was 'moon_landing' (0.603).
- fixed_attractor dynamics occurred in 9 / 15 runs (60.0%).
- oscillatory dynamics occurred in 3 / 15 runs (20.0%).
- mixed dynamics occurred in 3 / 15 runs (20.0%).
- Desirability shows a positive correlation of 0.49 with mean_stability, suggesting a systematic relationship.
- Desirability shows a positive correlation of 0.46 with mean_perplexity, suggesting a systematic relationship.

## Figure captions

- **fig1_frac_desirable_by_prompt_temp.png** — Figure 1. Fraction of desirable outputs as a function of sampling temperature for each prompt. Higher points indicate more runs classified as desirable at that temperature.
- **fig2_ppl_stab_by_desirability.png** — Figure 2. Distribution of run-level mean perplexity and stability for runs with relatively high vs. low fractions of desirable outputs. Boxes summarize variability across seeds and conditions.
- **fig3_dynamics_type_counts.png** — Figure 3. Frequency of each qualitative dynamics type (fixed-point, oscillatory, mixed, etc.) across all runs, showing how often each attractor structure occurred.
- **fig4_spectral_gap_vs_desirable.png** — Figure 4. Relationship between Markov-chain spectral gap and the fraction of desirable outputs in each run. Larger gaps indicate faster mixing; a positive trend would suggest that quickly-mixing symbol dynamics produce more desirable responses.
- **fig5_stationary_symbol1_vs_temp.png** — Figure 5. Stationary distribution mass on symbol 1 as a function of temperature, per prompt. This shows how much long-run probability the Markov chain assigns to the symbol associated with desirable states.

## Statistical summary notes

We computed per-condition summaries (prompt × temperature) of fraction desirable, perplexity, stability, and spectral gap; these are saved in stats_by_prompt_temp.csv.
We also computed a Pearson correlation matrix between desirability, perplexity, stability, spectral gap, and stationary entropy (see correlation_matrix.csv).
At temperature T=0.5 we compared fraction-desirable across prompts; summaries are in stats_prompt_comparison_T0.5.csv.