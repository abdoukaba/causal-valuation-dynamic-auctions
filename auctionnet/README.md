# AuctionNet simulation (Section 11.1, Section OA.18, Tables 12, OA.13–OA.15)

The runs use the open-source AuctionNet environment and its baseline agents
(Su et al. 2024, https://github.com/alimama-tech/AuctionNet). The environment, value generator,
exposure model and agents are not modified. `sim.py` wraps them to impose three interventions:

* audience signal: an agent without the signal sees only its period-average predicted conversion probability;
* commitment: an agent bids a constant multiple m x (target cost per conversion) x (predicted conversion probability);
* payment rule: winners pay their own bid (agents are not retrained).

## Re-analysis from the archived runs (no simulator needed)

    python analyze.py            # prints results/expected_output.txt

`results/runs.jsonl` holds per-agent expected conversions (`value`), realized conversions, spend,
surplus and exposures for all 185 runs (37 per episode, episodes 0–4).

## Full rerun

    git clone https://github.com/alimama-tech/AuctionNet.git AuctionNet
    pip install torch==2.6.0 gin-config func_timeout einops pandas scipy
    export AUCTIONNET_REPO=$PWD/AuctionNet
    for e in 0 1 2 3 4; do python run_grid.py $e results/rerun_$e.jsonl; done

PyTorch 2.6 is needed because the benchmark's agents are TorchScript files. One run takes about
30 seconds and 3 GB of memory. The environment draws true conversion probabilities, exposures and
conversions from fixed seeds, so reruns reproduce the archived values.
