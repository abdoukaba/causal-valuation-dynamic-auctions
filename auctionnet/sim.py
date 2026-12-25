"""Driver for AuctionNet counterfactuals (reuses the official env, value generator and agents)."""
import os, sys, time, math, json
import numpy as np
REPO = os.path.abspath(os.environ.get('AUCTIONNET_REPO', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'AuctionNet')))
sys.path.insert(0, REPO)
os.chdir(REPO)
import collections, collections.abc
collections.Iterable = collections.abc.Iterable
from simul_bidding_env.PvGenerator.NeurIPSPvGen import NeurIPSPvGen
from simul_bidding_env.Environment.BiddingEnv import BiddingEnv
import importlib; C = importlib.import_module("simul_bidding_env.Controller.Controller")
NUM_TICK, NCAT, NPER = 48, 6, 8
NA = NCAT * NPER
BUDGET = np.array(C.Controller.calculate_budget(None), float)
CPA = C.Controller.get_cpa_constraints(None).astype(float)

def make_agents():
    ags = C.Controller.initialize_agents(type('X', (), {'num_category': NCAT})())
    for i, a in enumerate(ags):
        a.budget = BUDGET[i]; a.cpa = CPA[i]; a.category = i // NPER; a.name += str(i); a.reset()
    return ags

def get_winner(slot_pit):
    s = slot_pit.T; w = np.full((s.shape[0], 3), -1, int)
    for pos in (1, 2, 3):
        idx = np.argwhere(s == pos)
        if idx.size: w[idx[:, 0], pos - 1] = idx[:, 1]
    return w

def adjust_over_cost(bids, ocr, winner):
    for a in np.where(ocr > 0)[0]:
        for i in range(3):
            pv = np.where(winner[:, i] == a)[0]
            n = math.ceil(pv.size * ocr[a])
            if n > 0:
                bids[np.random.default_rng(1).choice(pv, n, replace=False), a] = 0

_CACHE = {}
def episode_data(episode):
    """Draw true conversion probabilities and conversion coins once per episode (identical to the env's own seeded draws)."""
    if episode not in _CACHE:
        _CACHE.clear()
        env = BiddingEnv(reserve_pv_price=0.0001, min_remaining_budget=0.1); env.reset(episode)
        gen = NeurIPSPvGen(episode=episode, num_tick=NUM_TICK, num_agent=NA, num_agent_category=NPER, num_category=NCAT)
        TV, CV = [], []
        for t in range(NUM_TICK):
            v = BiddingEnv._generate_values_matrix(env, gen.pv_values[t], gen.pValueSigmas[t])
            TV.append(v)
            CV.append(np.random.default_rng(seed=env.DEFAULT_SEED).binomial(n=1, p=np.clip(v, 0, 1)))
        _CACHE[episode] = (env, gen, TV, CV)
    env, gen, TV, CV = _CACHE[episode]
    env.reset(episode)
    return env, gen, TV, CV

def run_episode(episode, informed=(), first_price=False, fixed_alpha=None, agents=None, coarse=()):
    """informed: agents who bid on the true conversion probability instead of the predicted pValue.
    fixed_alpha: dict agent->constant multiplier (commitment) replacing that agent's own strategy.
    first_price: winners pay their own bid instead of the next-highest bid."""
    informed = set(informed); coarse = set(coarse); fixed_alpha = fixed_alpha or {}
    ags = agents if agents is not None else make_agents()
    for a in ags: a.reset()
    env, gen, TV, CV = episode_data(episode)
    cur = {}
    env._generate_values_matrix = lambda pv, sg: TV[cur['t']]
    env._calculate_conversion_action = lambda values, is_exposed: CV[cur['t']] * is_exposed
    H = [[], [], [], [], []]
    conv = np.zeros(NA); cost_tot = np.zeros(NA); wins = np.zeros(NA); val_won = np.zeros(NA)
    for t in range(NUM_TICK):
        pv, sg = gen.pv_values[t], gen.pValueSigmas[t]; cur['t'] = t
        truev = TV[t]                                        # same draw the env uses for conversions
        cols = []
        for i, a in enumerate(ags):
            if a.remaining_budget < env.min_remaining_budget:
                cols.append(np.zeros(pv.shape[0])); continue
            if i in coarse:      # no audience signal: only the tick-level average conversion probability
                p_in = np.full(pv.shape[0], pv[:, i].mean()); s_in = np.full(pv.shape[0], sg[:, i].mean())
            elif i in informed:  # oracle: true conversion probability
                p_in = np.clip(truev[:, i], 0, 1); s_in = np.zeros_like(sg[:, i])
            else:                # standard AuctionNet signal
                p_in = pv[:, i]; s_in = sg[:, i]
            if i in fixed_alpha:
                cols.append(fixed_alpha[i] * p_in)
            else:
                cols.append(a.bidding(t, p_in, s_in, [x[i] for x in H[0]], [x[i] for x in H[1]],
                                      [x[i] for x in H[2]], [x[i] for x in H[3]], H[4]))
        bids = np.array(cols).T; bids[bids < 0] = 0
        rem = np.array([a.remaining_budget for a in ags])
        ratio = None
        while ratio is None or ratio > 0:
            if ratio and ratio > 0:
                adjust_over_cost(bids, np.maximum((cost - rem) / (cost + 1e-4), 0), winner)
            xi, slot, cpit, exp_, cnv, lwc, mp = env.simulate_ad_bidding(pv, sg, bids)
            if first_price:
                cpit = np.where(slot > 0, bids.T, 0.0)
            cost = (cpit * exp_).sum(1); winner = get_winner(slot)
            ratio = np.maximum((cost - rem) / (cost + 1e-4), 0).max()
        for i, a in enumerate(ags): a.remaining_budget -= cost[i]
        conv += cnv.sum(1); cost_tot += cost; wins += exp_.sum(1); val_won += (exp_ * truev.T).sum(1)
        H[1].append(bids.T.astype(np.float32)); H[4].append(lwc)
        H[0].append(np.stack((pv.T, sg.T), -1).astype(np.float32)); H[2].append(np.stack((xi, slot, cpit), -1).astype(np.float32))
        H[3].append(np.stack((exp_, cnv), -1).astype(np.float32))
    return dict(conv=conv, cost=cost_tot, exposures=wins, value=val_won,
                surplus=CPA * val_won - cost_tot, surplus_real=CPA * conv - cost_tot)

if __name__ == '__main__':
    t0 = time.time(); ags = make_agents(); print('agents', time.time() - t0)
    t0 = time.time(); r = run_episode(0, agents=ags); print('episode', time.time() - t0)
    print('conv', r['conv'].sum(), 'cost', r['cost'].sum().round(1), 'budget', BUDGET.sum())
