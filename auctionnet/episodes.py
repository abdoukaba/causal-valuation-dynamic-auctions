"""Episode-level AuctionNet contrasts and leave-one-episode-out offsets."""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from run_grid import FOCAL
R = {}
for l in open(os.path.join(HERE, 'results', 'runs.jsonl')):
    d = json.loads(l); R[(d['e'], d['name'])] = {k: np.array(v) for k, v in d.items() if isinstance(v, list)}
EPS = sorted(e for e in {e for e, _ in R} if (e, 'nosig') in R)
out = {}
for key in ('value', 'surplus', 'cost'):
    P = {}; A = {}
    for e in EPS:
        b, a = R[(e, 'nosig')][key], R[(e, 'std')][key]
        P[e] = sum(R[(e, f'pilot_{j}')][key][j] - b[j] for j in FOCAL)
        A[e] = sum(a[j] - b[j] for j in FOCAL)
    tot = 1 - sum(A.values())/sum(P.values())
    loo = {e: 1 - sum(A[x] for x in EPS if x != e)/sum(P[x] for x in EPS if x != e) for e in EPS}
    out[key] = dict(pilot={e: P[e]/len(FOCAL) for e in EPS}, rollout={e: A[e]/len(FOCAL) for e in EPS},
                    offset_by_episode={e: 1 - A[e]/P[e] for e in EPS}, pooled=tot, leave_one_out=loo)
    print(key, 'pooled offset %.3f' % tot)
    for e in EPS:
        print('  ep %d  pilot %9.2f  rollout %9.2f  offset %6.2f  LOO offset %6.3f' % (e, P[e]/8, A[e]/8, 1-A[e]/P[e], loo[e]))
json.dump(out, open(os.path.join(HERE, 'results', 'episodes.json'), 'w'), indent=1, default=float)
