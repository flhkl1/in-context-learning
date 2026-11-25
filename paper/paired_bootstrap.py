import json, sys, numpy as np, collections
rows=[json.loads(l) for f in sys.argv[2:] for l in open(f)]
Q={json.loads(l)["id"]:json.loads(l) for l in open(sys.argv[1])}
acc=collections.defaultdict(dict)
for r in rows: acc[f"{r['retriever']}@k={r['k']}"][r["id"]]=r["acc"]
def comp(a,b):
    ids=sorted(set(acc[a])&set(acc[b]))
    cl=collections.defaultdict(list)
    for i in ids: cl["+".join(sorted(Q[i]["task"]))].append(acc[a][i]-acc[b][i])
    keys=list(cl); rng=np.random.default_rng(0); d=[]
    for _ in range(5000):
        s=rng.choice(len(keys),len(keys)); v=np.concatenate([cl[keys[j]] for j in s]); d.append(v.mean())
    diff=np.mean([acc[a][i]-acc[b][i] for i in ids])
    print(f"{a} - {b}: {diff*100:+.1f} pts  95% CI [{np.percentile(d,2.5)*100:+.1f}, {np.percentile(d,97.5)*100:+.1f}]  n={len(ids)}")
for k in ["n","3","5"]:
    for b in ["gt","similarity","bm25","random","oracle","needed"]:
        if f"{b}@k={k}" in acc: comp(f"learned@k={k}",f"{b}@k={k}")
