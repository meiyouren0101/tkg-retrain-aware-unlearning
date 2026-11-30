"""V2 feature definitions, computed on R; distances use days or numeric years."""
import numpy as np
import gate_reference as v2

def query_rows(D,R,days,refs=None):
    transform=lambda q:(int(q[0]),int(q[1]),int(q[2]),int(days[int(q[3])]))
    I=v2.index([transform(q) for q in R]);rows=[]
    for side in ('rhs','lhs'):
        for i,q in enumerate(D):
            q=tuple(map(int,q));tq=transform(q)
            row=dict(q=q,direction=side,n_R=len(I['sro'][q[:3]]),features=v2.features(tq,side,I))
            if refs is not None:
                ranks=[int(ref['deleted'][side][i]) for ref in refs];lr=np.log(ranks)
                mu=float(np.mean(lr));sd=float(np.std(lr,ddof=1))
                row.update(ranks=ranks,mu=mu,sd=sd,fixed_label=bool(mu-2*sd<=0))
            rows.append(row)
    return rows
