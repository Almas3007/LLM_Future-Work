import numpy as np, json, time, platform, os
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
np.random.seed(0)
R = {"meta":{}, "exp":{}}
R["meta"]["numpy"]=np.__version__
import sklearn; R["meta"]["sklearn"]=sklearn.__version__
R["meta"]["cpu"]=platform.processor() or platform.machine(); R["meta"]["python"]=platform.python_version()

def prep(loader, hidden, name):
    d=loader(); X,y=d.data,d.target
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
    sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xte=sc.transform(Xte)
    clf=MLPClassifier(hidden_layer_sizes=hidden,activation='relu',solver='adam',
        alpha=1e-4,max_iter=600,random_state=42,early_stopping=False).fit(Xtr,ytr)
    return dict(name=name,Xtr=Xtr,Xte=Xte,ytr=ytr,yte=yte,clf=clf,
                Ws=[w.copy() for w in clf.coefs_],bs=[b.copy() for b in clf.intercepts_])

def forward(Ws,bs,X,quant_act=None,calib=None):
    a=X
    L=len(Ws)
    for i,(W,b) in enumerate(zip(Ws,bs)):
        if quant_act is not None and i>0:   # quantize hidden activations (relu>=0)
            a=quant_act(a,calib[i])
        z=a@W+b
        if i<L-1: a=np.maximum(z,0)
        else: a=z
    return a
def preds(out):
    return (out[:,0]>=0).astype(int) if out.shape[1]==1 else out.argmax(1)
def acc(Ws,bs,X,y,**kw):
    out=forward(Ws,bs,X,**kw); return float((preds(out)==y).mean())

# ---- quantization ----
def q_sym(W,b,axis=None,group=None):
    qmax=2**(b-1)-1
    Wq=W.copy().astype(np.float64)
    if group:   # group along input dim (rows)
        n_in,n_out=W.shape; nsc=0
        for j in range(n_out):
            col=W[:,j]
            for s0 in range(0,n_in,group):
                seg=col[s0:s0+group]; m=np.max(np.abs(seg)); 
                sc=m/qmax if m>0 else 1.0
                Wq[s0:s0+group,j]=np.round(np.clip(seg/sc,-qmax,qmax))*sc; nsc+=1
        return Wq,nsc
    if axis is None:
        m=np.max(np.abs(W)); sc=m/qmax if m>0 else 1.0
        return np.round(np.clip(W/sc,-qmax,qmax))*sc,1
    else:  # per-output-channel (axis=0 reduce over inputs)
        m=np.max(np.abs(W),axis=0,keepdims=True); sc=np.where(m>0,m/qmax,1.0)
        return np.round(np.clip(W/sc,-qmax,qmax))*sc, W.shape[1]

def quantize_model(base,b,scheme,group=None):
    Ws=[]; nsc=0
    for W in base["Ws"]:
        if scheme=="per-tensor": Wq,s=q_sym(W,b)
        elif scheme=="per-channel": Wq,s=q_sym(W,b,axis=0)
        elif scheme=="group": Wq,s=q_sym(W,b,group=group)
        Ws.append(Wq); nsc+=s
    nW=sum(W.size for W in base["Ws"])
    eff_bits=(nW*b+nsc*16)/nW
    mse=float(np.mean([np.mean((a-b2)**2) for a,b2 in zip(Ws,base["Ws"])]))
    return Ws,eff_bits,mse,nsc,nW

def act_calib(base,b_a):
    # static per-layer input absmax from training data (unsigned for relu inputs)
    a=base["Xtr"]; cal={}; Ws,bs=base["Ws"],base["bs"]
    for i,(W,bb) in enumerate(zip(Ws,bs)):
        if i>0: cal[i]=(float(np.max(np.abs(a))),b_a)
        z=a@W+bb; a=np.maximum(z,0) if i<len(Ws)-1 else z
    def qa(x,c):
        m,bb=c; qm=2**bb-1; sc=m/qm if m>0 else 1.0
        return np.round(np.clip(x/sc,0,qm))*sc
    return qa,cal

def main():
    digits=prep(load_digits,(128,64),"UCI-Digits (1797x64,10-cls)")
    bc=prep(load_breast_cancer,(32,16),"UCI-BreastCancer (569x30,2-cls)")
    for D in (digits,bc):
        # sanity: my forward matches sklearn predict
        my=preds(forward(D["Ws"],D["bs"],D["Xte"]))
        match=float((my==D["clf"].predict(D["Xte"])).mean())
        a0=acc(D["Ws"],D["bs"],D["Xte"],D["yte"])
        D["acc0"]=a0; D["match"]=match
    R["datasets"]={D["name"]:{"baseline_acc":D["acc0"],"forward_match":D["match"],
        "n_params":int(sum(w.size for w in D["Ws"])),
        "layers":[list(w.shape) for w in D["Ws"]]} for D in (digits,bc)}

    # E1: granularity x bit-width (digits)
    e1=[]
    for scheme,grp in [("per-tensor",None),("per-channel",None),("group",32),("group",16)]:
        for b in [8,6,4,3,2]:
            Ws,eb,mse,nsc,nW=quantize_model(digits,b,scheme,grp)
            e1.append(dict(scheme=scheme if not grp else f"group-{grp}",bits=b,eff_bits=round(eb,3),
                acc=round(acc(Ws,digits["bs"],digits["Xte"],digits["yte"]),4),
                wmse=mse,compress=round(32/eb,2)))
    R["exp"]["E1_granularity_bitwidth"]={"dataset":digits["name"],"baseline_acc":digits["acc0"],"rows":e1}

    # E2: joint weight+activation quant (digits), per-channel weights
    e2=[]
    for bw,ba in [(8,8),(8,16),(6,8),(4,8),(4,4),(3,8),(4,16)]:
        Ws,eb,mse,_,_=quantize_model(digits,bw,"per-channel")
        qa,cal=act_calib(digits,ba)
        e2.append(dict(w_bits=bw,a_bits=ba,eff_w_bits=round(eb,2),
            acc=round(acc(Ws,digits["bs"],digits["Xte"],digits["yte"],quant_act=qa,calib=cal),4)))
    R["exp"]["E2_joint_w_a"]={"dataset":digits["name"],"baseline_acc":digits["acc0"],"rows":e2}

    # E3: magnitude pruning + 2:4 structured
    def prune_mag(base,p):
        Ws=[]
        for W in base["Ws"]:
            t=np.quantile(np.abs(W),p); Ws.append(np.where(np.abs(W)>=t,W,0.0))
        return Ws
    def prune_2of4(base):
        Ws=[]
        for W in base["Ws"]:
            n_in,n_out=W.shape; M=W.copy()
            for j in range(n_out):
                col=M[:,j]
                for s0 in range(0,n_in-n_in%4,4):
                    blk=col[s0:s0+4]; idx=np.argsort(np.abs(blk))[:2]; blk[idx]=0.0
            Ws.append(M)
        return Ws
    e3=[]
    for p in [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95]:
        Ws=prune_mag(digits,p)
        sp=float(np.mean([np.mean(w==0) for w in Ws]))
        e3.append(dict(target_sparsity=p,actual_sparsity=round(sp,3),
            acc=round(acc(Ws,digits["bs"],digits["Xte"],digits["yte"]),4),kind="magnitude"))
    Ws24=prune_2of4(digits)
    sp24=float(np.mean([np.mean(w==0) for w in Ws24]))
    e3.append(dict(target_sparsity=0.5,actual_sparsity=round(sp24,3),
        acc=round(acc(Ws24,digits["bs"],digits["Xte"],digits["yte"]),4),kind="2:4-structured"))
    R["exp"]["E3_pruning"]={"dataset":digits["name"],"baseline_acc":digits["acc0"],"rows":e3}

    # E4: per-layer sensitivity + automated mixed-precision search vs uniform
    base=digits; nlayers=len(base["Ws"]); cand=[2,3,4,6,8]
    params=[w.size for w in base["Ws"]]; tot=sum(params)
    def acc_assign(bits):
        Ws=[]
        for W,b in zip(base["Ws"],bits): Wq,_=q_sym(W,b,axis=0); Ws.append(Wq)
        return acc(Ws,base["bs"],base["Xte"],base["yte"])
    def avgbits(bits): return sum(b*p for b,p in zip(bits,params))/tot
    sens=[]
    for i in range(nlayers):
        row={}
        for b in cand:
            bits=[8]*nlayers; bits[i]=b; row[b]=round(acc_assign(bits),4)
        sens.append(row)
    # uniform
    uni=[dict(avg_bits=round(b,3),acc=round(acc_assign([b]*nlayers),4)) for b in cand]
    # evolutionary/random search -> Pareto (acc vs avg bits)
    rng=np.random.default_rng(1); pop=[]
    for _ in range(400):
        bits=[int(rng.choice(cand)) for _ in range(nlayers)]
        pop.append((avgbits(bits),acc_assign(bits),bits))
    # pareto front (min bits, max acc)
    pareto=[]
    for ab,ac,bt in sorted(pop):
        if not pareto or ac>pareto[-1]["acc"]+1e-9:
            pareto.append(dict(avg_bits=round(ab,3),acc=round(ac,4),bits=bt))
    # matched comparison: best search assignment at avg_bits<=4 vs uniform b=4
    matched=[]
    for cap,ubit in [(2.1,2),(2.5,2),(3.0,3),(3.5,3)]:
        cands=[p for p in pop if p[0]<=cap+1e-9]
        best=max(cands,key=lambda x:x[1]) if cands else None
        matched.append(dict(budget_avg_bits=cap,
            uniform_bits=ubit,uniform_avg_bits=float(ubit),uniform_acc=round(acc_assign([ubit]*nlayers),4),
            search_best_acc=round(best[1],4),search_best_bits=best[2],search_best_avg_bits=round(best[0],3),
            gain_pts=round((best[1]-acc_assign([ubit]*nlayers))*100,2)))
    R["exp"]["E4_mixed_precision"]={"dataset":base["name"],"baseline_acc":base["acc0"],
        "cand_bits":cand,"layer_params":params,
        "sensitivity":sens,"uniform":uni,"pareto":pareto,"matched":matched}

    # E5: latency/memory microbenchmark (real wall-clock)
    import scipy.sparse as sp
    e5=[]
    for n in [256,512,1024]:
        A=np.random.randn(n,n).astype(np.float32); B=np.random.randn(n,n).astype(np.float32)
        reps=5
        t=time.perf_counter()
        for _ in range(reps): _=A@B
        td=(time.perf_counter()-t)/reps
        row=dict(size=n,dense_ms=round(td*1e3,3),gflops=round(2*n**3/td/1e9,2))
        for s in [0.9,0.95,0.99]:
            mask=(np.random.rand(n,n)<s); As=A.copy(); As[mask]=0; Asp=sp.csr_matrix(As)
            t=time.perf_counter()
            for _ in range(reps): _=Asp@B
            ts=(time.perf_counter()-t)/reps
            row[f"sparse_{int(s*100)}_ms"]=round(ts*1e3,3)
            row[f"speedup_{int(s*100)}"]=round(td/ts,2)
        e5.append(row)
    # memory footprint of a weight tensor at precisions
    nW=sum(w.size for w in digits["Ws"])
    mem={f"{b}-bit":round(nW*b/8/1024,2) for b in [32,16,8,4,3,2]}  # KB
    R["exp"]["E5_latency_memory"]={"matmul":e5,"weight_mem_KB_by_bits":mem,"n_weights":nW}

    # E6: IO-aware attention roofline (analytical, real arithmetic)
    e6=[]; d=64; M=100*1024  # 100KB on-chip
    for N in [1024,4096,16384,65536]:
        flops=4*N*N*d
        bytes_std=2*(N*N + 3*N*d)            # fp16 read/write of NxN scores + QKV
        bytes_flash=2*(3*N*d) + 2*(N*N*d/ M) # tiled: QKV + recompute traffic ~ N^2 d / M
        e6.append(dict(N=N,d=d,flops=flops,
            bytes_standard=int(bytes_std),bytes_flash=int(bytes_flash),
            AI_standard=round(flops/bytes_std,2),AI_flash=round(flops/bytes_flash,2),
            traffic_reduction=round(bytes_std/bytes_flash,2)))
    R["exp"]["E6_attention_roofline"]={"d":d,"on_chip_bytes":M,"rows":e6}

    # E7: cross-dataset generality (per-channel weight quant + pruning)
    e7=[]
    for D in (digits,bc):
        def a(Ws): return round(acc(Ws,D["bs"],D["Xte"],D["yte"]),4)
        pc={b:a([q_sym(W,b,axis=0)[0] for W in D["Ws"]]) for b in [8,4,3,2]}
        def pr(p):
            Ws=[]
            for W in D["Ws"]:
                t=np.quantile(np.abs(W),p); Ws.append(np.where(np.abs(W)>=t,W,0.0))
            return a(Ws)
        # 2:4
        Ws24=[]
        for W in D["Ws"]:
            n_in,n_out=W.shape; M=W.copy()
            for j in range(n_out):
                col=M[:,j]
                for s0 in range(0,n_in-n_in%4,4):
                    blk=col[s0:s0+4]; blk[np.argsort(np.abs(blk))[:2]]=0.0
            Ws24.append(M)
        e7.append(dict(dataset=D["name"],baseline=round(D["acc0"],4),n_params=int(sum(w.size for w in D["Ws"])),
            W8=pc[8],W4=pc[4],W3=pc[3],W2=pc[2],prune50=pr(0.5),prune70=pr(0.7),sparse_2of4=a(Ws24)))
    R["exp"]["E7_cross_dataset"]={"rows":e7}

    with open("results.json","w") as f: json.dump(R,f,indent=1,default=float)
    print("OK datasets:",{D['name']:(round(D['acc0'],4),D['match']) for D in (digits,bc)})
    print("E1 rows",len(e1),"E2",len(e2),"E3",len(e3),"pareto",len(pareto))
    print("E4 matched:",R["exp"]["E4_mixed_precision"]["matched"])
    print("E5 sizes:",[r['size'] for r in e5])
if __name__=="__main__": main()
