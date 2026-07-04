"""
decompose_mmap.py  (fits in a 512MB container)
==============================================
Streams the volumes slice-by-slice via mmap so peak RAM stays a few MB.
Never holds a full 47MB array in memory; reads one z-slice (200x200) at a time.

    err_total = |sparse - gt|
    err_floor = |full   - gt|          (model/bias floor, 50-view)
    err_data  = relu(err_total - err_floor)

Accumulates per-region sums (lesion / background-shell / non-lesion / global)
across slices, then reports means + the lesion floor/data split.

Optionally writes the three error maps back to disk slice-by-slice (also mmap),
so even saving stays within the RAM cap. Set SAVE_MAPS=False to skip.
"""
import os, pickle
import numpy as np

FULL_PRED   = "/workspace/activeNAF/naf_cbct/logs/headneck_measure_005/eval/epoch_03000/image_pred.npy"
SPARSE_PRED = "/workspace/activeNAF/logs/headneck_varmin_005_12views/eval/views_012_epoch_03000/image_pred.npy"
GT          = "/workspace/activeNAF/naf_cbct/logs/headneck_measure_005/eval/epoch_03000/image_gt.npy"
PICKLE      = "/workspace/activeNAF/data/pickles/005.pickle"
DILATE_ITER = 3
SAVE_MAPS   = True

def mm(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"[{name}] not found: {path}")
    a = np.load(path, mmap_mode="r")   # header only in RAM
    print(f"[mmap] {name:12s} shape={a.shape} dtype={a.dtype}", flush=True)
    return a

def main():
    print("="*70, flush=True)
    full   = mm(FULL_PRED,   "full(50v)")
    sparse = mm(SPARSE_PRED, "sparse(12v)")
    gt     = mm(GT,          "gt")

    with open(PICKLE, "rb") as f:
        d = pickle.load(f)
    lesion_full = (np.asarray(d["lesion_mask"]) > 0.5); del d

    if len({tuple(full.shape), tuple(sparse.shape), tuple(gt.shape), tuple(lesion_full.shape)}) != 1:
        raise ValueError(f"SHAPE MISMATCH: full={full.shape} sparse={sparse.shape} "
                         f"gt={gt.shape} lesion={lesion_full.shape}")
    X, Y, Z = full.shape
    print(f"[ok] grid {full.shape}, lesion voxels={int(lesion_full.sum())}", flush=True)

    # background shell (computed once on the small bool volume; bool is 1 byte -> ~12MB, ok)
    try:
        from scipy.ndimage import binary_dilation
        outer = binary_dilation(lesion_full, iterations=DILATE_ITER)
        inner = binary_dilation(lesion_full, iterations=1)
        bg_full = outer & (~inner); del outer, inner
    except Exception as e:
        print(f"[warn] scipy dilation failed ({e}); bg=~lesion", flush=True)
        bg_full = ~lesion_full

    # streaming correlation accumulators (scalars)
    n = 0; sf=sg=ss=0.0; sff=sgg=sss=0.0; sfg=ssg=0.0
    # region error accumulators: [sum, count] for total/floor/data x les/bg/nonl/global
    acc = {k: [0.0, 0] for k in
           ["t_les","t_bg","t_non","t_all","f_les","f_bg","f_non","f_all","d_les","d_bg","d_non","d_all"]}

    # prepare output mmaps if saving
    if SAVE_MAPS:
        outdir = os.path.dirname(SPARSE_PRED)
        p_t = os.path.join(outdir, "err_total.npy")
        p_f = os.path.join(outdir, "err_floor.npy")
        p_d = os.path.join(outdir, "err_data.npy")
        o_t = np.lib.format.open_memmap(p_t, mode="w+", dtype=np.float32, shape=(X,Y,Z))
        o_f = np.lib.format.open_memmap(p_f, mode="w+", dtype=np.float32, shape=(X,Y,Z))
        o_d = np.lib.format.open_memmap(p_d, mode="w+", dtype=np.float32, shape=(X,Y,Z))

    # iterate over x-slices (each 200x310 ~ 0.25MB in float32)
    for x in range(X):
        fu = np.asarray(full[x],   dtype=np.float32)
        sp = np.asarray(sparse[x], dtype=np.float32)
        g  = np.asarray(gt[x],     dtype=np.float32)
        les = lesion_full[x]; bg = bg_full[x]; non = ~les

        # streaming corr
        fuf = fu.ravel(); spf = sp.ravel(); gf = g.ravel()
        n += fuf.size
        sf += fuf.sum(dtype=np.float64); sg += gf.sum(dtype=np.float64); ss += spf.sum(dtype=np.float64)
        sff += float(np.dot(fuf,fuf)); sgg += float(np.dot(gf,gf)); sss += float(np.dot(spf,spf))
        sfg += float(np.dot(fuf,gf));  ssg += float(np.dot(spf,gf))

        # errors for this slice
        e_floor = np.abs(fu - g)
        e_total = np.abs(sp - g)
        e_data  = np.clip(e_total - e_floor, 0.0, None)

        for tag, e in (("t", e_total), ("f", e_floor), ("d", e_data)):
            acc[f"{tag}_les"][0]+=float(e[les].sum()); acc[f"{tag}_les"][1]+=int(les.sum())
            acc[f"{tag}_bg"][0] +=float(e[bg].sum());  acc[f"{tag}_bg"][1] +=int(bg.sum())
            acc[f"{tag}_non"][0]+=float(e[non].sum()); acc[f"{tag}_non"][1]+=int(non.sum())
            acc[f"{tag}_all"][0]+=float(e.sum());      acc[f"{tag}_all"][1]+=e.size

        if SAVE_MAPS:
            o_t[x]=e_total; o_f[x]=e_floor; o_d[x]=e_data

    if SAVE_MAPS:
        o_t.flush(); o_f.flush(); o_d.flush()

    # correlations
    def corr(sx,sxx,sxy,sy,syy):
        mx,my=sx/n,sy/n
        cov=sxy/n-mx*my; vx=sxx/n-mx*mx; vy=syy/n-my*my
        dn=(vx*vy)**0.5; return cov/dn if dn>0 else float("nan")
    print("="*70, flush=True)
    print(f"[ok] corr(full, gt)   = {corr(sf,sff,sfg,sg,sgg):+.4f}", flush=True)
    print(f"[ok] corr(sparse, gt) = {corr(ss,sss,ssg,sg,sgg):+.4f}", flush=True)

    def mean(tag,reg): 
        s,c=acc[f"{tag}_{reg}"]; return s/c if c>0 else float("nan")
    print("="*70, flush=True)
    print("mean |error| by region:", flush=True)
    for tag,name in (("t","err_total"),("f","err_floor"),("d","err_data")):
        les,bg,non,al=mean(tag,"les"),mean(tag,"bg"),mean(tag,"non"),mean(tag,"all")
        print(f"  {name:10s} | lesion={les:.4e}  bg-shell={bg:.4e}  "
              f"non-lesion={non:.4e}  global={al:.4e}  lesion/nonlesion={les/(non+1e-12):.2f}x", flush=True)

    tot_les=mean("t","les"); flo_les=mean("f","les"); dat_les=mean("d","les")
    print("="*70, flush=True)
    if tot_les>0:
        ff=flo_les/tot_les; df=dat_les/tot_les
        print("Inside lesion, decomposition of the 12-view error:", flush=True)
        print(f"   model-limited (floor) : {ff*100:5.1f}%", flush=True)
        print(f"   data-limited  (data)  : {df*100:5.1f}%\n", flush=True)
        if ff>0.6:
            print(">> LESION ERROR IS BIAS-DOMINATED (model-limited).", flush=True)
            print("   Even with all 50 views the model cannot recover it.", flush=True)
            print("   => No variance/determinacy/swap map can flag it.", flush=True)
        elif df>0.6:
            print(">> LESION ERROR IS DATA-DOMINATED (missing views).", flush=True)
            print("   Adding views should recover it => swap has a real chance.", flush=True)
        else:
            print(">> MIXED: AUSE step needed to decide.", flush=True)
    if SAVE_MAPS:
        print("="*70, flush=True)
        print(f"saved err_total/err_floor/err_data to:\n  {os.path.dirname(SPARSE_PRED)}", flush=True)

if __name__ == "__main__":
    main()