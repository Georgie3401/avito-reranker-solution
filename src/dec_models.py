"""Refit the chosen trees or check test predictions directly against serialized weights."""
import argparse
import gc

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker
from sklearn.feature_extraction.text import CountVectorizer

from src.batch_rank import OUT as BATCH, METHODS, MODELS as BATCH_MODELS, attach, data_for, estimate
from src.browsing import OUT as PAGES
from src.checkpoint import WORK
from src.features import CACHE, KEYS
from src.finalist import MODEL_ROOT, final_score
from src.gpu import check_gpu
from src.listnet import SEEDS, groups
from src.models import train_data
from src.page_rank import MODELS as PAGE_MODELS, joined, term_predictions
from src.paths import WEIGHTS
from src.rank_objectives import FEATURES as LGB_INPUT, OUT as LGB_OUT, MODELS as LIGHT_MODELS, SEEDS as LGB_SEEDS
from src.dec_release import LIGHT
from src.rerank import augment
from src.selection import BASE, NEW, ROOT, checked, frame
from src.set_rank import encode, network, offset, predict, width_of
from src.token_adjust import MODELS as TOKEN_MODELS, labeled_terms, terms

TREES = (BASE,BASE+"_band",BASE+"_title")
NETS = {"pairnet":("onehot","piecewise"), "sets":NEW, "title_sets":("plain","residual")}


def refit(tags):
    for tag in tags:
        members = [f"{tag}-gpu-{seed}" for seed in (42,123)]
        train = None
        if not all((MODEL_ROOT/f"{member}.cbm").exists() for member in members):
            train = train_data()
        test = pd.read_parquet(CACHE/"test.parquet")
        for member in members:
            pred = final_score(member,train,test)
            if not np.isfinite(pred).all():
                raise ValueError(f"Bad predictions for {member}")
            print(member,"rows",len(pred))
        del test, train
        gc.collect()


def check_trees(tags):
    test = pd.read_parquet(CACHE/"test.parquet")
    for tag in tags:
        data = augment(test,"test",tag.split("_"))
        for seed in [42,123]:
            member = f"{tag}-gpu-{seed}"
            model = CatBoostRanker()
            model.load_model(str(MODEL_ROOT/f"{member}.cbm"))
            pred = model.predict(data[model.feature_names_],thread_count=4)
            cached = pd.read_parquet(WORK/"test_predictions"/f"{member}.parquet")
            np.testing.assert_array_equal(pred,checked(test,cached))
            print("verified tree",member)
        del data
        gc.collect()


def check_light():
    data = augment(pd.read_parquet(CACHE/"test.parquet"),"test",LGB_INPUT)
    expected = pd.read_parquet(LGB_OUT/"test.parquet")
    for method in LIGHT:
        votes = []
        for seed in LGB_SEEDS:
            model = lgb.Booster(model_file=str(LIGHT_MODELS/f"{method}_{seed}.model"))
            votes.append(model.predict(data[model.feature_name()],num_threads=6))
        np.testing.assert_array_equal(np.mean(votes,axis=0),checked(data,expected,method))
        print("verified LightGBM",method)


def check_net(folder,modes):
    original = folder=="pairnet"
    names = ["lexical","market","qwen","bge"] if original else ["lexical","market","qwen8","bge","band"]
    if folder in ("title_sets","compact_sets"):
        names.append("title")
    data = augment(pd.read_parquet(CACHE/"test.parquet"),"test",names)
    idx = torch.from_numpy(groups(data.search_id)).cuda()
    init = torch.zeros(len(data),device="cuda") if original else torch.from_numpy(offset(data)).cuda()
    weight_dir = WEIGHTS/"neural_pairnet" if original else WEIGHTS/folder
    with np.load(weight_dir/"transform.npz") as params:
        state = dict(params)
    matrix = torch.from_numpy(encode(data,state)).cuda().contiguous()
    keys = data[KEYS].copy()
    del data
    for mode in modes:
        w = width_of(mode,state)
        preds = []
        for seed in SEEDS:
            wt = torch.load(weight_dir/f"{mode}-{seed}.pt",map_location="cpu",weights_only=True)
            if (wt["name"],wt["width"],wt["seed"])!=(mode,w,seed):
                raise ValueError("Invalid network parameters")
            net = network(mode,w)
            net.load_state_dict(wt["state"],strict=True)
            preds.append(predict(net.cuda(),matrix[:,:w],init,idx,mode))
        path = WORK/mode/"test.parquet" if original else ROOT/folder/f"{mode}_test.parquet"
        np.testing.assert_array_equal(np.mean(preds,axis=0), checked(keys,pd.read_parquet(path)))
        print("verified network",folder,mode,len(preds))


def check_context():
    keys = frame("test")
    data = attach(keys,data_for(range(8,13)))
    pred = estimate(data,METHODS,BATCH_MODELS)
    ref = pd.read_parquet(BATCH/"final"/"delta_0.parquet")
    for col in pred:
        np.testing.assert_array_equal(pred[col].to_numpy(),checked(keys,ref,col))
        print("verified repeat",col)
    del data, pred, ref
    gc.collect()
    pages,_ = joined(range(8,13),1,0,True)
    result = term_predictions(pages,PAGE_MODELS)
    ref = pd.read_parquet(PAGES/"correction_test.parquet")
    for col in ["terms1","terms3"]:
        np.testing.assert_array_equal(result[col].to_numpy(),checked(keys,ref,col))
        print("verified page",col)


def check_tokens():
    keys = frame("test")
    pairs = pd.read_parquet(WORK/"pairs.parquet").set_index("pair").fillna("")
    with np.load(TOKEN_MODELS/"weights_80.npz") as state:
        vocabulary = {k:i for i,k in enumerate(state["terms"].astype(str))}
        vocab = CountVectorizer(analyzer=labeled_terms,binary=True,dtype=np.float64,
                                vocabulary=vocabulary)
        x = terms(keys,vocab,pairs,"test")
        adjustment = x@state["coef"]/.6
    old = pd.read_parquet(ROOT/"tokens"/"test_80.parquet")
    np.testing.assert_allclose(adjustment,checked(keys,old,"delta"),rtol=0,atol=1.e-14)
    print("verified token adjustment")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step",choices=["refit","trees","light","networks","context","tokens"])
    p.add_argument("--tags",nargs="+",choices=TREES,default=TREES)
    p.add_argument("--families",nargs="+",choices=list(NETS),default=list(NETS))
    args = p.parse_args()
    if args.step=="refit":
        refit(args.tags)
    elif args.step=="trees":
        check_trees(args.tags)
    elif args.step=="light":
        check_light()
    elif args.step=="networks":
        check_gpu()
        for family in args.families:
            check_net(family,NETS[family])
            gc.collect()
    elif args.step=="context":
        check_context()
    else:
        check_tokens()
