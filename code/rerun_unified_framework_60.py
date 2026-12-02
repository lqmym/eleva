#!/usr/bin/env python3
"""Independent rerun of the declared framework on the original 60 test cases.

Uses the physical simulator, archived case specifications and training-fold IDs,
not any previous experiment driver. No new traffic, layout selection, test-set
tuning, legacy outcome substitution, or hash/smoke-test suite is performed.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/queue"
sys.path.insert(0, str(ROOT/"vendor"))

import joblib
import lightgbm
from lightgbm import LGBMRanker
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

import simulate_integrated_elevator_benchmark as sim

sim.FLOOR_LEVELS = tuple(range(1,13))
SEED, CASE_SEED = 20261104, 20261023
TERMS = ["move_cost", "social_cost", "context_cost"]
QFEATURES = ["current_floor", "target_floor", "door_distance_m", "visible_queue_count",
             "elevator_floor", "elevator_direction"]
PFEATURES = ["access_path_length_grid", "max_access_path_length_grid",
             "nearest_person_distance_grid", "passenger_count", "nearest_corner_distance_grid",
             "max_corner_distance_grid", "lateral_distance_to_centerline_grid"]
LEARNERS = ["ridge", "random_forest", "hist_gradient_boosting", "mlp", "pairwise_ltr", "lambdamart"]
LABELS = {"ours":"Ours", "ridge":"Ridge", "random_forest":"RF", "hist_gradient_boosting":"GBDT",
          "mlp":"MLP", "pairwise_ltr":"Linear LTR", "lambdamart":"LambdaMART",
          "minimax":"Minimax", "nearest_car":"Nearest car", "random_50":"Random",
          "oracle":"Oracle", "equal_weights":"Equal weights", "legacy_path_refit":"Via-button control"}
for i in range(1,4):
    LABELS[f"without_t{i}"]=f"w/o T{i} (delete)"
    LABELS[f"retuned_without_t{i}"]=f"w/o T{i} (retuned)"
    LABELS[f"free_without_t{i}"]=f"w/o T{i} (free)"
    LABELS[f"t{i}_only"]=f"T{i} only"


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
        default=lambda value:value.item() if isinstance(value,np.generic) else str(value)),encoding="utf-8")


def stable_seed(*parts):
    # Seed derivation reproduces the original case generator; not a hash audit.
    return int.from_bytes(hashlib.sha256(":".join(map(str,parts)).encode()).digest()[:8],"little")%(2**63-1)


def balanced(values, count, rng):
    result=[]
    while len(result)<count:
        cycle=list(values)
        rng.shuffle(cycle)
        result.extend(cycle)
    return result[:count]


def weight_grid(missing=None, free=False):
    if missing is None:
        return np.asarray([(i/20,j/20,(20-i-j)/20) for i in range(2,17)
            for j in range(2,19-i) if 20-i-j>=2])
    active=[i for i in range(3) if i!=missing]
    result=[]
    for i in range(0 if free else 2,21 if free else 19):
        w=np.zeros(3);w[active]=[i/20,1-i/20];result.append(w)
    return np.asarray(result)


def station_frame():
    """Recompute terms from the visible map, never the old path-cost column."""
    source=ROOT/"data/station/source_terms.csv"
    frame=pd.read_csv(source)
    # Freeze the entry-path definition used by this archived rerun. The live
    # simulator now defaults to the subsequently adopted button Euclidean cost.
    config=sim.SimulationConfig(station_access_mode="entry_shortest_path")
    records,coverage=[],[]
    for sid,group in frame.groupby("scenario_id",sort=False):
        rows,cols=int(group.rows.iloc[0]),int(group.cols.iloc[0])
        occupied=set(ast.literal_eval(group.occupied_pos.iloc[0]))
        measured=sim.station_candidate_terms(rows,cols,occupied,config,group.option_pos.astype(int))
        by_candidate={int(row["candidate"]):row for row in measured}
        corners=[(0,0),(0,cols-1),(rows-1,0),(rows-1,cols-1)]
        corner_distance=lambda r,c:min(math.hypot(r-a,c-b) for a,b in corners)
        corner_max=max(corner_distance(r,c) for r in range(rows) for c in range(cols))
        retained=group[group.option_pos.isin(by_candidate)]
        total=float(retained.survey_share.sum())
        if not by_candidate or total<=0:raise ValueError(f"No evaluable reachable questionnaire choices: {sid}")
        old_best=set(group.loc[np.isclose(group.survey_share,group.survey_share.max()),"option_pos"])
        coverage.append(dict(scenario_id=sid,geometry_group=int(group.geometry_group.iloc[0]),grid_size=f"{rows}x{cols}",
            original_candidates=len(group),reachable_candidates=len(retained),retained_vote_share=total,
            original_optimum_reachable=bool(old_best & set(by_candidate))))
        for _,original in retained.iterrows():
            c=int(original.option_pos);term=by_candidate[c];r,col=sim.position_to_cell(c,cols)
            row=original.to_dict()
            row.update({key:term[key] for key in TERMS})
            row.update(move_utility=1-term["move_cost"],occupancy_utility=1-term["social_cost"],
                context_utility=1-term["context_cost"],centrality_mismatch=term["context_disadvantage"],
                flow_conflict_indicator=term["flow_conflict"],path_length_from_door=term["path_distance"])
            row.update(access_path_length_grid=term["path_distance"],max_access_path_length_grid=term["maximum_path_distance"],
                nearest_person_distance_grid=term["nearest_person_distance"] if occupied else 0.,
                passenger_count=len(occupied),nearest_corner_distance_grid=corner_distance(r,col),
                max_corner_distance_grid=corner_max,lateral_distance_to_centerline_grid=abs(col-(cols-1)/2),
                survey_share=float(original.survey_share)/total,original_survey_share=float(original.survey_share),
                original_questionnaire_optimum=int(c in old_best),legacy_path=float(original.path_length_from_door))
            records.append(row)
    result=pd.DataFrame(records)
    result["legacy_move_cost"]=result.legacy_path/result.groupby("scenario_id").legacy_path.transform("max")
    pd.DataFrame(coverage).to_csv(OUTPUT/"station_feasibility_coverage.csv",index=False)
    result.to_csv(OUTPUT/"station_recomputed_terms.csv",index=False)
    return result


def station_metrics(frame,scores):
    """Deterministic ranking: score, accessibility, fixed candidate order."""
    result=[]
    for _,group in frame.assign(_score=np.asarray(scores)).groupby("scenario_id",sort=False):
        rel=group.survey_share.to_numpy(float)
        order=np.lexsort((group.option_pos.to_numpy(int),np.round(group.move_cost.to_numpy(float),10),
                         np.round(-group._score.to_numpy(float),10)))
        cutoff=min(3,len(group));discount=1/np.log2(np.arange(2,cutoff+2))
        ideal=(np.sort(rel)[::-1][:cutoff]*discount).sum()
        choice=order[0];ranks=np.empty(len(group),int);ranks[order]=np.arange(len(group))
        total=correct=0.
        for i in range(len(group)):
            for j in range(i+1,len(group)):
                gap=rel[i]-rel[j]
                if abs(gap)<=1e-12:continue
                total+=abs(gap);correct+=abs(gap)*int((ranks[i]<ranks[j])==(gap>0))
        result.append(dict(scenario_id=group.scenario_id.iloc[0],geometry_group=int(group.geometry_group.iloc[0]),
            grid_size=group.grid_size.iloc[0],candidate_count=len(group),ndcg_at_3=float((rel[order[:cutoff]]*discount).sum()/ideal),
            top1_accuracy=float(abs(rel[choice]-rel.max())<=1e-12),choice_regret=float(rel.max()-rel[choice]),
            weighted_pairwise_accuracy=correct/total if total else 1.,
            original_top1_accuracy=float(group.original_questionnaire_optimum.iloc[choice])))
    return pd.DataFrame(result)


def station_search(frame,candidates):
    best=None
    for w in candidates:
        scores=-frame[TERMS].to_numpy(float)@w
        metrics=station_metrics(frame,scores)
        key=(-metrics.ndcg_at_3.mean(),metrics.choice_regret.mean(),-metrics.weighted_pairwise_accuracy.mean(),
             float(((w-1/3)**2).sum()),tuple(w))
        if best is None or key<best[0]:best=(key,w)
    return best[1]


def recreate_cases(station_weights):
    tasks=[]
    for split_index,split,count in [(0,"training_pool",150),(2,"test",60)]:
        rng=np.random.default_rng(stable_seed(CASE_SEED,"design",split,3))
        origins=balanced(list(range(2,12)),count,rng)
        middle=iter(balanced([-1,1],sum(o not in (2,11) for o in origins),rng))
        directions=[1 if o==2 else -1 if o==11 else next(middle) for o in origins]
        loads=balanced(["low","low","medium","medium","high"],count,rng)
        traffic=balanced(["balanced","balanced","up_peak","down_peak"],count,rng)
        compatibility=balanced(list(range(8)),count,rng);moving=balanced(list(range(1,8)),count,rng)
        for case in range(count):
            matched=split_index*10000+3000+case
            base=replace(sim.SimulationConfig(),elevator_count=3,robot_origin_floor=int(origins[case]),
                         station_formula_weights=tuple(station_weights),station_access_mode="entry_shortest_path")
            design=sim.ScenarioDesign(loads[case],directions[case],traffic[case],compatibility[case],moving[case])
            seed=stable_seed(CASE_SEED,"new-physical-case",split,3,case)
            original=sim.generate_scenario(300000+matched,seed,base,design)
            config=replace(base,door_center_spacing=3.0226)
            scene=replace(original,scenario_id=4500000+matched,robot_start_x=config.robot_observation_x,
                robots=tuple(replace(robot,start_x=config.robot_observation_x) for robot in original.robots))
            tasks.append((scene,config,split,matched))
    return tasks


def physics_job(task):
    scene,config,split,matched=task
    path=OUTPUT/"physical_cases"/f"scene_{scene.scenario_id}.csv"
    if path.exists():return scene.scenario_id
    candidates=sim.candidate_features(scene,config)
    records=[]
    for candidate in candidates:
        outcome,_=sim.run_given_choice(scene,candidate.elevator_id,candidate,config,include_future=True)
        records.append(dict(scenario_id=scene.scenario_id,scenario_seed=scene.seed,matched_case=matched,split=split,
            load_level=scene.load_level,traffic_regime=scene.traffic_regime,robot_direction=scene.robot_direction,
            candidate_elevator=candidate.elevator_id,current_floor=scene.robot_origin,target_floor=scene.robot_destination,
            door_distance_m=candidate.door_distance,visible_queue_count=candidate.queue_length,
            elevator_floor=candidate.initial_car_floor,elevator_direction=candidate.initial_car_direction,
            move_cost=candidate.move_cost,social_cost=candidate.social_cost,context_cost=candidate.future_cost,
            realized_total_trip_time=outcome["total_trip_time"],realized_social_exposure=outcome["social_exposure_until_boarding"],
            completed=outcome["completed"],station_reachable=outcome.get("station_reachable",0),
            **{key:outcome[key] for key in ["station_position","station_move_cost","station_social_cost",
                "station_future_cost","station_total_cost","cabin_human_occupancy"]}))
    pd.DataFrame(records).to_csv(path,index=False)
    return scene.scenario_id


def physical_bank(workers,station_weights):
    tasks=recreate_cases(station_weights)
    original=pd.read_csv(ROOT/"data/queue/counterfactual_bank.csv")
    original=original[original.profile.eq("M3")&original.elevator_count.eq(3)&original.split.isin(["training_pool","test"])]
    old=original.drop_duplicates("scenario_id").set_index("scenario_id")
    # Verify exact case membership and task/seed readings, not just marginal mix.
    assert {task[0].scenario_id for task in tasks}==set(old.index)
    for scene,_,_,_ in tasks:
        row=old.loc[scene.scenario_id]
        assert int(row.scenario_seed)==scene.seed
        assert int(row.origin_floor)==scene.robot_origin and int(row.destination_floor)==scene.robot_destination
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(physics_job,task) for task in tasks]
        for i,future in enumerate(as_completed(jobs),1):
            future.result()
            if i%10==0:print(f"Physical replay {i}/{len(tasks)} (three counterfactual doors per case)",flush=True)
    bank=pd.concat([pd.read_csv(OUTPUT/"physical_cases"/f"scene_{task[0].scenario_id}.csv") for task in tasks],ignore_index=True)
    bank=bank.sort_values(["scenario_id","candidate_elevator"]).reset_index(drop=True)
    bank.to_csv(OUTPUT/"queue_counterfactual_bank.csv",index=False)
    pairs=bank.merge(original,on=["scenario_id","candidate_elevator"],suffixes=("_new","_old"),validate="one_to_one")
    comparison=[]
    for key in ["realized_total_trip_time","realized_social_exposure"]:
        difference=pairs[f"{key}_new"]-pairs[f"{key}_old"]
        comparison.append(dict(metric=key,max_absolute_change=float(difference.abs().max()),changed_candidates=int((difference.abs()>1e-9).sum())))
    pd.DataFrame(comparison).to_csv(OUTPUT/"physical_replay_comparison.csv",index=False)
    return bank


def estimator_grid():
    return {
        "ridge":[dict(alpha=a) for a in [.01,.1,1.,10.,100.]],
        "random_forest":[dict(max_depth=d,min_samples_leaf=l) for d in [4,8,None] for l in [3,8]],
        "hist_gradient_boosting":[dict(learning_rate=r,max_leaf_nodes=l,l2_regularization=a)
            for r in [.03,.08] for l in [7,15] for a in [0.,1.]],
        "mlp":[dict(hidden_layer_sizes=l,alpha=a) for l in [(16,),(32,16)] for a in [.001,.01]],
        "pairwise_ltr":[dict(C=c) for c in [.01,.1,1.,10.]],
        "lambdamart":[dict(num_leaves=3,min_child_samples=5),dict(num_leaves=7,min_child_samples=5),
                      dict(num_leaves=7,min_child_samples=10)],
    }


def pairwise_data(frame,features,target,higher):
    x,y=[],[]
    for _,group in frame.groupby("scenario_id",sort=False):
        values=group[features].to_numpy(float);labels=group[target].to_numpy(float)
        for i in range(len(group)):
            for j in range(i+1,len(group)):
                gap=labels[i]-labels[j]
                if abs(gap)<=1e-12:continue
                better=int(gap>0 if higher else gap<0)
                x.extend([values[i]-values[j],values[j]-values[i]])
                y.extend([better,1-better])
    return np.asarray(x),np.asarray(y)


def fit_model(method,frame,features,target,params,seed,scene):
    seed=int(seed%(2**32-1));p=params or {}
    if method=="lambdamart":
        ordered=frame.sort_values("scenario_id").copy()
        ordered["grade"]=ordered.groupby("scenario_id")[target].transform(
            lambda values:rankdata(-values if scene=="queue" else values,method="dense")-1).astype(int)
        highest=max(1,int(ordered.grade.max()))
        model=LGBMRanker(objective="lambdarank",n_estimators=100,learning_rate=.05,reg_lambda=1.,
            label_gain=list(range(highest+1)),n_jobs=1,verbosity=-1,random_state=seed,**p)
        model.fit(ordered[features],ordered.grade,group=ordered.groupby("scenario_id",sort=False).size().to_numpy())
        return model
    if method=="ridge":
        model=Pipeline([("scale",StandardScaler()),("model",Ridge(alpha=p.get("alpha",.01)))])
    elif method=="random_forest":
        model=RandomForestRegressor(n_estimators=300 if scene=="queue" else 400,
            max_depth=p.get("max_depth",5),min_samples_leaf=p.get("min_samples_leaf",3),
            max_features=.8,random_state=seed,n_jobs=1)
    elif method=="hist_gradient_boosting":
        model=HistGradientBoostingRegressor(max_iter=300,random_state=seed,
            learning_rate=p.get("learning_rate",.03),max_leaf_nodes=p.get("max_leaf_nodes",15),
            l2_regularization=p.get("l2_regularization",0.))
    elif method=="mlp":
        regressor=Pipeline([("scale",StandardScaler()),("model",MLPRegressor(
            hidden_layer_sizes=p.get("hidden_layer_sizes",(32,16)),alpha=p.get("alpha",.01),
            learning_rate_init=.003,max_iter=2000,early_stopping=True,validation_fraction=.15,
            n_iter_no_change=50,random_state=seed))])
        model=TransformedTargetRegressor(regressor=regressor,transformer=StandardScaler())
    elif method=="pairwise_ltr":
        model=Pipeline([("scale",StandardScaler()),("model",LogisticRegression(
            C=p.get("C",10.),max_iter=3000,solver="lbfgs",random_state=seed))])
    else:raise ValueError(method)
    if method=="pairwise_ltr":x,y=pairwise_data(frame,features,target,scene=="station")
    else:x,y=frame[features].to_numpy(float),frame[target].to_numpy(float)
    with warnings.catch_warnings(),threadpool_limits(limits=1):
        warnings.simplefilter("ignore",ConvergenceWarning)
        model.fit(x,y)
    assert model.n_features_in_==len(features)
    return model


def prediction(model,method,frame,features,scene):
    if method=="lambdamart":return model.predict(frame[features])
    if method=="pairwise_ltr":return model.decision_function(frame[features].to_numpy(float))
    values=model.predict(frame[features].to_numpy(float))
    return -values if scene=="queue" else values


def select_queue(frame,scores):
    scores=np.round(np.asarray(scores).reshape(-1,3),10)
    movement=np.round(frame.move_cost.to_numpy(float).reshape(-1,3),10)
    ids=frame.candidate_elevator.to_numpy(int).reshape(-1,3)
    best=scores==scores.max(axis=1,keepdims=True)
    access=np.where(best,movement,np.inf)
    best &= access==access.min(axis=1,keepdims=True)
    choices=np.where(best,ids,999).argmin(axis=1)
    return frame.iloc[np.arange(len(choices))*3+choices].copy()


def queue_search(frame,candidates):
    terms=frame[TERMS].to_numpy(float).reshape(-1,3,3)
    scores=np.round(np.einsum("nck,wk->nwc",terms,candidates),10)
    tied=scores==scores.min(axis=2,keepdims=True)
    movement=np.round(terms[:,None,:,0],10)
    access=np.where(tied,movement,np.inf)
    tied &= access==access.min(axis=2,keepdims=True)
    chosen=np.where(tied,np.arange(3)[None,None,:],999).argmin(axis=2)
    indices=np.arange(len(terms))[:,None]
    time=frame.realized_total_trip_time.to_numpy(float).reshape(-1,3)[indices,chosen].mean(axis=0)
    exposure=frame.realized_social_exposure.to_numpy(float).reshape(-1,3)[indices,chosen].mean(axis=0)
    best=min(range(len(candidates)),key=lambda i:(round(time[i],10),round(exposure[i],10),
        ((candidates[i]-1/3)**2).sum(),tuple(candidates[i])))
    return candidates[best]


def all_formula_weights(train,scene):
    search=queue_search if scene=="queue" else station_search
    weights={"ours":search(train,weight_grid()),"equal_weights":np.ones(3)/3}
    for i in range(3):
        w=weights["ours"].copy();w[i]=0;weights[f"without_t{i+1}"]=w/w.sum()
        weights[f"retuned_without_t{i+1}"]=search(train,weight_grid(i))
        weights[f"free_without_t{i+1}"]=search(train,weight_grid(i,True))
        weights[f"t{i+1}_only"]=np.eye(3)[i]
    return weights


def queue_job(repeat):
    path=OUTPUT/"queue_models"/f"repeat_{repeat:02d}.joblib"
    if path.exists():return repeat
    bank=pd.read_csv(OUTPUT/"queue_counterfactual_bank.csv")
    archived=json.loads((ROOT/"data/splits/queue/training"/f"repeat_{repeat:02d}.json").read_text())
    training_cases=archived["training_matched_cases"]
    train=bank[bank.split.eq("training_pool")&bank.matched_case.isin(training_cases)].copy().reset_index(drop=True)
    assert train.scenario_id.nunique()==120 and not train.split.eq("test").any()
    weights=all_formula_weights(train,"queue")
    models={}
    old_keys={"ridge":"ridge_observable","random_forest":"rf_observable",
        "hist_gradient_boosting":"gradient_boosting_observable","mlp":"mlp_observable","pairwise_ltr":"pairwise_ltr_observable"}
    for method in LEARNERS[:-1]:
        seed=stable_seed(CASE_SEED,"model",repeat,old_keys[method])
        models[method]=fit_model(method,train,QFEATURES,"realized_total_trip_time",{},seed,"queue")
    meta=train.drop_duplicates("scenario_id")
    folds=list(StratifiedKFold(3,shuffle=True,random_state=SEED+repeat).split(meta,meta.load_level+"_"+meta.robot_direction.astype(str)))
    trials=[]
    for index,params in enumerate(estimator_grid()["lambdamart"]):
        evaluations=[]
        for inner,(tr,va) in enumerate(folds):
            fit=train[train.scenario_id.isin(meta.iloc[tr].scenario_id)]
            val=train[train.scenario_id.isin(meta.iloc[va].scenario_id)].reset_index(drop=True)
            model=fit_model("lambdamart",fit,QFEATURES,"realized_total_trip_time",params,SEED+repeat*100+inner,"queue")
            evaluations.append(select_queue(val,prediction(model,"lambdamart",val,QFEATURES,"queue")))
        result=pd.concat(evaluations)
        trials.append(dict(index=index,params=params,time=float(result.realized_total_trip_time.mean()),exposure=float(result.realized_social_exposure.mean())))
    best=min(trials,key=lambda row:(row["time"],row["exposure"],row["index"]))
    models["lambdamart"]=fit_model("lambdamart",train,QFEATURES,"realized_total_trip_time",best["params"],SEED+repeat*100+50,"queue")
    joblib.dump(dict(models=models,features=QFEATURES,weights=weights,training_matched_cases=training_cases),path,compress=3)
    dump(path.with_suffix(".json"),dict(training_matched_cases=training_cases,weights={k:v.tolist() for k,v in weights.items()},
        lambdamart_selection=best,lambdamart_trials=trials,eta=1.,grid_step=.05))
    return repeat


def station_group_splits(frame,folds,seed):
    meta=frame[["geometry_group","grid_size"]].drop_duplicates().sort_values("geometry_group")
    for tr,va in StratifiedKFold(folds,shuffle=True,random_state=seed).split(meta,meta.grid_size):
        yield meta.iloc[tr].geometry_group.to_numpy(),meta.iloc[va].geometry_group.to_numpy()


def station_job(task):
    repeat,fold=task
    path=OUTPUT/"station_folds"/f"repeat_{repeat:02d}_fold_{fold}.csv"
    if path.exists():return task
    frame=pd.read_csv(OUTPUT/"station_recomputed_terms.csv")
    archived=json.loads((ROOT/"data/splits/station"/f"repeat_{repeat:02d}_fold_{fold}.json").read_text())
    train=frame[frame.geometry_group.isin(archived["train_groups"])].copy()
    test=frame[frame.geometry_group.isin(archived["test_groups"])].copy()
    assert set(train.geometry_group).isdisjoint(test.geometry_group)
    weights=all_formula_weights(train,"station")
    results,models,selections=[],{},[]
    def add(method,scores):
        metrics=station_metrics(test,scores);metrics["method_key"]=method;results.append(metrics)
    for method,w in weights.items():add(method,-test[TERMS].to_numpy(float)@w)
    legacy_train=train.copy();legacy_train["move_cost"]=legacy_train.legacy_move_cost
    legacy_weight=station_search(legacy_train,weight_grid())
    legacy_test=test.copy();legacy_test["move_cost"]=legacy_test.legacy_move_cost
    metrics=station_metrics(legacy_test,-legacy_test[TERMS].to_numpy(float)@legacy_weight)
    metrics["method_key"]="legacy_path_refit";results.append(metrics)
    # Uniform random ranking retains its analytical expectation, not ID ties.
    random=[]
    for _,group in test.groupby("scenario_id",sort=False):
        rel=group.survey_share.to_numpy(float);n=len(group);cutoff=min(3,n);discount=1/np.log2(np.arange(2,cutoff+2))
        row=station_metrics(group,np.zeros(n)).iloc[0].to_dict()
        row.update(ndcg_at_3=float(rel.mean()*discount.sum()/(np.sort(rel)[::-1][:cutoff]*discount).sum()),
            top1_accuracy=float(np.isclose(rel,rel.max()).mean()),choice_regret=float(rel.max()-rel.mean()),
            weighted_pairwise_accuracy=.5 if n>1 else 1.,original_top1_accuracy=float(group.original_questionnaire_optimum.mean()))
        random.append(row)
    metrics=pd.DataFrame(random);metrics["method_key"]="random_50";results.append(metrics)
    seed=20261021+repeat*1000+fold*100
    inner_folds=list(station_group_splits(train,3,seed+1))
    for method in LEARNERS:
        trials=[]
        for index,params in enumerate(estimator_grid()[method]):
            evaluations=[]
            for inner,(tr,va) in enumerate(inner_folds):
                fit=train[train.geometry_group.isin(tr)]
                val=train[train.geometry_group.isin(va)]
                model=fit_model(method,fit,PFEATURES,"survey_share",params,seed+10+inner,"station")
                evaluations.append(station_metrics(val,prediction(model,method,val,PFEATURES,"station")))
            result=pd.concat(evaluations)
            trials.append(dict(index=index,params=params,ndcg=float(result.ndcg_at_3.mean()),regret=float(result.choice_regret.mean())))
        best=min(trials,key=lambda row:(-row["ndcg"],row["regret"],row["index"]))
        model=fit_model(method,train,PFEATURES,"survey_share",best["params"],seed+50,"station")
        models[method]=model;selections.append(dict(method=method,selected=best,trials=trials))
        add(method,prediction(model,method,test,PFEATURES,"station"))
    result=pd.concat(results,ignore_index=True);result["repeat"],result["outer_fold"]=repeat,fold
    result.to_csv(path,index=False)
    joblib.dump(dict(models=models,features=PFEATURES,weights=weights),path.with_suffix(".joblib"),compress=3)
    dump(path.with_suffix(".json"),dict(train_groups=archived["train_groups"],test_groups=archived["test_groups"],
        weights={key:value.tolist() for key,value in weights.items()},legacy_path_control_weight=legacy_weight.tolist(),selection=selections))
    return task


def queue_evaluation():
    bank=pd.read_csv(OUTPUT/"queue_counterfactual_bank.csv")
    test=bank[bank.split.eq("test")].copy().reset_index(drop=True)
    records=[]
    for repeat in range(10):
        bundle=joblib.load(OUTPUT/"queue_models"/f"repeat_{repeat:02d}.joblib")
        scores={key:-test[TERMS].to_numpy(float)@w for key,w in bundle["weights"].items()}
        scores.update(minimax=-test[TERMS].max(axis=1).to_numpy(),
            nearest_car=-abs(test.elevator_floor-test.current_floor).to_numpy(),oracle=-test.realized_total_trip_time.to_numpy())
        scores.update({key:prediction(model,key,test,QFEATURES,"queue") for key,model in bundle["models"].items()})
        def rows(method,chosen):
            out=chosen[["scenario_id","matched_case","candidate_elevator","load_level","traffic_regime","robot_direction",
                "station_reachable","station_position","completed"]].copy()
            out["trip_time"]=chosen.realized_total_trip_time.to_numpy();out["social_exposure"]=chosen.realized_social_exposure.to_numpy()
            out["method_key"],out["repeat"]=method,repeat;records.append(out)
        for method,values in scores.items():rows(method,select_queue(test,values))
        random=[]
        for _,group in test.groupby("scenario_id",sort=False):
            case=int(group.matched_case.iloc[0])
            picks=[int(np.random.default_rng(stable_seed(CASE_SEED,"random",repeat,case,k)).integers(0,3)) for k in range(50)]
            row=group.iloc[0].copy()
            for metric in ["realized_total_trip_time","realized_social_exposure","station_reachable","completed"]:
                row[metric]=group.iloc[picks][metric].mean()
            row["candidate_elevator"]=-1;row["station_position"]=-1
            random.append(row)
        rows("random_50",pd.DataFrame(random))
    result=pd.concat(records,ignore_index=True);result.to_csv(OUTPUT/"queue_outcomes.csv",index=False)
    test[["scenario_id","candidate_elevator",*QFEATURES]].to_csv(OUTPUT/"queue_model_inputs.csv",index=False)
    return result


def summarize(rows,metrics,cluster):
    grouped=rows.groupby(["method_key",cluster])[metrics].mean()
    ours=grouped.loc["ours"].sort_index();rng=np.random.default_rng(SEED)
    draws=rng.integers(0,len(ours),size=(20000,len(ours)))
    summary,pairs=[],[]
    for method in rows.method_key.unique():
        local=grouped.loc[method].reindex(ours.index)
        for metric in metrics:
            values=local[metric].to_numpy(float);low,high=np.quantile(values[draws].mean(axis=1),[.025,.975])
            summary.append(dict(method_key=method,method=LABELS.get(method,method),metric=metric,
                mean=float(values.mean()),ci_low=low,ci_high=high,independent_clusters=len(values)))
            if method=="ours":continue
            difference=ours[metric].to_numpy(float)-values
            low,high=np.quantile(difference[draws].mean(axis=1),[.025,.975])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                p=1. if np.allclose(difference,0) else float(wilcoxon(difference,method="approx").pvalue)
            pairs.append(dict(method_key=method,metric=metric,ours_minus_comparator=float(difference.mean()),
                ci_low=low,ci_high=high,wilcoxon_p=p))
    paired=pd.DataFrame(pairs)
    paired["holm_p"]=paired.groupby("metric").wilcoxon_p.transform(lambda x:multipletests(x.to_numpy(),method="holm")[1])
    return pd.DataFrame(summary),paired


def evaluate_experiments(workers,frame):
    dump(OUTPUT/"protocol.json",dict(queue_test_cases=60,queue_training_pool=150,queue_training_per_repeat=120,
        queue_repeats=10,queue_pitch_m=3.0226,queue_car_count=3,queue_features=QFEATURES,station_features=PFEATURES,
        station_layouts=38,station_scenes=76,station_original_candidates=378,station_reachable_candidates=len(frame),
        station_outer_repeats=10,station_outer_folds=5,station_inner_folds=3,
        eta_Q=1,eta_P=1,weight_grid_step=.05,retained_weight_minimum=.1,
        tie_rule="score rounded to 10 decimals, accessibility, fixed ascending candidate ID",
        test_cases_already_inspected=True,additional_120_cases_not_used=True,old_results_preserved=True,
        refit_all_models=True,replay_physical_initial_states=True,shortest_path_four_neighbour=True,
        questionnaire_nonreachable_choices_removed=True,old_path_control_same_reachable_candidates=True))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(queue_job,r):f"queue {r+1}/10" for r in range(10)}
        jobs.update({pool.submit(station_job,(r,f)):f"station {r+1}/10 fold {f+1}/5" for r in range(10) for f in range(5)})
        for index,future in enumerate(as_completed(jobs),1):
            future.result();print(f"Fits {index}/{len(jobs)}: {jobs[future]}",flush=True)
    queue=queue_evaluation()
    station=pd.concat([pd.read_csv(path) for path in sorted((OUTPUT/"station_folds").glob("*.csv"))],ignore_index=True)
    station.to_csv(OUTPUT/"station_out_of_fold_metrics.csv",index=False)
    frame[["scenario_id","option_pos","geometry_group",*PFEATURES]].to_csv(OUTPUT/"station_model_inputs.csv",index=False)
    summaries={}
    for name,rows,metrics,cluster in [
        ("queue",queue,["trip_time","social_exposure","completed","station_reachable"],"matched_case"),
        ("station",station,["ndcg_at_3","top1_accuracy","choice_regret","weighted_pairwise_accuracy","original_top1_accuracy"],"geometry_group"),
        ("station_nontrivial",station[station.candidate_count.gt(1)],["ndcg_at_3","top1_accuracy"],"geometry_group")]:
        summary,paired=summarize(rows,metrics,cluster)
        summary.to_csv(OUTPUT/f"{name}_summary.csv",index=False);paired.to_csv(OUTPUT/f"{name}_paired.csv",index=False)
        summaries[name]=summary
    write_outputs(summaries,queue,station)


def plot_summary(summary,paired,methods,metrics,name):
    plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,
        "pdf.fonttype":42,"font.family":"DejaVu Sans"})
    fig,axes=plt.subplots(1,2,figsize=(7.16,max(2.25,.205*len(methods)+.85)),sharey=True)
    for axis,metric in zip(axes,metrics):
        table=summary[summary.metric.eq(metric)].set_index("method_key")
        effects=paired[paired.metric.eq(metric)].set_index("method_key")
        bounds=[0.]
        for y,method in enumerate(methods):
            mean=table.loc[method,"mean"]
            if method=="ours":
                point=low=high=0.;color="#B77C77"
                axis.axhspan(y-.42,y+.42,color="#F4EAE7")
            else:
                row=effects.loc[method]
                if metric in ["trip_time","social_exposure"]:
                    point,low,high=-row.ours_minus_comparator,-row.ci_high,-row.ci_low
                else:point,low,high=row.ours_minus_comparator,row.ci_low,row.ci_high
                color="#87A6B7" if method in LEARNERS else "#969CA2"
            bounds.extend([low,high])
            axis.errorbar(point,y,xerr=[[max(0,point-low)],[max(0,high-point)]],fmt="o",color=color,
                markersize=3.1,elinewidth=.75,capsize=1.5)
            axis.text(1.03,y,f"{mean:.3f}",transform=axis.get_yaxis_transform(),va="center",fontsize=7)
        axis.axvline(0,color="#91979B",lw=.65,ls="--")
        span=max(bounds)-min(bounds)
        axis.set_xlim(min(bounds)-.05*span,max(bounds)+.06*span)
        axis.grid(axis="x",alpha=.17,lw=.5)
        axis.text(1.03,1.035,"Mean",transform=axis.transAxes,fontsize=7)
        axis.set_xlabel({"trip_time":r"$\Delta$ task time (s)","social_exposure":r"$\Delta$ exposure (s)",
            "ndcg_at_3":"Ours gain in NDCG@3","top1_accuracy":"Ours gain in Top-1"}[metric])
    axes[0].set_yticks(range(len(methods)),[LABELS.get(method,method) for method in methods])
    axes[0].invert_yaxis();fig.subplots_adjust(left=.20,right=.915,bottom=.20,top=.90,wspace=.64)
    for ext in ["pdf","png"]:fig.savefig(OUTPUT/"figures"/f"{name}.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)


def table(summary,methods,metrics):
    result=summary.pivot(index="method_key",columns="metric",values="mean").loc[methods,metrics]
    result.index=[LABELS.get(method,method) for method in result.index]
    return result.rename(columns={"trip_time":"耗时 s","social_exposure":"社交暴露 s","ndcg_at_3":"NDCG@3",
        "top1_accuracy":"Top-1","station_reachable":"可达站位比例"}).to_markdown(floatfmt=".4f")


def input_ambiguity(frame,station_summary):
    """Post-evaluation representation diagnostic, not a tuning criterion."""
    rows=[]
    for sid,group in frame.groupby("scenario_id",sort=False):
        classes={}
        for vector,(_,row) in zip(np.round(group[PFEATURES].to_numpy(float),10),group.iterrows()):
            classes.setdefault(tuple(vector),[]).append(row)
        representatives=[min(items,key=lambda row:row.option_pos) for items in classes.values()]
        best=float(group.survey_share.max())
        aliased=[items for items in classes.values() if len(items)>1]
        rows.append(dict(scenario_id=sid,geometry_group=int(group.geometry_group.iloc[0]),grid_size=group.grid_size.iloc[0],
            candidates=len(group),distinct_input_vectors=len(classes),aliased_candidates=sum(len(items) for items in aliased),
            top1_possible=int(any(abs(row.survey_share-best)<=1e-12 for row in representatives)),
            unequal_vote_alias_groups=sum(max(row.survey_share for row in items)-min(row.survey_share for row in items)>1e-12
                                         for items in aliased)))
    diagnostic=pd.DataFrame(rows)
    diagnostic.to_csv(OUTPUT/"station_input_ambiguity.csv",index=False)
    top=station_summary[station_summary.metric.eq("top1_accuracy")].set_index("method_key")
    best=top.loc[LEARNERS,"mean"].idxmax()
    fig,axis=plt.subplots(figsize=(3.5,1.65))
    for y,key in enumerate(["ours",best]):
        row=top.loc[key];color="#B77C77" if key=="ours" else "#87A6B7"
        axis.errorbar(row["mean"],y,xerr=[[row["mean"]-row.ci_low],[row.ci_high-row["mean"]]],
            fmt="o",color=color,elinewidth=.8,capsize=2,markersize=3.5)
        axis.text(1.02,y,f'{100*row["mean"]:.2f}%',transform=axis.get_yaxis_transform(),va="center",fontsize=7)
    upper=float(diagnostic.top1_possible.mean())
    axis.plot(upper,2,"D",color="#969CA2",markersize=3.5)
    axis.text(1.02,2,f'{100*upper:.2f}%',transform=axis.get_yaxis_transform(),va="center",fontsize=7)
    axis.set_yticks([0,1,2],["Ours",LABELS[best],"Feature-limited ceiling"]);axis.invert_yaxis()
    axis.set_xlabel("Top-1 accuracy");axis.grid(axis="x",alpha=.17);axis.set_xlim(.15,.8)
    fig.subplots_adjust(left=.39,right=.84,bottom=.29,top=.96)
    for ext in ["png","pdf"]:fig.savefig(OUTPUT/"figures"/f"station_input_resolution.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)
    return diagnostic


def write_outputs(summaries,queue,station):
    qcompare=["ours",*LEARNERS,"equal_weights","minimax","nearest_car","random_50","oracle"]
    pcompare=["ours",*LEARNERS,"equal_weights","random_50"]
    ablation=["ours",*[f"without_t{i}" for i in range(1,4)],*[f"retuned_without_t{i}" for i in range(1,4)],
        *[f"free_without_t{i}" for i in range(1,4)],*[f"t{i}_only" for i in range(1,4)]]
    for scene,comparison,metrics in [("queue",qcompare,["trip_time","social_exposure"]),
                                   ("station",pcompare,["ndcg_at_3","top1_accuracy"])]:
        paired=pd.read_csv(OUTPUT/f"{scene}_paired.csv")
        plot_summary(summaries[scene],paired,comparison,metrics,f"{scene}_policy_comparison")
        plot_summary(summaries[scene],paired,ablation,metrics,f"{scene}_term_ablation")
    # Isolate path-definition effects on the same candidates, labels and folds.
    controls=station[station.method_key.isin(["ours","legacy_path_refit"])]
    controls.groupby(["method_key","grid_size"])[["ndcg_at_3","top1_accuracy"]].mean().to_csv(OUTPUT/"station_path_control_by_grid.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.30),sharey=True)
    grids=["2x2","2x3","3x2","3x3"]
    for ax,metric in zip(axes,["ndcg_at_3","top1_accuracy"]):
        for index,method in enumerate(["ours","legacy_path_refit"]):
            values=controls[controls.method_key.eq(method)].groupby("grid_size")[metric].mean().reindex(grids)
            ax.plot(values,np.arange(4)+(index-.5)*.14,"o",markersize=3.6,
                color=["#B77C77","#87A6B7"][index],label=["Shortest path","Via-button control"][index])
        ax.set_xlabel("NDCG@3" if metric=="ndcg_at_3" else "Top-1 accuracy");ax.grid(axis="x",alpha=.18)
    axes[0].set_yticks(range(4),grids);axes[0].invert_yaxis();axes[1].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    for ext in ["png","pdf"]:fig.savefig(OUTPUT/"figures"/f"station_path_control.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)
    qweights=[json.loads(path.read_text())["weights"]["ours"] for path in sorted((OUTPUT/"queue_models").glob("*.json"))]
    pweights=[json.loads(path.read_text())["weights"]["ours"] for path in sorted((OUTPUT/"station_folds").glob("*.json"))]
    modal={"queue":{str(key):count for key,count in Counter(tuple(value) for value in qweights).items()},
           "station":{str(key):count for key,count in Counter(tuple(value) for value in pweights).items()}}
    dump(OUTPUT/"weight_counts.json",modal)
    deployment=json.loads((OUTPUT/"station_deployment_weights.json").read_text())["weights"]
    q=summaries["queue"].pivot(index="method_key",columns="metric",values="mean")
    p=summaries["station"].pivot(index="method_key",columns="metric",values="mean")
    oldq=pd.read_csv(ROOT/"data/reference/queue_historical_60_summary.csv")
    oldp=pd.read_csv(ROOT/"data/reference/station_summary.csv")
    comparison=[]
    old_keys={"ours":"ours_three_term","ridge":"ridge_observable","random_forest":"rf_observable",
        "hist_gradient_boosting":"gradient_boosting_observable","mlp":"mlp_observable","pairwise_ltr":"pairwise_ltr_observable",
        "lambdamart":"lambdamart"}
    for method in ["ours",*LEARNERS]:
        for scene,previous,metric,current,key in [("queue",oldq,"trip_time",q,old_keys[method]),
            ("station",oldp,"ndcg_at_3",p,method)]:
            before=float(previous.loc[previous.method_key.eq(key)&previous.metric.eq(metric),"mean"].iloc[0])
            comparison.append(dict(scene=scene,method=LABELS[method],metric=metric,previous=before,current=float(current.loc[method,metric])))
    change=pd.DataFrame(comparison);change.to_csv(OUTPUT/"previous_vs_current.csv",index=False)
    replay=pd.read_csv(OUTPUT/"physical_replay_comparison.csv")
    ambiguity=input_ambiguity(pd.read_csv(OUTPUT/"station_recomputed_terms.csv"),summaries["station"])
    qbest=q.loc[LEARNERS,"trip_time"].idxmin()
    pbest=p.loc[LEARNERS,"ndcg_at_3"].idxmax()
    text=f'''# 统一三项模型重跑结果

本次只使用原60场M3排队测试条件，不使用新增120场，也不改客流或筛选场景。完整模型固定内部混合系数eta_Q=eta_P=1，外部权重每项至少0.10，两阶段权重网格步长均为0.05。平局按总代价、可达性、固定候选编号处理，数值比较保留10位小数。当前模型与此前版本的区别是明确的实现修正，不是换测试场景寻找有利结果。

## 主要结论

排队Ours为{q.loc['ours','trip_time']:.3f}秒、暴露{q.loc['ours','social_exposure']:.3f}；最快学习基线{LABELS[qbest]}为{q.loc[qbest,'trip_time']:.3f}秒。完整模型均值优于六类学习基线，但重训删除T1的双项为{q.loc['retuned_without_t1','trip_time']:.3f}秒，不能据此宣称三个项都不可或缺。

站位Ours为NDCG@3={p.loc['ours','ndcg_at_3']:.4f}、Top-1={p.loc['ours','top1_accuracy']:.2%}；排序均值最高的学习基线{LABELS[pbest]}为{p.loc[pbest,'ndcg_at_3']:.4f}、Top-1={p.loc[pbest,'top1_accuracy']:.2%}。旧经按钮路径在同一候选集上重训的对照为{p.loc['legacy_path_refit','ndcg_at_3']:.4f}和{p.loc['legacy_path_refit','top1_accuracy']:.2%}。新路径版本没有解决站位偏好拟合问题，不能将原来的0.9267/79.47%继续写成这个新定义的成绩。

## 实际重新运行了什么

原150场训练池和60场测试集共210种物理初态，每种分别执行三个候选门，共630次反事实物理运行。10次训练仍各使用原120场训练子集；测试始终只有原60场，重复训练和三个反事实选项不计作新增独立测试样本。六类学习模型均重新拟合，使用相同6列基础输入。模型和消融权重都不使用这60场结果选择。

物理重放与旧库对照如下。物理结果不变并不意味着策略成绩必须不变：新平局规则和重新选择的权重会改变最终选门。

{replay.to_markdown(index=False,floatfmt='.12g')}

站位从入口计算避障最短网格路径，不经过按钮，四邻接占用格不可穿越；门口连接最近的未占用入口格。问卷与仿真共用同一个成本函数。仿真站位已改为完整三项加权，不再使用旧二项组合；没有可达候选时明确记录失败，不伪造可行位置。站位决策没有反馈修改电梯调度或乘客交换时序，因此排队任务耗时不是包含真实轿厢内轨迹执行的全机器人动力学验证。

## 排队策略比较

{table(summaries['queue'],qcompare,['trip_time','social_exposure'])}

![排队对比](figures/queue_policy_comparison.png)

图中横轴为对比策略减Ours，正值表示Ours更好；右侧为绝对均值。Oracle只作不可部署单步参考。随机为固定50种子平均，不用单次随机。两个指标均越低越好。

## 排队完整消融

{table(summaries['queue'],ablation,['trip_time','social_exposure'])}

![排队消融](figures/queue_term_ablation.png)

delete表示只删项并保持其余权重比例；retuned表示重新搜索剩余权重，每项至少0.10；free进一步允许剩余项为0。三个单项结果全部保留，不能把删除敏感性与重新优化后的双项模型混为一谈。

## 站位候选与标签处理

问卷仍为38个独立布局、76个场景。严格路径过滤后，378个候选变为354个，18个场景的候选集合发生变化，但没有删除任何完整场景。76场都至少有一个可达且有投票支持的位置。四场只剩一个候选，其指标天然为1，因此下面另外报告72个非平凡场景。可达候选的投票份额在当前候选集中归一化；原票数最高选项是否仍可达保存在coverage CSV。新旧候选集合、平局规则不同，不能将新旧总体指标之差全部解释为模型进步。

站位基线使用7列共享地图特征：最短路径、最大候选最短路径、最近人距、可见人数、最近角点距离、最大角点距离、中心线横向距离。这不是7种原始传感信息；没有按钮距离、完整占位图、额外行程或未来信息。所有量都来自公式所需当前地图或人员位置。网格边长0.8 m和个人空间尺度1.2 m是保留的模型假设，不是问卷实测轿厢尺寸。

训练与测试沿用原10次5折布局分组、宫格尽量分层的外层划分。每折独立搜索Ours和重训消融权重；六类学习模型在该外层训练布局内部做3折选参，再拟合，外层测试布局不参与选择。候选行不是独立受试者，也不能把10次重复解释成380个独立布局。

## 站位比较

{table(summaries['station'],pcompare,['ndcg_at_3','top1_accuracy'])}

![站位比较](figures/station_policy_comparison.png)

NDCG@3衡量前三名排序，Top-1衡量最高票可达选项的一致性。两者越高越好。图中正向均为Ours获益，原始配对CSV记录Ours减对比模型。随机排序为均匀随机的解析期望，不执行“固定编号优先”。完整数值另含对原始未过滤问卷最优选项的Top-1，以免掩盖可达性约束与问卷偏好的冲突。

### 排除单候选场景

{table(summaries['station_nontrivial'],pcompare,['ndcg_at_3','top1_accuracy'])}

### 同一可达候选集上的路径对照

{table(summaries['station'],['ours','legacy_path_refit'],['ndcg_at_3','top1_accuracy'])}

![路径定义对照](figures/station_path_control.png)

两种路径都在同一354候选集、同一外层划分和同一确定性平局规则下重新拟合三项权重；只改变第一项为最短网格路径或旧经按钮路径。此对照用于区别路径定义影响与删除不可达候选的影响，不是声称旧路径具备新模型的物理可达性含义。

### 七列表示的不可辨识性

{int((ambiguity.aliased_candidates>0).sum())}/76场存在输入完全相同但问卷票数不同的候选。在当前“逐候选共享确定性评分函数、只输入七列、可达性后固定编号平局”的限制下，有{int((1-ambiguity.top1_possible).sum())}场无论如何给这些等价输入打分，都不能首选问卷最高票候选。按场景允许一个乐观的标签知晓评分器任意选择特征等价类，Top-1上限仍只有{ambiguity.top1_possible.mean():.2%}。这不是所有原始地图模型的上限，也不保证一个跨场景共享函数能够达到它，更不是新模型的可部署Oracle。

例如空舱2×2的Q2中，位置1和2的七列输入完全相同，但问卷投票分别为8.82%和60.29%。确定性编号规则会选择位置1，不能靠调外权重或增加树数变成位置2。旧经按钮路径会打破这种左右对称。它说明当前压缩特征不足以表达某些问卷偏好，不足以证明按钮本身就是偏好产生的原因；其他排名误差也不能全部归因于这一歧义。这个诊断在所有拟合结束后进行，没有反过来改变输入、场景或平局规则以提高当前成绩。

![输入可辨识性诊断](figures/station_input_resolution.png)

## 站位完整消融

{table(summaries['station'],ablation,['ndcg_at_3','top1_accuracy'])}

![站位消融](figures/station_term_ablation.png)

## 权重

排队十组完整权重计数：{modal['queue']}。

站位50折完整权重计数：{modal['station']}。

另在全部可达问卷数据上拟合、用于仿真站位执行的部署向量为{deployment}。这个全数据拟合向量不用于交叉验证测试预测，也不作为站位泛化成绩。排队测试使用每次对应训练权重，不擅自用模态替换十次模型。

## 新旧结果

{change.to_markdown(index=False,floatfmt='.4f')}

排队差异由选门规则或训练选择引起，不是物理初态更换；站位同时改路径、可行候选和确定性平局，不能与旧值作单因素因果比较。新旧对比是探索性复评：M3和原60场此前都已查看，不构成新的首次盲测，也不推翻此前额外120场发现的不稳定性。所有旧实验、图和论文保留，本轮没有自动覆盖论文。

## 统计和文件

先在同一独立场景/布局内平均训练重复，再以排队60场、站位38布局为单位做20000次bootstrap。配对Wilcoxon按指标对所有对比做Holm校正；均值差区间和Wilcoxon不是同一统计量，区间也不包含重新训练全部模型的不确定性。不显著不等于等效，显著也不消除事后协议选择的局限。

- [模型定义](MODEL.md)和[训练协议](protocol.json)
- [排队全部指标](queue_summary.csv)、[配对差异](queue_paired.csv)、[逐次结果](queue_outcomes.csv)
- [站位全部指标](station_summary.csv)、[配对差异](station_paired.csv)、[逐折结果](station_out_of_fold_metrics.csv)
- [站位候选覆盖](station_feasibility_coverage.csv)与[重算特征](station_recomputed_terms.csv)
- [新旧数值对照](previous_vs_current.csv)、[物理重放对照](physical_replay_comparison.csv)
- [独立实验脚本](../rerun_unified_framework_60.py)
'''
    (OUTPUT/"REPORT.md").write_text(text,encoding="utf-8")
    model=r'''# 本次重跑的统一三项模型

两个阶段共同使用

$$J_s(c)=\sum_{k=1}^3w_k^s\phi_k^s(c),\quad
\phi_1^s=\frac{d_s}{d_{s,\max}},\quad
\phi_2^s=\frac{\rho_s}{1+\rho_s},\quad
\phi_3^s=\frac{\delta_s+\eta_sI_s}{1+\eta_s}.$$

本次固定eta_Q=eta_P=1，不声称已经搜索内部参数。完整外权重非负、和为1且每项至少0.10，两个阶段都在0.05网格上训练。总代价相同到10位小数时比较可达性，再按固定候选编号升序。排队最低总代价/最短距离者优先；站位完整排名也遵循该词典序。

## 大厅

$$d_Q(c)=\|p_{\rm obs}-p_{\rm door}(c)\|_2,\quad
\rho_Q(c)=\frac{N_Q(c)}{9},\quad
\delta_Q(c)=\frac{|r(f_c)-r(f_w)|}{\max(|r(1)-r(f_w)|,|r(12)-r(f_w)|)}.$$

I_Q为方向冲突：轿厢不在机器人期望方向的合理接近侧，或箭头非静止且与机器人期望方向相反时取1。显示方向0在本理想仿真只代表静止，不评估识别失败的未知状态。没有调度接口、未来请求或载重输入，不将第三项称为精确到达时间。

## 轿厢

$$d_P(c)=d_{\rm grid}(p_{\rm ent},p_c),\quad
\rho_P(c)=\frac{d_0}{d_{\rm near}(c)},\quad
\delta_P(c)=\frac{\min_{q\in\mathcal K}\|p_c-p_q\|_2}{\max_{g\in\mathcal G}\min_{q\in\mathcal K}\|p_g-p_q\|_2}.$$

四邻接图中占用单元不可穿越；入口在门中心外0.5格，连接最近的空闲前排格，再做最短路径搜索。不可达或占用的候选均删除，不强行补一个不可达站位。d_P和归一化基准使用同一单位，比例无量纲；最近人距按0.8 m/格换算，d_0=1.2 m。无人时第二项为0；角点归一化最大值为0时连续情境成本为0。假定后续人流沿门到中心通道：奇数列取中央列，偶数列取中心线两侧两列，所在候选的I_P为1。它是设计先验，不是观测未来人流。

问卷与仿真使用同一station_candidate_terms函数和同一三项规则。问卷仍是理想给定地图，不是视觉感知误差实验；当前格点抽象没有加入机器人半径膨胀或行人可移动性，不应将“格上可达”解释为已经通过真实轨迹碰撞检查。

## 参数与证据边界

地图最大距离不是额外传感器或训练参数；双方共享同一几何预处理。可达性归一化、饱和响应和凸组合分别给出有界、单调的设计结构，不宣称严格由某一心理物理定律推导，也不把二值软惩罚称为硬安全约束。非负权重保证对成本属性的非严格Pareto单调性；完整正权重下，单属性严格改善且其他属性不变才使总成本严格下降。

权重、数据划分、输入和当前结果见REPORT.md。没有把旧71.947秒或旧站位0.9267直接当成本次新规则的成绩。
'''
    (OUTPUT/"MODEL.md").write_text(model,encoding="utf-8")
    print("Completed full physical replay, refits, ablations and six paired-metric/diagnostic figure sets.",flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=["physics","evaluate","all"],default="all")
    parser.add_argument("--workers",type=int,default=4);args=parser.parse_args()
    for folder in [OUTPUT,OUTPUT/"physical_cases",OUTPUT/"queue_models",OUTPUT/"station_folds",OUTPUT/"figures"]:
        folder.mkdir(parents=True,exist_ok=True)
    frame=station_frame()
    frozen_path=OUTPUT/"station_deployment_weights.json"
    if frozen_path.exists():weights=np.asarray(json.loads(frozen_path.read_text())["weights"])
    else:
        weights=station_search(frame,weight_grid())
        dump(frozen_path,dict(weights=weights.tolist(),source="all questionnaire layouts; deployment fit, not CV estimate",
            eta_Q=1,eta_P=1,grid_step=.05))
    if args.phase in ("physics","all"):physical_bank(args.workers,weights)
    if args.phase in ("evaluate","all"):
        evaluate_experiments(args.workers,frame)


if __name__=="__main__":main()
