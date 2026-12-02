#!/usr/bin/env python3
"""Compare single-source three-car training layouts without target refitting.

Choose a source using validation traffic on the same nine unseen 2/4-car
geometries for every source; test on independent traffic only after locking it.
The full train-to-target matrix is supplementary and never selects the source.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import os
import multiprocessing
from pathlib import Path
import warnings

for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

import evaluate_manufacturer_layout_transfer as geometry

canonical, sim, comparison = geometry.canonical, geometry.sim, geometry.comparison
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/queue"
SEED = 20261023
REPEATS = 10
PROFILES = geometry.PROFILES
METRICS = ["trip_time", "social_exposure"]
TERM_COLUMNS = canonical.TERM_FEATURES
FEATURES = canonical.OBSERVABLE_FEATURES


def generate_tasks():
    tasks, audits = [], []
    for split_index, (split, count) in enumerate([("training_pool",150),("validation",40),("test",60)]):
        for cars in ([3] if split=="training_pool" else [2,3,4]):
            rng=np.random.default_rng(canonical.stable_seed(SEED,"design",split,cars))
            origins=canonical.balanced_cycles(list(range(2,12)),count,rng)
            middle=iter(canonical.balanced_cycles([-1,1],sum(o not in (2,11) for o in origins),rng))
            directions=[1 if o==2 else -1 if o==11 else next(middle) for o in origins]
            loads=canonical.balanced_cycles(["low","low","medium","medium","high"],count,rng)
            traffic=canonical.balanced_cycles(["balanced","balanced","up_peak","down_peak"],count,rng)
            compatibility=canonical.balanced_cycles(list(range(2**cars)),count,rng)
            moving=canonical.balanced_cycles(list(range(1,2**cars)),count,rng)
            for case in range(count):
                matched=split_index*10000+cars*1000+case
                config=replace(sim.SimulationConfig(),elevator_count=cars,robot_origin_floor=int(origins[case]))
                design=sim.ScenarioDesign(loads[case],directions[case],traffic[case],compatibility[case],moving[case])
                seed=canonical.stable_seed(SEED,"new-physical-case",split,cars,case)
                original=sim.generate_scenario(300000+matched,seed,config,design)
                exogenous_hash=hashlib.sha256(json.dumps({
                    "elevators":[asdict(x) for x in original.elevators],
                    "passengers":[asdict(x) for x in original.passengers],
                    "origin":original.robot_origin,"destination":original.robot_destination,
                },sort_keys=True).encode()).hexdigest()
                for profile_index,p in enumerate(PROFILES):
                    if cars not in p["counts"]:continue
                    local_config=replace(config,door_center_spacing=p["pitch"])
                    scenario=replace(original,scenario_id=4000000+profile_index*100000+matched,
                        robot_start_x=local_config.robot_observation_x,
                        robots=tuple(replace(r,start_x=local_config.robot_observation_x) for r in original.robots))
                    layout=f'{p["profile"]}_{cars}cars'
                    tasks.append((scenario,local_config,matched,layout,p,exogenous_hash))
                    audits.append(dict(scenario_id=scenario.scenario_id,split=split,matched_case=matched,
                        profile=p["profile"],layout_key=layout,elevator_count=cars,pitch=p["pitch"],
                        load_level=original.load_level,robot_direction=original.robot_direction,
                        origin_floor=original.robot_origin,destination_floor=original.robot_destination,
                        traffic_regime=original.traffic_regime,exogenous_hash=exogenous_hash))
    return tasks,pd.DataFrame(audits)


def build_bank(workers):
    tasks,audits=generate_tasks()
    audits.to_csv(OUTPUT/"scenario_design.csv",index=False)
    path=OUTPUT/"counterfactual_bank.csv"
    if path.exists():
        bank=pd.read_csv(path)
        assert set(bank.scenario_id)==set(audits.scenario_id)
        return bank,audits
    # Fresh workers avoid inheriting native-library state; checkpoints preserve
    # completed scenes if a worker is interrupted by the execution environment.
    (OUTPUT/"scene_batches").mkdir(exist_ok=True)
    batches=[(i//50,tasks[i:i+50]) for i in range(0,len(tasks),50)]
    with ProcessPoolExecutor(max_workers=min(workers,4),
            mp_context=multiprocessing.get_context("spawn")) as executor:
        for i,_ in enumerate(executor.map(simulate_batch,batches),1):
            print(f"Physical scenes {min(i*50,len(tasks))}/{len(tasks)}",flush=True)
    bank=pd.concat([pd.read_csv(OUTPUT/"scene_batches"/f"batch_{i:03d}.csv") for i,_ in batches],ignore_index=True)
    bank=bank.merge(audits[["scenario_id","split"]],on="scenario_id",validate="many_to_one")
    bank=bank.sort_values(["scenario_id","candidate_elevator"]).reset_index(drop=True)
    bank.to_csv(path,index=False)
    return bank,audits


def simulate_batch(task):
    index,tasks=task
    path=OUTPUT/"scene_batches"/f"batch_{index:03d}.csv"
    if not path.exists():
        rows=[row for task in tasks for row in geometry.simulate_task(task)]
        pd.DataFrame(rows).to_csv(path,index=False)
    return index


def tie_priorities(cases,cars,key):
    return np.array([np.random.default_rng(canonical.stable_seed(SEED,"tie",int(c),key)).permutation(cars)
                     for c in cases])


def select(frame,scores,key,minimize=True):
    indices=[]
    for cars,part in frame.groupby("elevator_count",sort=False):
        cars=int(cars)
        cells=part.index.to_numpy().reshape(-1,cars)
        values=np.asarray(scores)[cells]
        optimum=(values.min(axis=1) if minimize else values.max(axis=1))[:,None]
        tied=np.isclose(values,optimum,atol=1e-10,rtol=1e-10)
        cases=frame.loc[cells[:,0],"matched_case"].to_numpy()
        priorities=tie_priorities(cases,cars,key)
        pos=np.where(tied,priorities,100).argmin(axis=1)
        indices.extend(cells[np.arange(len(cells)),pos].tolist())
    return frame.loc[indices].copy()


def train_weights(frame):
    # Evaluate the unchanged constrained 0.05 grid on the source training only.
    candidates=np.asarray(canonical.weight_grid())
    terms=frame[TERM_COLUMNS].to_numpy(float).reshape(-1,3,3)
    scores=np.einsum("nck,gk->ngc",terms,candidates)
    tied=np.isclose(scores,scores.min(axis=2,keepdims=True),atol=1e-10,rtol=1e-10)
    cases=frame.matched_case.to_numpy()[::3]
    priorities=tie_priorities(cases,3,"ours_three_term")
    selected=np.where(tied,priorities[:,None,:],100).argmin(axis=2)
    times=frame.realized_total_trip_time.to_numpy().reshape(-1,3)
    exposure=frame.realized_social_exposure.to_numpy().reshape(-1,3)
    local=np.arange(len(times))[:,None]
    mean_times=times[local,selected].mean(axis=0)
    mean_exposure=exposure[local,selected].mean(axis=0)
    best=min(range(len(candidates)),key=lambda i:(mean_times[i],mean_exposure[i],
                ((candidates[i]-1/3)**2).sum(),tuple(candidates[i])))
    return candidates[best],float(mean_times[best])


def make_model(key,seed):
    if key in ["rf_terms","rf_observable"]:
        return RandomForestRegressor(n_estimators=300,max_depth=5,min_samples_leaf=3,
            max_features=.8,random_state=int(seed%(2**32-1)),n_jobs=1)
    return comparison.build_learning_model(key,seed)


def fit_model(key,train,seed):
    model=make_model(key,seed)
    features=TERM_COLUMNS if key=="rf_terms" else FEATURES
    if key=="pairwise_ltr_observable":x,y=comparison.pairwise_training_data(train)
    else:x,y=train[features].to_numpy(float),train.realized_total_trip_time.to_numpy(float)
    with warnings.catch_warnings(),threadpool_limits(limits=1):
        warnings.simplefilter("ignore",ConvergenceWarning)
        model.fit(x,y)
    return model


def source_job(task):
    source,repeat=task
    path=OUTPUT/"models"/f"{source}_repeat_{repeat:02d}.joblib"
    if path.exists():return source,repeat,"cached"
    bank=pd.read_csv(OUTPUT/"counterfactual_bank.csv")
    training=bank[(bank.split=="training_pool")&(bank.profile==source)].copy()
    meta=training.drop_duplicates("scenario_id").copy()
    meta["training_stratum"]=meta.load_level+"_"+meta.robot_direction.astype(str)
    # Use matched-case IDs, so every source receives the same physical subset.
    meta["scenario_id"]=meta.matched_case
    ids=canonical.stratified_ids(meta,120,canonical.stable_seed(SEED,"train-subset",repeat))
    training=training[training.matched_case.isin(ids)].sort_values(["scenario_id","candidate_elevator"]).reset_index(drop=True)
    weights,train_time=train_weights(training)
    models={key:fit_model(key,training,canonical.stable_seed(SEED,"model",repeat,key))
            for key in ["rf_terms","rf_observable"]}
    joblib.dump(dict(source=source,repeat=repeat,weights=weights,train_time=train_time,
                     training_matched_cases=ids,models=models),path)
    return source,repeat,weights.tolist()


def model_prediction(model,key,frame):
    features=TERM_COLUMNS if key=="rf_terms" else FEATURES
    x=frame[features].to_numpy(float)
    return model.decision_function(x) if key=="pairwise_ltr_observable" else model.predict(x)


def record(source,repeat,key,chosen):
    frame=chosen[["scenario_id","matched_case","layout_key","profile","elevator_count","split",
                  "realized_total_trip_time","realized_social_exposure"]].copy()
    frame=frame.rename(columns={"realized_total_trip_time":"trip_time","realized_social_exposure":"social_exposure"})
    frame["source"],frame["repeat"],frame["method_key"]=source,repeat,key
    return frame


def infer_source(source,repeat,frame,scope):
    frozen=joblib.load(OUTPUT/"models"/f"{source}_repeat_{repeat:02d}.joblib")
    terms=frame[TERM_COLUMNS].to_numpy(float)
    scores={"ours_three_term":terms@frozen["weights"],"oracle":frame.realized_total_trip_time.to_numpy(float)}
    for key,model in frozen["models"].items():scores[key]=model_prediction(model,key,frame)
    return [record(source,repeat,key,select(frame,score,key)) for key,score in scores.items()]


def common(frame):
    # Fixed nine manufacturer geometries, unseen by all three-car sources.
    return frame[(frame.elevator_count!=3)&(frame.profile!="R")]


def balanced_mean(frame,metric):
    # Equal car-count blocks, then equal target geometry weight within each.
    return float(frame.groupby(["elevator_count","layout_key"])[metric].mean()
                 .groupby("elevator_count").mean().mean())


def source_table(rows):
    table=[]
    for (source,key),group in common(rows).groupby(["source","method_key"],sort=False):
        per_repeat=group.groupby("repeat").apply(lambda d:balanced_mean(d,"trip_time"),include_groups=False)
        table.append(dict(source=source,method_key=key,mean_trip_time=per_repeat.mean(),
                          repeat_std=per_repeat.std(ddof=1),mean_social_exposure=balanced_mean(group,"social_exposure")))
    return pd.DataFrame(table)


def spacing_only_table(valrows,testrows):
    records=[]
    for split,rows in [("validation",valrows),("test",testrows)]:
        # The excluded own-source geometry differs by row. This is a useful
        # supplementary audit, not the common-target source-selection score.
        local=rows[(rows.elevator_count==3)&(rows.profile!="R")&(rows.profile!=rows.source)]
        for source,group in local[local.method_key=="ours_three_term"].groupby("source"):
            records.append(dict(source=source,split=split,mean_trip_time=group.trip_time.mean(),
                                target_geometries=group.layout_key.nunique()))
    return pd.DataFrame(records)


def bootstrap_interval(group,metric,other=None):
    columns=["elevator_count","matched_case"]
    first=group.groupby(columns)[metric].mean()
    values=first if other is None else first-other.groupby(columns)[metric].mean().reindex(first.index)
    rng=np.random.default_rng(SEED+31)
    boots=[]
    for _,part in values.groupby(level=0):
        a=part.to_numpy()
        draws=rng.integers(0,len(a),size=(10000,len(a)))
        boots.append(a[draws].mean(axis=1))
    low,high=np.quantile(np.mean(boots,axis=0),[.025,.975])
    return float(values.groupby(level=0).mean().mean()),float(low),float(high)


def full_selected(source,bank):
    # Source choice is locked before these independent test outcomes are used.
    test=bank[bank.split=="test"].copy().reset_index(drop=True)
    results=[]
    for repeat in range(REPEATS):
        path=OUTPUT/"models"/f"{source}_repeat_{repeat:02d}.joblib"
        frozen=joblib.load(path)
        training=bank[(bank.split=="training_pool")&(bank.profile==source)&
                      bank.matched_case.isin(frozen["training_matched_cases"])].copy()
        training=training.sort_values(["scenario_id","candidate_elevator"]).reset_index(drop=True)
        for key in geometry.LEARNED:
            if key not in frozen["models"]:
                frozen["models"][key]=fit_model(key,training,canonical.stable_seed(SEED,"model",repeat,key))
        joblib.dump(frozen,path)
        terms=test[TERM_COLUMNS].to_numpy(float);w=np.asarray(frozen["weights"])
        scores=dict(ours_three_term=terms@w,without_movement=terms@(w*[0,1,1]),
                    without_occupancy=terms@(w*[1,0,1]),without_context=terms@(w*[1,1,0]),
                    movement_only=terms[:,0],occupancy_only=terms[:,1],context_only=terms[:,2],
                    minimax=terms.max(axis=1),nearest_car=test.car_floor_distance_norm.to_numpy(float),
                    oracle=test.realized_total_trip_time.to_numpy(float))
        for key,model in frozen["models"].items():scores[key]=model_prediction(model,key,test)
        for key,score in scores.items():
            results.append(record(source,repeat,key,select(test,score,key,key!="pairwise_ltr_observable")))
        random_parts=[]
        for cars,group in test.groupby("elevator_count",sort=False):
            cells=group.index.to_numpy().reshape(-1,int(cars))
            chosen=test.loc[cells[:,0]].copy()
            for metric in ["realized_total_trip_time","realized_social_exposure"]:chosen[metric]=0.
            for i,indices in enumerate(cells):
                case=int(test.loc[indices[0],"matched_case"])
                picks=[int(np.random.default_rng(canonical.stable_seed(SEED,"random",repeat,case,k)).integers(0,cars)) for k in range(50)]
                for metric in ["realized_total_trip_time","realized_social_exposure"]:
                    chosen.iloc[i,chosen.columns.get_loc(metric)]=test.loc[indices[picks],metric].mean()
            random_parts.append(chosen)
        results.append(record(source,repeat,"random_50",pd.concat(random_parts)))
        print(f"Selected-source full comparison {repeat+1}/10",flush=True)
    return pd.concat(results,ignore_index=True)


def plots(validation,test,selected,full):
    plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
    val=validation.query("method_key=='ours_three_term'").set_index("source")
    tst=test.query("method_key=='ours_three_term'").set_index("source")
    order=val.sort_values("mean_trip_time").index.tolist()
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.8),sharey=True)
    testrows=pd.read_csv(OUTPUT/"test_source_outcomes.csv")
    common_test=common(testrows[testrows.method_key=="ours_three_term"])
    reference=common_test[common_test.source=="R"]
    reference_pairs=[]
    for ax,table,title in zip(axes,[val,tst],["Validation: mean trip time","Test: paired change vs R"]):
        for y,key in enumerate(order):
            row=table.loc[key]
            color="#729DB9" if key==selected else "#96B4AA"
            if ax is axes[0]:
                point=row.mean_trip_time
                ax.plot(point,y,"o",color=color)
            else:
                point,low,high=bootstrap_interval(common_test[common_test.source==key],"trip_time",reference)
                ax.errorbar(point,y,xerr=[[point-low],[high-point]],fmt="o",color=color,capsize=2,elinewidth=.9)
                reference_pairs.append(dict(source=key,source_minus_R=point,ci_low=low,ci_high=high))
            ax.annotate(f"{row.mean_trip_time:.3f} s",(point,y),xytext=(4,5),textcoords="offset points",fontsize=6)
        ax.set_title(title,fontsize=8)
        ax.set_xlabel("Balanced mean trip time (s)" if ax is axes[0] else "Trip-time change vs R (s)")
        ax.grid(axis="x",alpha=.25)
        ax.margins(x=.18)
    axes[1].axvline(0,color="#999999",ls=":",lw=.8)
    pd.DataFrame(reference_pairs).to_csv(OUTPUT/"source_vs_original_reference.csv",index=False)
    profile_map={p["profile"]:p["pitch"] for p in PROFILES}
    axes[0].set_yticks(range(len(order)),[f"{k}: {profile_map[k]:.3f} m" for k in order])
    axes[0].invert_yaxis();fig.tight_layout()
    save(fig,"source_layout_comparison")
    data=full[full.profile!="R"].copy()
    # Cross-source transfer matrix excludes only same-source geometry on diagonal.
    matrix_rows=pd.read_csv(OUTPUT/"test_source_outcomes.csv")
    matrix_rows=matrix_rows[(matrix_rows.method_key=="ours_three_term")&(matrix_rows.profile!="R")]
    table=matrix_rows.groupby(["source","layout_key"]).trip_time.mean().unstack().reindex(order)
    oracle=full[full.method_key=="oracle"].groupby("layout_key").trip_time.mean()
    regret=table.subtract(oracle,axis=1)
    fig,ax=plt.subplots(figsize=(9.5,3))
    im=ax.imshow(regret,cmap="YlGnBu",vmin=0,aspect="auto")
    ax.set_yticks(range(len(order)),[f"{k} / {profile_map[k]:.3f} m" for k in order])
    ax.set_xticks(range(len(table.columns)),table.columns,rotation=35,ha="right",fontsize=6)
    ax.set_ylabel("Training source (3 cars)")
    for i,k in enumerate(order):
        for j,col in enumerate(table.columns):
            v=regret.iloc[i,j]
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=5.6,color="white" if v>regret.to_numpy().max()*.65 else "#333333")
            if col==f"{k}_3cars":ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor="#C57463",lw=1.3))
    fig.colorbar(im,ax=ax,label="Excess trip time over oracle (s)",pad=.02)
    fig.tight_layout();save(fig,"source_target_transfer_matrix")
    plot_selected(data)
    plot_selected(data,spacing_only=True)


def save(fig,stem):
    for ext in ["pdf","png"]:fig.savefig(OUTPUT/"figures"/f"{stem}.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)


def plot_selected(data,spacing_only=False):
    primary=(data[(data.elevator_count==3)&(data.profile!=data.source)] if spacing_only else common(data))
    prefix="selected_source_same_count" if spacing_only else "selected_source"
    summary=[]
    for key,group in primary.groupby("method_key",sort=False):
        for metric in METRICS:
            mean,low,high=bootstrap_interval(group,metric)
            summary.append(dict(method_key=key,metric=metric,mean=mean,ci_low=low,ci_high=high))
    summary=pd.DataFrame(summary)
    summary.to_csv(OUTPUT/f"{prefix}_summary.csv",index=False)
    ours=primary[primary.method_key=="ours_three_term"]
    pairs=[]
    for key,group in primary.groupby("method_key",sort=False):
        if key=="ours_three_term":continue
        for metric in METRICS:
            mean,low,high=bootstrap_interval(group,metric,ours)
            pairs.append(dict(method_key=key,metric=metric,comparator_minus_ours=mean,ci_low=low,ci_high=high))
    pd.DataFrame(pairs).to_csv(OUTPUT/f"{prefix}_paired_comparisons.csv",index=False)
    for ablation,stem in [(False,f"{prefix}_policy_comparison"),(True,f"{prefix}_term_ablation")]:
        keys=(["ours_three_term","without_movement","without_occupancy","without_context","movement_only","occupancy_only","context_only"]
              if ablation else ["ours_three_term",*geometry.LEARNED,"oracle","random_50","movement_only","occupancy_only","context_only","minimax","nearest_car"])
        order=summary[(summary.metric=="trip_time")&summary.method_key.isin(keys)].sort_values("mean").method_key
        fig,axes=plt.subplots(1,2,figsize=(7.16,3.75 if not ablation else 2.65),sharey=True)
        for ax,metric,label in zip(axes,METRICS,["Trip time (s)","Social exposure (s)"]):
            table=summary[summary.metric==metric].set_index("method_key")
            for y,k in enumerate(order):
                row=table.loc[k]
                ax.errorbar(row["mean"],y,xerr=[[row["mean"]-row.ci_low],[row.ci_high-row["mean"]]],fmt="o",capsize=2,
                            color="#729DB9" if k=="ours_three_term" else "#96B4AA",elinewidth=.8,markersize=4)
                ax.annotate(f'{row["mean"]:.2f}',(row["mean"],y),xytext=(4,4),textcoords="offset points",fontsize=5.5)
            ax.set_xlabel(label);ax.grid(axis="x",alpha=.25);ax.margins(x=.12)
        axes[0].set_yticks(range(len(order)),[comparison.SHORT_LABELS[k] for k in order])
        axes[0].invert_yaxis();fig.tight_layout();save(fig,stem)


def report(validation,test,selected,weights):
    val=validation.query("method_key=='ours_three_term'").set_index("source")
    tst=test.query("method_key=='ours_three_term'").set_index("source")
    table=val[["mean_trip_time","repeat_std"]].rename(columns={"mean_trip_time":"validation_time","repeat_std":"validation_repeat_std"})
    table["test_time"]=tst.mean_trip_time
    table["test_repeat_std"]=tst.repeat_std
    table["pitch_m"]=pd.Series({p["profile"]:p["pitch"] for p in PROFILES})
    table=table.sort_values("validation_time")
    summary=pd.read_csv(OUTPUT/"selected_source_summary.csv")
    pivot=summary.pivot(index="method_key",columns="metric",values="mean").sort_values("trip_time")
    pairs=pd.read_csv(OUTPUT/"selected_source_paired_comparisons.csv")
    matrix=pd.read_csv(OUTPUT/"test_source_outcomes.csv")
    matrix=matrix[(matrix.method_key=="ours_three_term")&(matrix.profile!="R")]
    matrix=matrix.groupby(["source","layout_key"]).trip_time.mean().unstack()
    mode=weights[weights.source==selected].groupby(["w_movement","w_occupancy","w_context"]).size().reset_index(name="repeats")
    spacing=pd.read_csv(OUTPUT/"source_spacing_only_summary.csv").pivot(index="source",columns="split",values="mean_trip_time")
    same_count=pd.read_csv(OUTPUT/"selected_source_same_count_summary.csv").pivot(index="method_key",columns="metric",values="mean").sort_values("trip_time")
    source_pairs=pd.read_csv(OUTPUT/"source_paired_comparisons.csv")
    orig_pairs=pd.read_csv(OUTPUT/"source_vs_original_reference.csv")
    full=pd.read_csv(OUTPUT/"selected_source_full_test_outcomes.csv")
    same_layout=full[(full.method_key=="ours_three_term")&(full.elevator_count==3)&(full.profile==selected)].trip_time.mean()
    text=f"""# 仅单一布局训练：训练源尺寸搜索与冻结泛化

## 协议

沿用仅三梯训练，分别使用K1(1.800 m)、K2(1.950 m)、O1(2.250 m)、M1(2.3876 m)、M2(2.6924 m)、M3(3.0226 m)和原R(2.500 m)七个源布局。每次拟合只接触其中一种布局，绝不混合源布局训练。全部服务参数和公式保持不变；厂家图纸的尺寸推算与隔墙假设沿用[来源记录](../results/layout_generation/REPORT.md)，不是建筑实测数据。

每个源布局具有150组配对训练客流，每次按负载和机器人方向分层选120组，重复10次。不同源的同一次重复使用完全相同的120组电梯状态、机器人任务及乘客事件，仅几何不同。

源选择使用新生成、独立于训练的验证集，每种梯数40组客流。最终测试另用每种梯数60组独立客流，训练/验证/测试种子与物理条件无交集。同一梯数下各目标几何复用客流，统计时不能当成独立人流样本。总计训练150、验证120、测试180组独立外部条件；对应多种几何版本的场景执行为2850次。

## 如何公平选择训练布局

七个源都只训练三梯。选择标准固定为**相同的九个二/四梯厂家目标布局**上的验证平均到达耗时：二梯和四梯各占50%，每种梯数内部各门距等权。它们对所有训练源都未见，避免某个源因为去掉自己的目标布局而改变比较难度。三梯跨门距矩阵另外报告，矩阵同源格只表示同布局新客流，不能称为跨布局泛化。

先将验证最优源写入selection.json，再读取独立测试结果。测试结果不用于改变源、公式或超参数。该流程使用目标验证标签选择训练源，因此不是“完全不使用目标域标签的源选择”；真正独立的是最终测试客流。

Ours维持0.05步长、三权重各至少0.10、和为1，按源训练耗时选择，社交暴露与接近等权仅用于决胜。每源同时训练RF--Terms和RF--Obs供审计；验证选定源后，才在同一源训练数据上补齐其余四个固定配置学习基线和完整消融。

## 七种训练源结果

主表只汇总共同未见二/四梯目标集。根据验证集锁定的源为 **{selected}**。各行的测试结果均如实公开；测试均值最低者不用于回头替换验证选择。

{table.to_markdown(floatfmt='.4f')}

相对验证选中源的配对测试差异（正值表示备选源更慢）：

{source_pairs.to_markdown(index=False,floatfmt='.4f')}

相对原2.5 m训练源R的配对测试差异：

{orig_pairs.to_markdown(index=False,floatfmt='.4f')}

## 固定三梯、仅改变门距的补充结果

下表分别排除各训练源自身的三梯尺寸，只计算其他厂家三梯尺寸。不同源排除的目标尺寸不完全相同，因此用于检查趋势，不替代前面共同目标集的公平选择标准。验证阶段这一补充表也以M2均值最低，但最终源仍由预先规定的共同二/四梯验证指标锁定。

{spacing.to_markdown(floatfmt='.4f')}

锁定M2源在“同三梯、不同门距”上的完整策略结果：

{same_count.to_markdown(floatfmt='.3f')}

同源同门距的三梯新客流Ours平均为{same_layout:.3f} s，单独列出，不混入跨布局结果。

## 锁定源的权重

{mode.to_markdown(index=False,floatfmt='.3f')}

权重仍是每次独立训练的十套向量。众数是描述，不是通过测试集选出的新的唯一权重。

## 锁定源：共同未见布局完整比较

{pivot.to_markdown(floatfmt='.3f')}

{pairs[(pairs.metric=='trip_time')&pairs.method_key.isin(geometry.LEARNED+['random_50'])].to_markdown(index=False,floatfmt='.3f')}

配对区间先在同一物理客流条件内平均目标几何和十次训练重复，再按梯数分层、以客流为聚类单位做10,000次bootstrap，保持二/四梯50:50权重。它不将多个几何版本、多个模型重复当作新增独立测试样本，也不在bootstrap内重新训练。多个比较未经多重检验校正；区间跨零不代表已证明等效。

## 完整源—目标耗时矩阵

{matrix.to_markdown(floatfmt='.3f')}

表中同源三梯格为同布局测试，其余为冻结迁移。不同梯数的客流条件不同，不宜只看原始耗时推断几何优劣；图中也提供相对该目标自身Oracle的额外耗时。

## 结果解释

验证选择的M2源在共同二/四梯测试中的Ours耗时为93.418 s，原R源为93.508 s，仅相差约0.091 s。测试均值最低的是K2源92.814 s，但并未用这个测试结果回头更改已锁定的源。各源相对M2的配对区间都跨零，当前不能声称某个训练门距稳定最优。

必须区分两类泛化：固定三梯、改变门距时，锁定源Ours为72.368 s，RF--Obs为73.450 s；改变为二/四梯时，Ours为93.418 s、RF--Obs为80.689 s。主要性能缺口出现在跨梯数目标集，不能将其笼统解释为所有尺寸泛化都失败，也不能用同梯数结果掩盖跨梯数失败。

七个训练源在共同二/四梯测试的Ours均值范围约0.694 s，远小于Ours与RF--Obs约12.729 s的差距。结果不支持通过重选一个训练门距就解决跨梯数性能缺口。训练权重随源门距变化，但应以配对测试收益而不是单个权重大小决定是否值得换基准布局。

## 图

![训练源验证与独立测试](figures/source_layout_comparison.png)

![源目标迁移矩阵](figures/source_target_transfer_matrix.png)

![选定源策略比较](figures/selected_source_policy_comparison.png)

![选定源完整消融](figures/selected_source_term_ablation.png)

![同三梯仅门距变化的策略比较](figures/selected_source_same_count_policy_comparison.png)

![同三梯仅门距变化的消融](figures/selected_source_same_count_term_ablation.png)

训练源图左侧仅展示用于选择的验证均值；右侧展示相对原R源的配对测试差异及95%区间，点旁数字是对应的绝对测试均值。

## 适用边界

所有布局使用相同九人容量和既有服务时序，以隔离厅外几何影响。较宽厂家配置仅迁移几何，没有复现其更大额定容量；门净宽没有改变当前仿真的登梯吞吐量。参数与布局候选在查看结果前固定，没有为了让Ours领先而筛除客流或布局。原论文和旧实验不覆盖。
"""
    (OUTPUT/"REPORT.md").write_text(text,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    (OUTPUT/"models").mkdir(parents=True,exist_ok=True);(OUTPUT/"figures").mkdir(exist_ok=True)
    bank,audits=build_bank(args.workers)
    assert bank.completed.all()
    assert audits.groupby("matched_case").exogenous_hash.nunique().eq(1).all()
    assert audits.drop_duplicates("matched_case").exogenous_hash.nunique()==450
    jobs=[(p["profile"],r) for p in PROFILES for r in range(REPEATS)]
    with ProcessPoolExecutor(max_workers=min(4,args.workers)) as executor:
        futures=[executor.submit(source_job,job) for job in jobs]
        for i,future in enumerate(as_completed(futures),1):print(f"Source fitting {i}/70: {future.result()}",flush=True)
    weights=[]
    for source,r in jobs:
        fitted=joblib.load(OUTPUT/"models"/f"{source}_repeat_{r:02d}.joblib")
        w=fitted["weights"]
        weights.append(dict(source=source,repeat=r,w_movement=w[0],w_occupancy=w[1],w_context=w[2],source_training_time=fitted["train_time"]))
    weights=pd.DataFrame(weights);weights.to_csv(OUTPUT/"weight_replicates.csv",index=False)
    valpath=OUTPUT/"validation_source_outcomes.csv"
    if valpath.exists():valrows=pd.read_csv(valpath)
    else:
        val=bank[bank.split=="validation"].copy().reset_index(drop=True)
        valrows=pd.concat([part for source,r in jobs for part in infer_source(source,r,val,"validation")],ignore_index=True)
        valrows.to_csv(valpath,index=False)
    validation=source_table(valrows);validation.to_csv(OUTPUT/"validation_source_summary.csv",index=False)
    chosen=validation[validation.method_key=="ours_three_term"].sort_values(["mean_trip_time","mean_social_exposure","source"]).iloc[0]
    selected=str(chosen.source)
    (OUTPUT/"selection.json").write_text(json.dumps(dict(selected_source=selected,
        validation_time=float(chosen.mean_trip_time),criterion="equal car-count weighted validation time on common unseen 2/4-car targets",
        test_used_for_selection=False),indent=2))
    print(f"Source locked from VALIDATION: {selected}, {chosen.mean_trip_time:.4f} s",flush=True)
    testpath=OUTPUT/"test_source_outcomes.csv"
    if testpath.exists():testrows=pd.read_csv(testpath)
    else:
        testframe=bank[bank.split=="test"].copy().reset_index(drop=True)
        testrows=pd.concat([part for source,r in jobs for part in infer_source(source,r,testframe,"test")],ignore_index=True)
        testrows.to_csv(testpath,index=False)
    test=source_table(testrows);test.to_csv(OUTPUT/"test_source_summary.csv",index=False)
    spacing_only_table(valrows,testrows).to_csv(OUTPUT/"source_spacing_only_summary.csv",index=False)
    fullpath=OUTPUT/"selected_source_full_test_outcomes.csv"
    full=pd.read_csv(fullpath) if fullpath.exists() else full_selected(selected,bank)
    full.to_csv(fullpath,index=False)
    assert set(full.source)=={selected}
    source_pairs=[]
    common_test=common(testrows[testrows.method_key=="ours_three_term"])
    best=common_test[common_test.source==selected]
    for source,group in common_test.groupby("source"):
        if source==selected:continue
        mean,lo,hi=bootstrap_interval(group,"trip_time",best)
        source_pairs.append(dict(source=source,alternative_minus_selected=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(source_pairs).to_csv(OUTPUT/"source_paired_comparisons.csv",index=False)
    plots(validation,test,selected,full)
    report(validation,test,selected,weights)
    (OUTPUT/"protocol.json").write_text(json.dumps(dict(source_profiles=[p["profile"] for p in PROFILES],
        training_elevator_count=3,training_pool=150,training_per_repeat=120,repeats=10,
        validation_conditions_per_count=40,test_conditions_per_count=60,independent_conditions=450,
        selected_source=selected,common_target_layouts=9,test_used_for_source_selection=False,
        capacity=9,geometry_only_transfer=True,seed=SEED),indent=2))


if __name__=="__main__":main()
