#!/usr/bin/env python3
"""Frozen lobby-policy transfer to documented manufacturer layout geometries.

Only lobby geometry changes within a matched case. Product capacity, cabin
size and door throughput are NOT purportedly reproduced: service parameters
remain the original capacity-nine simulator to isolate geometry transfer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import evaluate_queue_canonical_generalization as canonical
import evaluate_fixed_layout_all_strategies as comparison

sim = canonical.sim
sim.FLOOR_LEVELS = tuple(range(1, 13))
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/layout_generation"
FROZEN = ROOT / "frozen_layout_transfer_results_v1/models"
SEED = 20261022
LEARNED = ["rf_terms", "rf_observable", "ridge_observable",
           "gradient_boosting_observable", "mlp_observable", "pairwise_ltr_observable"]
KONE_URL = "https://www.kone.ee/Images/KONE%20MonoSpace%204%20DX%20Core%20and%20Pro%20planning%20guide_tcm142-142190.pdf"
OTIS_URL = "https://assets.otiscreate.com/iaastorage/ProductDirectory/Translation/Brochure/CL_39/P_77/Gen2_Brochure_taiwann.pdf"
MITSU_URL = "https://www.mitsubishielevator.com/uploads/files/pdf/elevators/machine-room-less/2015_DT_brochure.pdf"

# For equal-width, equally oriented doors: pitch = shaft width + partition.
# A 0.20 m partition is ASSUMED for KONE/Otis, not present in their group plan.
# Mitsubishi's own 2/3-car drawing explicitly specifies the 4-inch interval.
PROFILES = [
    dict(profile="K1", label="K1 compact", pitch=1.800, door_width=.900,
         shaft_width=1.600, partition=.200, counts=[2,3,4], evidence="assumed_partition",
         source_model="KONE MonoSpace 4 Pro / 500 DX, 9 persons / 680 kg, side opening",
         source_pages="PDF p.5 (printed p.5)", source_url=KONE_URL,
         derivation="1.600 + assumed 0.200 = 1.800 m"),
    dict(profile="K2", label="K2 compact", pitch=1.950, door_width=1.000,
         shaft_width=1.750, partition=.200, counts=[2,3,4], evidence="assumed_partition",
         source_model="KONE MonoSpace 4 Pro / 500 DX, 9 persons / 680 kg, side opening, wider entrance",
         source_pages="PDF p.5 (printed p.5)", source_url=KONE_URL,
         derivation="1.750 + assumed 0.200 = 1.950 m"),
    dict(profile="O1", label="O1 intermediate", pitch=2.250, door_width=.800,
         shaft_width=2.050, partition=.200, counts=[2,3,4], evidence="assumed_partition",
         source_model="Otis Gen2 MRL, 680 kg, centre opening",
         source_pages="PDF p.12 (printed pp.21-22), 680 kg / CO / 800 mm / HW 2050 mm",
         source_url=OTIS_URL, derivation="2.050 + assumed 0.200 = 2.250 m"),
    dict(profile="M1", label="M1 intermediate", pitch=94*.0254, door_width=36*.0254,
         shaft_width=90*.0254, partition=4*.0254, counts=[2,3], evidence="documented_group",
         source_model="Mitsubishi Diamond-Trac, 2000 lb front opening, identical orientation",
         source_pages="PDF p.8-9 (printed pp.13-16)", source_url=MITSU_URL,
         derivation="7 ft 6 in + 4 in = 94 in = 2.3876 m; AH2=15 ft 4 in, AH3=23 ft 2 in"),
    dict(profile="M2", label="M2 wide", pitch=106*.0254, door_width=42*.0254,
         shaft_width=102*.0254, partition=4*.0254, counts=[2,3], evidence="documented_group",
         source_model="Mitsubishi Diamond-Trac, 2500 lb front opening",
         source_pages="PDF p.8-9 (printed pp.13-16)", source_url=MITSU_URL,
         derivation="8 ft 6 in + 4 in = 106 in = 2.6924 m; AH2=17 ft 4 in, AH3=26 ft 2 in"),
    dict(profile="M3", label="M3 wide", pitch=119*.0254, door_width=48*.0254,
         shaft_width=115*.0254, partition=4*.0254, counts=[2,3], evidence="documented_group",
         source_model="Mitsubishi Diamond-Trac, 4000 lb front opening",
         source_pages="PDF p.8-9 (printed pp.13-16)", source_url=MITSU_URL,
         derivation="9 ft 7 in + 4 in = 119 in = 3.0226 m; AH2=19 ft 6 in, AH3=29 ft 5 in"),
    dict(profile="R", label="R reference", pitch=2.500, door_width=.900,
         shaft_width=0., partition=0., counts=[2,3,4], evidence="synthetic_reference",
         source_model="Original 2.5 m spacing reference, not a sourced manufacturer plan",
         source_pages="not applicable", source_url="", derivation="Original geometry, evaluated on matched new cases"),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_tasks(count):
    tasks, audits = [], []
    for cars in [2,3,4]:
        rng = np.random.default_rng(canonical.stable_seed(SEED, "cases", cars))
        origins = canonical.balanced_cycles(list(range(2,12)), count, rng)
        # Preserve the original >=2-floor robot-trip rule at floors 2 and 11.
        middle = sum(origin not in (2,11) for origin in origins)
        middle_directions = iter(canonical.balanced_cycles([-1,1], middle, rng))
        directions = [1 if origin==2 else -1 if origin==11 else next(middle_directions)
                      for origin in origins]
        loads = canonical.balanced_cycles(["low","low","medium","medium","high"], count, rng)
        traffic = canonical.balanced_cycles(["balanced","balanced","up_peak","down_peak"], count, rng)
        compatibility = canonical.balanced_cycles(list(range(2**cars)), count, rng)
        moving = canonical.balanced_cycles(list(range(1,2**cars)), count, rng)
        for case in range(count):
            matched_id = cars*1000 + case
            config = replace(sim.SimulationConfig(), elevator_count=cars,
                             robot_origin_floor=int(origins[case]))
            design = sim.ScenarioDesign(loads[case], directions[case], traffic[case],
                                        compatibility[case], moving[case])
            seed = canonical.stable_seed(SEED, "physical-case", cars, case)
            original = sim.generate_scenario(100000+matched_id, seed, config, design)
            # The tuple instances below are reused verbatim within matched cases.
            exogenous_hash = hashlib.sha256(json.dumps({
                "elevators": [asdict(x) for x in original.elevators],
                "passengers": [asdict(x) for x in original.passengers],
                "origin": original.robot_origin, "destination": original.robot_destination,
            }, sort_keys=True).encode()).hexdigest()
            for profile_index, profile in enumerate(PROFILES):
                if cars not in profile["counts"]:
                    continue
                local_config = replace(config, door_center_spacing=profile["pitch"])
                local_scenario = replace(original,
                    scenario_id=2000000+profile_index*10000+matched_id,
                    robot_start_x=local_config.robot_observation_x,
                    robots=tuple(replace(robot, start_x=local_config.robot_observation_x)
                                 for robot in original.robots))
                assert local_scenario.elevators is original.elevators
                assert local_scenario.passengers is original.passengers
                layout = f'{profile["profile"]}_{cars}cars'
                tasks.append((local_scenario, local_config, matched_id, layout, profile, exogenous_hash))
                audits.append(dict(scenario_id=local_scenario.scenario_id, matched_case=matched_id,
                    layout_key=layout, profile=profile["profile"], elevator_count=cars,
                    door_spacing=profile["pitch"], source_evidence=profile["evidence"],
                    origin_floor=original.robot_origin, destination_floor=original.robot_destination,
                    load_level=original.load_level, traffic_regime=original.traffic_regime,
                    direction=original.robot_direction, exogenous_hash=exogenous_hash,
                    robot_start_x=local_scenario.robot_start_x, robot_start_y=local_config.robot_start_y))
    return tasks, pd.DataFrame(audits)


def simulate_task(task):
    scene, config, matched, layout, profile, exogenous_hash = task
    rows = canonical.candidate_rows((scene, config))
    for row in rows:
        row.update(layout_key=layout, profile=profile["profile"], matched_case=matched,
                   source_evidence=profile["evidence"], exogenous_hash=exogenous_hash)
    return rows


def build_bank(workers, cases):
    tasks, audits = make_tasks(cases)
    audits.to_csv(OUTPUT/"scenario_design.csv", index=False)
    path = OUTPUT/"counterfactual_bank.csv"
    if path.exists():
        bank = pd.read_csv(path)
        assert set(bank.scenario_id) == set(audits.scenario_id)
        return bank, audits
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, part in enumerate(executor.map(simulate_task, tasks, chunksize=2), 1):
            rows.extend(part)
            if i%30==0 or i==len(tasks):
                print(f"Counterfactual scenes {i}/{len(tasks)}", flush=True)
    bank = pd.DataFrame(rows)
    bank.to_csv(path, index=False)
    return bank, audits


def evaluate(bank):
    snapshots = {str(path.name):digest(path) for path in sorted(FROZEN.glob("*.joblib"))}
    assert len(snapshots)==10
    records = []
    for repeat in range(10):
        frozen = joblib.load(FROZEN/f"repeat_{repeat:02d}.joblib")
        assert frozen["term_features"] == canonical.TERM_FEATURES
        assert frozen["observable_features"] == canonical.OBSERVABLE_FEATURES
        weights = np.asarray(frozen["weights"])
        terms = bank[canonical.TERM_FEATURES].to_numpy(float)
        scores = dict(ours_three_term=terms@weights,
            without_movement=terms@(weights*[0,1,1]),
            without_occupancy=terms@(weights*[1,0,1]),
            without_context=terms@(weights*[1,1,0]),
            movement_only=terms[:,0], occupancy_only=terms[:,1], context_only=terms[:,2],
            minimax=terms.max(axis=1), nearest_car=bank.car_floor_distance_norm.to_numpy(float),
            oracle=bank.realized_total_trip_time.to_numpy(float))
        selected = {key:select_matched(bank, score, True, key) for key,score in scores.items()}
        for key,model in frozen["models"].items():
            features = canonical.TERM_FEATURES if key=="rf_terms" else canonical.OBSERVABLE_FEATURES
            x = bank[features].to_numpy(float)
            prediction = model.decision_function(x) if key=="pairwise_ltr_observable" else model.predict(x)
            selected[key] = select_matched(bank, prediction, key!="pairwise_ltr_observable", key)
        # Couple random baseline choices across spacing versions of a case.
        random_rows = []
        for scenario_id,group in bank.groupby("scenario_id", sort=False):
            case = int(group.matched_case.iloc[0])
            picks = []
            for seed in range(50):
                rng = np.random.default_rng(canonical.stable_seed(SEED,"random",repeat,case,seed))
                picks.append(int(rng.integers(0,len(group))))
            row = group.iloc[0].copy()
            for metric in ["realized_total_trip_time","realized_social_exposure"]:
                row[metric] = group.iloc[picks][metric].mean()
            row["completed"] = group.iloc[picks].completed.mean()
            random_rows.append(row)
        selected["random_50"] = pd.DataFrame(random_rows)
        for key,frame in selected.items():
            for row in frame.itertuples(index=False):
                records.append(dict(repeat=repeat, method_key=key, scenario_id=row.scenario_id,
                    matched_case=row.matched_case, layout_key=row.layout_key, profile=row.profile,
                    elevator_count=row.elevator_count, source_evidence=row.source_evidence,
                    trip_time=row.realized_total_trip_time, social_exposure=row.realized_social_exposure,
                    completed=row.completed))
        print(f"Frozen inference {repeat+1}/10; no fit calls", flush=True)
    assert snapshots == {str(path.name):digest(path) for path in sorted(FROZEN.glob("*.joblib"))}
    (OUTPUT/"frozen_model_hashes.json").write_text(json.dumps(snapshots, indent=2))
    return pd.DataFrame(records)


def select_matched(bank, scores, minimize, key):
    scored=bank.copy()
    scored["_score"]=np.asarray(scores)
    chosen=[]
    for _,group in scored.groupby("scenario_id",sort=False):
        values=group._score.to_numpy(float)
        best=values.min() if minimize else values.max()
        tied=np.flatnonzero(np.isclose(values,best,atol=1e-10,rtol=1e-10))
        # Same random tie outcome when a matched case has identical tied sets.
        rng=np.random.default_rng(canonical.stable_seed(SEED,"tie",int(group.matched_case.iloc[0]),key))
        chosen.append(group.iloc[tied[int(rng.integers(0,len(tied)))]])
    return pd.DataFrame(chosen)


def layout_shifts(rows):
    results=[]
    means=rows.groupby(["method_key","layout_key","matched_case","elevator_count","profile"])[["trip_time","social_exposure"]].mean().reset_index()
    for (key,layout),group in means[means.profile!="R"].groupby(["method_key","layout_key"]):
        cars=int(group.elevator_count.iloc[0])
        reference=means[(means.method_key==key)&(means.layout_key==f"R_{cars}cars")].set_index("matched_case")
        group=group.set_index("matched_case").sort_index()
        reference=reference.loc[group.index]
        for metric in ["trip_time","social_exposure"]:
            delta=(group[metric]-reference[metric]).to_numpy()
            rng=np.random.default_rng(canonical.stable_seed(SEED,"layout-shift",key,layout,metric))
            draws=rng.integers(0,len(delta),size=(5000,len(delta)))
            lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
            results.append(dict(method_key=key,layout_key=layout,metric=metric,
                layout_minus_matched_reference=delta.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(results)


def cluster_stats(frame, metric, rng, subtract=None):
    # First average model repeats per scene; repeated fits are not extra scenes.
    values = frame.groupby(["matched_case","scenario_id"])[metric].mean()
    if subtract is not None:
        other = subtract.groupby(["matched_case","scenario_id"])[metric].mean()
        values = values - other.reindex(values.index)
    clusters = values.groupby("matched_case").agg(["sum","count"])
    draws = rng.integers(0,len(clusters),size=(5000,len(clusters)))
    num, den = clusters["sum"].to_numpy(), clusters["count"].to_numpy()
    boots = num[draws].sum(axis=1)/den[draws].sum(axis=1)
    lo,hi = np.quantile(boots,[.025,.975])
    return float(values.mean()),float(lo),float(hi)


def summarize(rows):
    manufacturer = rows[rows.profile!="R"]
    scopes = [("all_manufacturer",manufacturer),
              ("documented_group",manufacturer[manufacturer.source_evidence=="documented_group"]),
              ("assumed_partition",manufacturer[manufacturer.source_evidence=="assumed_partition"])]
    scopes += list(rows.groupby("layout_key",sort=False))
    summaries,pairs = [],[]
    for scope,local in scopes:
        ours = local[local.method_key=="ours_three_term"]
        for key,group in local.groupby("method_key",sort=False):
            for metric in ["trip_time","social_exposure"]:
                rng = np.random.default_rng(canonical.stable_seed(SEED,scope,metric,key))
                mean,low,high = cluster_stats(group,metric,rng)
                summaries.append(dict(scope=scope,method_key=key,metric=metric,mean=mean,
                    ci_low=low,ci_high=high,matched_cases=group.matched_case.nunique(),
                    layout_scenes=group.scenario_id.nunique(),
                    repeat_std=group.groupby("repeat")[metric].mean().std(ddof=1)))
                if key!="ours_three_term":
                    mean,low,high=cluster_stats(group,metric,rng,subtract=ours)
                    pairs.append(dict(scope=scope,method_key=key,metric=metric,
                        comparator_minus_ours=mean,ci_low=low,ci_high=high))
    return pd.DataFrame(summaries),pd.DataFrame(pairs)


def figures(summary):
    plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
    base = summary[summary.scope=="all_manufacturer"]
    for ablation,stem in [(False,"policy_comparison"),(True,"term_ablation")]:
        keys = (["ours_three_term","without_movement","without_occupancy","without_context",
                 "movement_only","occupancy_only","context_only"] if ablation else
                ["ours_three_term",*LEARNED,"movement_only","occupancy_only","context_only",
                 "minimax","nearest_car","random_50","oracle"])
        local=base[(base.metric=="trip_time") & base.method_key.isin(keys)].sort_values("mean")
        fig,axes=plt.subplots(1,2,figsize=(7.16,3.75 if not ablation else 2.65),sharey=True)
        for ax,metric,label in zip(axes,["trip_time","social_exposure"],["Trip time (s)","Social exposure (s)"]):
            frame=base[base.metric==metric].set_index("method_key")
            for y,key in enumerate(local.method_key):
                row=frame.loc[key]
                ax.errorbar(row["mean"],y,xerr=[[row["mean"]-row.ci_low],[row.ci_high-row["mean"]]],
                    fmt="o",color="#729DB9" if key=="ours_three_term" else "#8EADA4",
                    markersize=4,elinewidth=.8,capsize=2)
                ax.annotate(f'{row["mean"]:.2f}',(row["mean"],y),xytext=(4,3),textcoords="offset points",fontsize=5.5)
            ax.grid(axis="x",alpha=.25)
            ax.set_xlabel(label)
            ax.margins(x=.15)
        axes[0].set_yticks(range(len(local)),[comparison.SHORT_LABELS[key] for key in local.method_key])
        axes[0].invert_yaxis()
        fig.tight_layout()
        for ext in ["pdf","png"]:fig.savefig(OUTPUT/"figures"/f"{stem}.{ext}",dpi=350,bbox_inches="tight")
        plt.close(fig)
    local=summary[(summary.metric=="trip_time") & summary.scope.str.contains("cars") & ~summary.scope.str.startswith("R_")]
    table=local.pivot(index="method_key",columns="scope",values="mean").loc[["ours_three_term",*LEARNED]]
    ref=local[local.method_key=="oracle"].set_index("scope")["mean"]
    regret=table.subtract(ref,axis=1)
    fig,ax=plt.subplots(figsize=(9.2,2.8))
    im=ax.imshow(regret.to_numpy(),cmap="YlGnBu",aspect="auto",vmin=0)
    ax.set_yticks(range(len(table)),[comparison.SHORT_LABELS[k] for k in table.index])
    ax.set_xticks(range(len(table.columns)),table.columns,rotation=35,ha="right",fontsize=6.5)
    for i in range(len(table)):
        for j in range(len(table.columns)):
            v=regret.iloc[i,j]
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=6,
                    color="white" if v>.6*regret.to_numpy().max() else "#333333")
    fig.colorbar(im,ax=ax,label="Excess trip time over oracle (s)",pad=.02)
    fig.tight_layout()
    for ext in ["pdf","png"]:fig.savefig(OUTPUT/"figures"/f"layout_breakdown.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(8,7.0))
    for ax,p in zip(axes.flat,PROFILES[:-1]):
        pitch,width=p["pitch"],p["door_width"]
        for x in [-pitch,0,pitch]:
            ax.plot([x-pitch/2,x+pitch/2],[0,0],color="#9CA4AA",lw=2)
            ax.add_patch(Rectangle((x-width/2,-.10),width,.20,color="#789CAC",zorder=3))
        ax.annotate("",(-pitch,.48),(0,.48),arrowprops=dict(arrowstyle="<->",lw=.7))
        ax.text(-pitch/2,.61,f"{pitch:.4f} m".rstrip("0"),ha="center",fontsize=8)
        ax.scatter([pitch/2],[-3],marker="*",s=40,color="#729DB9")
        # Identical metric axis limits make narrow/wide plans comparable.
        ax.set_xlim(-4.8,4.8)
        ax.set_ylim(-3.4,1.15)
        ax.set_aspect("equal")
        ax.set_title(f'{p["profile"]}: door {width:.3f} m; '+("partition assumed" if p["evidence"]=="assumed_partition" else "group drawing"),fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    for ext in ["pdf","png"]:fig.savefig(OUTPUT/"figures"/f"layout_geometries.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)


def write_report(summary,pairs,audits):
    profile_table=pd.DataFrame(PROFILES[:-1])[["profile","pitch","door_width","shaft_width","partition","evidence","counts"]]
    total=summary[summary.scope=="all_manufacturer"].pivot(index="method_key",columns="metric",values="mean").sort_values("trip_time")
    per=summary[(summary.metric=="trip_time") & summary.scope.str.contains("cars")].pivot(index="scope",columns="method_key",values="mean")[["ours_three_term",*LEARNED,"random_50","oracle"]]
    conditions=audits[audits.profile!="R"].matched_case.nunique()
    overall=total.trip_time
    group_pivot=summary[(summary.metric=="trip_time")&summary.scope.isin(["documented_group","assumed_partition"])].pivot(index="method_key",columns="scope",values="mean")
    shifts=pd.read_csv(OUTPUT/"layout_shift_vs_reference.csv")
    ours_shifts=shifts[(shifts.method_key=="ours_three_term")&(shifts.metric=="trip_time")]
    text=f"""# 厂家图纸锚定布局的冻结泛化实验

## 1. 来源与证据边界

这是**真实厂家规划图尺寸重建的几何实验**，不是已建建筑竣工图复现或实测建筑验证。未找到可公开核验、包含厅外全部尺寸的目标建筑竣工图。厂家公开产品规划图已下载至sources/，页码与计算过程保存在layout_sources.json。不能将单井道宽直接冒充门中心距，也不能将假设隔墙厚度写成实测值。

{profile_table.to_markdown(index=False,floatfmt='.4f')}

- K1、K2：KONE MonoSpace 4 Pro / 500 DX的9人/680 kg侧开门配置，分别为井道1.600 m/门0.900 m、井道1.750 m/门1.000 m，见PDF第5页。假设同朝向并排、井道间隔墙0.200 m，推得中心距1.800和1.950 m。0.200 m是本实验假设，不是图中标注。
- O1：Otis Gen2台湾版680 kg、中央对开、门0.800 m、井道2.050 m；同样以假设隔墙0.200 m重建2.250 m中心距。
- M1–M3：三菱Diamond-Trac官方单/双/三梯图及尺寸表，PDF第8–9页（印刷第13–16页）。每梯井道宽AU分别7英尺6英寸、8英尺6英寸、9英尺7英寸；相邻井道间隔在组梯图中明确为4英寸。相同朝向重复单元的中心距为AU+4英寸，得到2.3876、2.6924、3.0226 m。各配置双/三梯总宽亦与该计算相符。
- KONE指南支持最多4梯组控，因此K/O侧的2–4梯在本实验均为按单梯尺寸组装的设计重建；O1的4梯也是实验扩展，不宣称是原PDF直接画出的四梯。三菱只测试其有组梯图支撑的2、3梯。

来源：[KONE规划指南]({KONE_URL})；[Otis Gen2资料]({OTIS_URL})；[三菱组梯规格与布置图]({MITSU_URL})。

## 2. 控制变量与冻结协议

训练仍为原3梯、2.5 m中心距布局，使用frozen_layout_transfer_results_v1/models/中已保存的10套模型和权重。本脚本只load和predict，没有fit调用，没有重新搜索任何权重；测试前后模型文件SHA-256完全一致。

每种梯数独立生成40组新外部条件，共{conditions}组。相同梯数下，不同中心距严格复用电梯初始状态、乘客人数与目的地、未来到达事件、机器人起终点；只改变门几何和随布局定义的观察点横坐标。观察点仍为2、3门中点（2梯取中心），距门线3.0 m。不同梯数之间不宣称完全相同的物理条件。

15个厂家尺寸重建布局各40场，共600次几何场景执行；另有3个原2.5 m中心距参考布局各40场。**600次几何执行不是600组独立客流**，同一外部条件在多个布局中复用。每场逐一执行全部候选门，形成反事实结果。每种梯数40组中：上/下各20，低/中/高负载16/16/8，均衡/上高峰/下高峰20/10/10，出发楼层2–11各4组。

为隔离几何影响，容量9、速度0.9 m/s、楼层1–12、逐人服务和电梯运动机制均保持原实验值。宽布局来源电梯的真实额定载重更大，但本实验**只迁移其厅外几何**，并未声称完整复现那些产品。门净宽用于尺寸图，不改变当前抽象仿真的登梯吞吐量；未仿真机器人通过不同净宽门洞的局部运动学。

可见特征归一化仍用原代码，未用新布局标签调整。随机取50种子平均，Oracle仍为不可部署的反事实下界，完整消融沿用原相对权重。

## 3. 全部厂家尺寸布局汇总

{total.to_markdown(floatfmt='.3f')}

## 4. 配对耗时差异

正值表示对比模型比Ours慢。先对同场景的10套冻结模型预测结果取均值，再以matched_case为聚类单位做5,000次配对bootstrap，布局版本随同一外部条件整组抽样。该区间包含客流条件差异，不把多模型和多布局复用当成新增独立客流；不在bootstrap内重新训练模型。

{pairs[(pairs.scope=='all_manufacturer') & (pairs.metric=='trip_time') & pairs.method_key.isin(LEARNED+['random_50'])].to_markdown(index=False,floatfmt='.3f')}

## 5. 每种布局平均耗时（s）

R为原2.5 m间距在同批新条件上的参照，不是原训练数据。

{per.to_markdown(floatfmt='.3f')}

证据较强的M组与含隔墙假设的K/O组分开统计于summary.csv和paired_comparisons.csv中的documented_group与assumed_partition，不能把两类来源描述为同等的建筑实测证据。

## 6. 结论与受控几何效应

全部来源几何的Ours平均耗时为{overall['ours_three_term']:.3f} s，RF--Obs为{overall['rf_observable']:.3f} s、GBDT为{overall['gradient_boosting_observable']:.3f} s、MLP为{overall['mlp_observable']:.3f} s，随机为{overall['random_50']:.3f} s。对学习模型的比较应结合上文配对区间；均值接近不等于已证明等效。

来源证据分组汇总：

{group_pivot.to_markdown(floatfmt='.3f')}

以下是Ours在各几何下相对**同批、同梯数、同客流**2.5 m参照的配对耗时变化，正值表示新布局更慢。此表能比旧实验与新实验均值的直接相减更清楚地隔离几何效应。

{ours_shifts[['layout_key','layout_minus_matched_reference','ci_low','ci_high']].to_markdown(index=False,floatfmt='.3f')}

本批120组客流与此前旧跨布局测试的客流不同。因此，即便本次Ours与学习模型差距缩小，也不能单独归因于把门距改窄。仅使用上面的同批参照来分析门距影响。特别是2梯观察点在两门正中，到两门距离相等；缩放门距不会让第一项产生候选间差异。部分策略在若干门距下得到相同耗时，也是因为其选梯未改变、走路时间尚未跨越登梯时机边界，而非仿真没有执行。

## 7. 图

![按来源尺寸重建的几何](figures/layout_geometries.png)

![所有策略对比](figures/policy_comparison.png)

![完整消融](figures/term_ablation.png)

![分布局额外耗时](figures/layout_breakdown.png)

## 8. 适用范围

本实验可以回答原训练模型对厂家图纸锚定厅外几何的冻结迁移表现，不能替代真实建筑实测，也不能代表完整的不同容量、不同门宽吞吐量、不同轿厢布局的产品级泛化。结果按来源预先定义后全部报告，不按Ours是否领先筛选布局。
"""
    (OUTPUT/"REPORT.md").write_text(text,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--cases",type=int,default=40)
    parser.add_argument("--refresh-predictions",action="store_true")
    args=parser.parse_args()
    assert args.cases==40, "This protocol locks 40 independent conditions per car count"
    (OUTPUT/"figures").mkdir(parents=True,exist_ok=True)
    (OUTPUT/"layout_sources.json").write_text(json.dumps(PROFILES,ensure_ascii=False,indent=2),encoding="utf-8")
    bank,audits=build_bank(args.workers,args.cases)
    assert audits.groupby("matched_case").exogenous_hash.nunique().eq(1).all()
    assert bank.completed.all()
    old=pd.read_csv(ROOT/"queue_canonical_generalization_350_v1/queue_350_scene_counterfactuals.csv")
    assert set(bank.scenario_seed).isdisjoint(set(old.scenario_seed))
    predictions=OUTPUT/"selected_outcomes.csv"
    rows=pd.read_csv(predictions) if predictions.exists() and not args.refresh_predictions else evaluate(bank)
    rows.to_csv(predictions,index=False)
    layout_shifts(rows).to_csv(OUTPUT/"layout_shift_vs_reference.csv",index=False)
    summary,pairs=summarize(rows)
    summary.to_csv(OUTPUT/"summary.csv",index=False)
    pairs.to_csv(OUTPUT/"paired_comparisons.csv",index=False)
    figures(summary)
    write_report(summary,pairs,audits)
    (OUTPUT/"validation_checks.json").write_text(json.dumps({
        "geometry_scenes":audits.scenario_id.nunique(),"manufacturer_scenes":int((audits.profile!="R").sum()),
        "independent_conditions":audits.matched_case.nunique(),"layouts":audits.layout_key.nunique(),
        "matched_exogenous_states":True,"all_candidates_complete":True,"no_training_seed_overlap":True,
        "frozen_models":10,"fitted_on_new_layouts":False,"model_files_unchanged":True,
    },indent=2),encoding="utf-8")
    (OUTPUT/"source_file_hashes.json").write_text(json.dumps({
        path.name:digest(path) for path in (OUTPUT/"sources").glob("*.pdf")
    },indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
