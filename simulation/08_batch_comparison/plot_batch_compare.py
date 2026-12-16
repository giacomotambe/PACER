"""Tabelle e grafici di confronto HARD vs SOFT su molte missioni indipendenti
(results/mpc_batch_compare.json, experiment/mpc_batch_compare.py). Codice
NUOVO. -> figures/batch_compare_*.png, results/batch_compare_table.md
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
percorsi.cartella_di(__file__)
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

data = json.load(open("results/mpc_batch_compare.json"))
runs = data["runs"]
hard = [r for r in runs if r["controller"] == "hard"]
soft = [r for r in runs if r["controller"] == "soft"]
seeds = data["mission_seeds"]
assert len(hard) == len(soft) == len(seeds)

# ---------- tabella aggregata ----------
def agg(rs, key):
    v = np.array([r[key] for r in rs], dtype=float)
    return v


def status_frac(rs, name):
    tot = sum(sum(r["status_counts"].values()) for r in rs)
    n = sum(r["status_counts"].get(name, 0) for r in rs)
    return n / tot if tot else float("nan")


rows = []
for label, rs in [("hard (vincolo rigido)", hard), ("soft (costo gaussiano)", soft)]:
    n_reached = sum(1 for r in rs if r["reached_goal"])
    dist = agg(rs, "min_real_dist_overall")
    t_mission = agg(rs, "mission_time_s")
    n_steps = agg(rs, "n_steps")
    rows.append({
        "metodo": label, "n_run": len(rs), "goal_raggiunto": f"{n_reached}/{len(rs)}",
        "dist_min_media": dist.mean(), "dist_min_mediana": np.median(dist),
        "dist_min_p05": np.percentile(dist, 5), "dist_min_min": dist.min(),
        "tempo_medio_s": t_mission.mean(), "tempo_mediano_s": np.median(t_mission),
        "cicli_medi": n_steps.mean(),
    })

with open("results/batch_compare_table.md", "w") as f:
    f.write(f"# Confronto HARD vs SOFT — {len(seeds)} scene pedonali indipendenti "
            f"(stesso A/B, stessa calibrazione TUPAC, seed pedoni {seeds[0]}-{seeds[-1]})\n\n")
    f.write("| metodo | run | goal raggiunto | dist. min. media [m] | dist. min. mediana [m] | "
            "dist. min. p05 [m] | dist. min. assoluta [m] | tempo medio [s] | tempo mediano [s] | "
            "cicli medi |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['metodo']} | {r['n_run']} | {r['goal_raggiunto']} | "
                f"{r['dist_min_media']:.3f} | {r['dist_min_mediana']:.3f} | "
                f"{r['dist_min_p05']:.3f} | {r['dist_min_min']:.3f} | "
                f"{r['tempo_medio_s']:.2f} | {r['tempo_mediano_s']:.2f} | {r['cicli_medi']:.1f} |\n")

    f.write("\n## Esiti dei cicli (frazione sul totale dei cicli, tutte le run)\n\n")
    f.write("| metodo | optimal | fallback_stop | infeasible | suboptimal | stopped |\n")
    f.write("|---|---|---|---|---|---|\n")
    for label, rs in [("hard", hard), ("soft", soft)]:
        vals = [status_frac(rs, k) for k in ("optimal", "fallback_stop", "infeasible",
                                                "suboptimal", "stopped")]
        f.write(f"| {label} | " + " | ".join(f"{v:.1%}" if np.isfinite(v) else "—" for v in vals) + " |\n")

    f.write("\n## Confronto appaiato per scena (stesso seed pedoni per hard e soft)\n\n")
    f.write("| seed | dist. min. hard [m] | dist. min. soft [m] | differenza (soft-hard) | "
            "tempo hard [s] | tempo soft [s] |\n")
    f.write("|---|---|---|---|---|---|\n")
    for i, sd in enumerate(seeds):
        dh, ds = hard[i]["min_real_dist_overall"], soft[i]["min_real_dist_overall"]
        f.write(f"| {sd} | {dh:.2f} | {ds:.2f} | {ds-dh:+.2f} | "
                f"{hard[i]['mission_time_s']:.1f} | {soft[i]['mission_time_s']:.1f} |\n")

print("scritto results/batch_compare_table.md")
for r in rows:
    print(r)

# ---------- grafici ----------
dist_h, dist_s = agg(hard, "min_real_dist_overall"), agg(soft, "min_real_dist_overall")
t_h, t_s = agg(hard, "mission_time_s"), agg(soft, "mission_time_s")

fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))

ax = axes[0, 0]
bp = ax.boxplot([dist_h, dist_s], tick_labels=["hard", "soft"], patch_artist=True, widths=0.5)
for patch, c in zip(bp["boxes"], ["#1f77b4", "#d62728"]):
    patch.set_facecolor(c); patch.set_alpha(0.4)
for i, d in enumerate([dist_h, dist_s]):
    ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(0).uniform(-0.08, 0.08, len(d)),
               d, s=14, color="k", alpha=0.5, zorder=3)
ax.set_ylabel("distanza reale minima [m]")
ax.set_title("Distanza minima robot-pedone per missione")
ax.grid(alpha=0.3, axis="y")

ax = axes[0, 1]
bp = ax.boxplot([t_h, t_s], tick_labels=["hard", "soft"], patch_artist=True, widths=0.5)
for patch, c in zip(bp["boxes"], ["#1f77b4", "#d62728"]):
    patch.set_facecolor(c); patch.set_alpha(0.4)
for i, d in enumerate([t_h, t_s]):
    ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(1).uniform(-0.08, 0.08, len(d)),
               d, s=14, color="k", alpha=0.5, zorder=3)
ax.set_ylabel("durata missione [s]")
ax.set_title("Durata missione")
ax.grid(alpha=0.3, axis="y")

ax = axes[1, 0]
lo, hi = min(dist_h.min(), dist_s.min()) - 0.1, max(dist_h.max(), dist_s.max()) + 0.1
ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6, label="parità")
ax.scatter(dist_h, dist_s, s=28, c="#2ca02c", edgecolor="k", linewidth=0.4, zorder=3)
for i, sd in enumerate(seeds):
    ax.annotate(str(sd), (dist_h[i], dist_s[i]), fontsize=6, alpha=0.6,
                xytext=(2, 2), textcoords="offset points")
ax.set_xlabel("dist. min. hard [m]"); ax.set_ylabel("dist. min. soft [m]")
ax.set_title("Confronto appaiato per scena (stesso seed pedoni)")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1, 1]
names = ["optimal", "fallback_stop", "infeasible", "suboptimal", "stopped"]
colors = {"optimal": "#2ca02c", "fallback_stop": "#ff7f0e", "infeasible": "#d62728",
          "suboptimal": "#bcbd22", "stopped": "#9467bd"}
x = np.arange(2)
bottoms = np.zeros(2)
for name in names:
    vals = np.array([status_frac(hard, name), status_frac(soft, name)])
    vals = np.nan_to_num(vals)
    if vals.sum() == 0:
        continue
    ax.bar(x, vals, bottom=bottoms, label=name, color=colors[name], width=0.55)
    bottoms += vals
ax.set_xticks(x); ax.set_xticklabels(["hard", "soft"])
ax.set_ylabel("frazione cicli")
ax.set_title("Esito dei cicli di controllo (tutte le run)")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
ax.grid(alpha=0.3, axis="y")

fig.suptitle(f"HARD vs SOFT — {len(seeds)} scene pedonali indipendenti, stesso A→B, "
             "stessa calibrazione TUPAC (seed pedoni variabile)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("figures/batch_compare.png", dpi=140)
print("salvato figures/batch_compare.png")

# ECDF della distanza minima
fig2, ax2 = plt.subplots(figsize=(7, 5.5))
for d, label, c in [(dist_h, "hard", "#1f77b4"), (dist_s, "soft", "#d62728")]:
    xs = np.sort(d)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax2.step(xs, ys, where="post", label=label, color=c, lw=2)
ax2.set_xlabel("distanza reale minima [m]")
ax2.set_ylabel("frazione di missioni con dist. min. <= x")
ax2.set_title("Distribuzione cumulata (ECDF) della distanza minima")
ax2.legend(); ax2.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig("figures/batch_compare_ecdf.png", dpi=140)
print("salvato figures/batch_compare_ecdf.png")
