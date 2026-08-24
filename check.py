from topology2 import get_all_topologies, RandomTopology

topologies = get_all_topologies(n_agents=8)

# ── Stats table ──────────────────────────────────────────────────
print(f"{'Topology':<20} {'Edges':>6} {'Clustering':>12} {'Path Len':>10}")
print("─" * 54)
for name, topo in topologies.items():
    s = topo.stats()
    print(f"{s['name']:<20} {s['edges']:>6} "
          f"{s['avg_clustering']:>12.3f} {s['avg_path_length']:>10.3f}")

# ── Who does agent 0 talk to? ────────────────────────────────────
print("\nAgent 0's neighbors:")
for name, topo in topologies.items():
    print(f"  {name:<20}: {topo.neighbors(0)}")

# ── Random topology changes every round ─────────────────────────
print("\nRandom topology resampling across 3 rounds:")
rand = RandomTopology(n_agents=8)
for r in range(1, 4):
    rand.resample()
    print(f"  Round {r}: agent 0 sees agents {rand.neighbors(0)}")