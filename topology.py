# topology.py

import networkx as nx
import random
from typing import List, Dict, Any


class BaseTopology:
    name = "base"

    def __init__(self, n_agents: int, seed: int = 42):
        self.n_agents = n_agents
        self.seed = seed
        self.G = self._build()

    def _build(self) -> nx.Graph:
        raise NotImplementedError

    def neighbors(self, agent_id: int) -> List[int]:
        """Who can agent_id receive messages from this round?"""
        return list(self.G.neighbors(agent_id))

    def stats(self) -> Dict[str, Any]:
        G = self.G
        return {
            "name":            self.name,
            "edges":           G.number_of_edges(),
            "avg_clustering":  round(nx.average_clustering(G), 3),
            "avg_path_length": round(nx.average_shortest_path_length(G), 3),
        }


class RingTopology(BaseTopology):
    """
    Each agent only sees its 2 immediate neighbors.
    = Watts-Strogatz with p=0 (zero rewiring).
    Paper calls this 'Sparse'. Low token cost, slow info spread.
    """
    name = "sparse_ring"

    def _build(self):
        return nx.watts_strogatz_graph(
            n=self.n_agents, k=2, p=0, seed=self.seed
        )


class FullyConnectedTopology(BaseTopology):
    """
    Every agent sees every other agent every round.
    Paper's 'Fully-connected' baseline. Highest token cost.
    Can amplify errors because one wrong agent affects everyone.
    """
    name = "fully_connected"

    def _build(self):
        return nx.complete_graph(self.n_agents)


class RandomTopology(BaseTopology):
    """
    Edges are resampled randomly at every debate round.
    Paper's 'Rand' baseline. Highest accuracy but unstable
    consensus — causes the oscillations in Figure 3.
    IMPORTANT: call resample() at the start of each round.
    """
    name = "random"

    def _build(self):
        return self._sample_graph()

    def _sample_graph(self) -> nx.Graph:
        rng = random.Random()          # no seed = fresh sample each call
        G = nx.Graph()
        G.add_nodes_from(range(self.n_agents))

        # Match edge density of SmallWorldTopology for fair comparison
        target_edges = self.n_agents * 2
        all_pairs = [
            (i, j)
            for i in range(self.n_agents)
            for j in range(i + 1, self.n_agents)
        ]
        chosen = rng.sample(all_pairs, min(target_edges, len(all_pairs)))
        G.add_edges_from(chosen)

        # Guarantee full connectivity — isolated agents can't debate
        components = list(nx.connected_components(G))
        for i in range(len(components) - 1):
            u = list(components[i])[0]
            v = list(components[i + 1])[0]
            G.add_edge(u, v)

        return G

    def resample(self):
        """Must be called at the start of every new debate round."""
        self.G = self._sample_graph()


class SmallWorldTopology(BaseTopology):
    """
    Watts-Strogatz small-world graph.
    The paper's proposed topology (Sections 1–3).

    How it works:
      1. Start with a ring where each node connects to k nearest neighbors
      2. With probability p, rewire each edge to a random distant node
      3. Those rewired edges become the 'shortcuts' (orange in the diagram)

    k: neighbor count before rewiring. Default = n_agents // 2
    p: rewiring probability. Paper uses ~0.3
    """
    name = "small_world"

    def __init__(self, n_agents: int, k: int = None, p: float = 0.3, seed: int = 42):
        self.k = k if k is not None else max(2, n_agents // 2)
        self.p = p
        super().__init__(n_agents, seed)

    def _build(self):
        return nx.watts_strogatz_graph(
            n=self.n_agents, k=self.k, p=self.p, seed=self.seed
        )


def get_all_topologies(n_agents: int = 8, seed: int = 42) -> Dict[str, BaseTopology]:
    """Factory: returns all four topologies in a dict, ready to use."""
    return {
        "sparse":          RingTopology(n_agents, seed),
        "random":          RandomTopology(n_agents, seed),
        "small_world":     SmallWorldTopology(n_agents, seed=seed),
        "fully_connected": FullyConnectedTopology(n_agents, seed),
    }