"""Mesh selection draws its candidates from the episode's own video only."""

from dataclasses import replace

from v2d_t3.cli.build_mesh_candidates import CANDIDATES
from v2d_t3.cli.select_meshes import candidate_pool
from v2d_t3.config import load_episodes, load_paths


def test_pool_holds_only_the_episodes_own_candidates(tmp_path) -> None:
    """Candidates of the same object in another episode of the split are left out."""
    paths = replace(load_paths(), outputs_root=tmp_path)
    episodes = load_episodes()
    own, other = episodes.episodes[32], episodes.episodes[33]
    for ep in (own, other):
        folder = paths.recon_episode(ep.split, ep.episode_index) / "blue_cup" / CANDIDATES
        folder.mkdir(parents=True)
        (folder / "set0_s42.glb").write_bytes(b"")
    pool = candidate_pool(paths, own, "blue_cup")
    assert [p.parents[2].name for p in pool] == ["episode_000032"]
