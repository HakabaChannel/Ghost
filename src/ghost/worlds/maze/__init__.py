"""2D Grid Geodesic MazeWorld package."""

from ghost.worlds.maze.topology import MazeParams, MazeTopology, build_maze_topology
from ghost.worlds.maze.world import MazeWorld

__all__ = [
    "MazeParams",
    "MazeTopology",
    "MazeWorld",
    "build_maze_topology",
]
