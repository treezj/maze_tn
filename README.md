## Maze solver algorithm
Implementations of 3 algorithms are used in this project.
- Breadth-first-search algorithm (Slowest, Finds optimal path)
- A* algorithm (Faster, uses Manhattan distance, also finds optimal path)
- Best-first-search algorithm (Fastest, but might not find the shortest path)
implementations are written in both python and rust with pyo3 and maturin.
includes profiling code to look at the time complexity of the algorithms.

## Usage
Run build.py to install the rust package and run maze_solver.py run the main code.
