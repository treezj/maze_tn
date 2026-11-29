# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 21:18:25 2026

@author: Jonathan Meijboom
"""

import numpy as np
import a_star
import time
import matplotlib.pyplot as plt
from maze_algorithms import find_exit, astar_search, get_cost_function, best_first_search, bfs_search
from maze_env import plot_maze


def way_out(maze, start, mode="astar"):
    """
        Finds the path from start to the exit of the maze.
        Returns a list with all indices on the path.
    """
    if mode == "bfs":
        return a_star.breadth_first_search(maze,start)
    if mode == "bfspy":
        maze_exit = find_exit(maze)
        return bfs_search(maze,start, maze_exit)
    if mode == "greedy":
        return a_star.best_first_search(maze,start)
    if mode == "greedypy":
        maze_exit = find_exit(maze)
        return best_first_search(maze,start, maze_exit, get_cost_function(maze_exit))
    if mode == "astar":
        return a_star.a_star(maze,start)
    if mode == "astarpy":
        maze_exit = find_exit(maze)
        return astar_search(maze,start, maze_exit, get_cost_function(maze_exit))
        
def check_path(maze,start,path):
    """
        Does a few checks on the path:
            Check whether all visited cells are not walls.
            Check whether the path starts at the starting point and ends at an exit.
            Check whether the distance straveled between two spaces is always 1.
        Returns True if the path is valid and False otherwise.
            
    """
    ## Check if the path starts at 'start'
    if not (start==path[0]).all():
        print("Path does not start at the starting point.")
        return False
    ## Find the end and check if the path ends there
    end = find_exit(maze)
    if not (end == path[-1]).all():
        print("Path does not end at the exit of the maze")
        return False
    ## Check if all visited cells are False in 'maze'
    visited_cells = maze[tuple(path.T)]
    if visited_cells.any():
        print("Visited cells that are not open spaces")
        return False
    ## We need to convert to i64 to prevent any overflow errors.
    path = np.asarray(path, dtype=np.int64)
    ## Compare the current location with the previous to see if the distance is one.
    ## For all coordinates in the path.
    previous = None
    for location in path:
        if not previous is None and not (np.abs(previous[0] - location[0]) + np.abs(previous[1] - location[1]) <= 1):
            print((np.abs(previous[0] - location[0]) + np.abs(previous[1] - location[1])))
            print(previous,location)
            print("Distance between two points is not equal to 1")
            return False
        previous = location
    return True

def profiling(maze_size, repeats, rng):
    modes = ["astar","bfs","greedy","astarpy","bfspy","greedypy"]
    total_time = {"astar":0, "bfs":0,"greedy":0,"astarpy":0, "bfspy":0,"greedypy":0}
    for _ in range(repeats):
        # Create a maze with size n
        maze, start = a_star.make_maze(maze_size,rng)
        for mode in modes:
            # Keep track of the starting time.
            s = time.perf_counter()
            # Find a path to the exit.
            way_out(maze,start, mode)
            # Check the time needed to compute the path.
            end = time.perf_counter()
            ellapsed_time = end - s
            # Check whether 
            
            total_time[mode] += ellapsed_time/repeats
    return total_time
        
    
def run_maze_solver(n,rng):
    # Create a maze with size n
    maze, start = a_star.make_maze(n,rng)
    # Keep track of the starting time.
    start_time = time.perf_counter()
    # Find a path to the exit.
    path = way_out(maze,start, "bfspy")
    # Check the time needed to compute the path.
    end = time.perf_counter()
    # Check whether 
    valid = "valid" if check_path(maze,start,path) else "invalid"
    print(f"found {valid} path in {end-start_time} seconds")
    # show the path.
    plot_maze(maze,start, path=path)
    
def time_complexity(repeats, rng):
    sizes = [11,31,71,101,201,401,701,1001]
    mean_times = {"greedy":[],"astar":[],"bfs":[],"greedypy":[],"bfspy": [], "astarpy":[]}
    for size in sizes:
        results = profiling(size, repeats, rng)
        for key,value in results.items():
            mean_times[key].append(value)
    fig, ax = plt.subplots()
    ax.plot(sizes,mean_times["greedy"], label="Best first search")
    ax.plot(sizes,mean_times["astar"], label= "A* search")
    ax.plot(sizes,mean_times["bfs"], label= "breadth first search")
    ax.plot(sizes,mean_times["greedypy"], label="Best first search (python)")
    ax.plot(sizes,mean_times["astarpy"], label= "A* search (python)")
    ax.plot(sizes,mean_times["bfspy"], label= "breadth first search (python)")
    ax.legend()
    ax.semilogy()
    fig.show()
    
    
    
##maze_size = 501
##repeats = 20
##mean_time = profiling(maze_size, repeats)
##print(f"Took an average of {mean_time:.2e} seconds on a maze of size {maze_size} with {repeats} trials")
rng = np.random.default_rng()
time_complexity(5, rng)
#run_maze_solver(1001,rng)