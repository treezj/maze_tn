# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 21:18:25 2026

@author: Jonathan Meijboom
"""

import numpy as np
from numpy.typing import NDArray
import a_star
from collections import defaultdict
from maze_env import make_maze, plot_maze


def find_exit(maze: NDArray[np.bool_]):
    dimension = maze.shape[1]
    for i in range(dimension):
        if not maze[dimension-1,i]:
            return (dimension-1,i)
        if not maze[0,i]:
            return (0,i)
        if not maze[i,dimension-1]:
            return (i, dimension-1)
        if not maze[i,0]:
            return (i,0)

def valid_moves(maze:NDArray[np.bool_], position):
    moves = []
    if maze[position[0], position[1] +1]== False:
        moves.append((position[0], position[1] + 1))
    if maze[position[0], position[1] -1]== False:
        moves.append((position[0], position[1] - 1))
    if maze[position[0]+1, position[1]] == False:
        moves.append((position[0]+1, position[1]))
    if maze[position[0]-1, position[1]] == False:
        moves.append((position[0]-1, position[1]))
    return moves

maze, start = make_maze(n=6001)


def get_cost_function(goal):
    """
        Estimates the cost to the exit by summing the difference on both axes.
    """
    return lambda x: np.abs(x[1] - goal[1]) + np.abs(x[0] - goal[0])


def reconstruct_path(came_from, current):
    """
        Reconstructs the shortest path by looping over each nodein the path.
        Takes the best previous item found and ads it to the front of the path.
        Takes the list of 
    """
    total_path = [np.array([current[0], current[1]])]
    while current in came_from.keys():
        current = came_from.get(current)
        total_path.insert(0,np.array([current[0], current[1]]))
    
    return np.array(total_path)

def search(maze,start : (int, int),goal, cost_fun):
    """
        Implementation of a* algorithm, a variant of dijkstra's algorithm with a heuristic.
        It looks at all the available moves, checks which one has the lowest score and assigns a score to the next moves.
        The scores is a sum of cost_fun and the amount of moves needed to reach the tile.
        If it finds a shorter path (which shouldnt happen if the heuristic is consistent) it updates the value.
    """
    start = tuple(start)
    goal = tuple(goal)
    open_set = {start}
    came_from = {}
    
    score = defaultdict(lambda: np.inf)
    score[start] = 0
    
    f_score = defaultdict(lambda: np.inf)
    f_score[start] = cost_fun(start)
    
    while bool(open_set):
        current = None
        lowest_score = np.inf
        for location in open_set:
            if (score1:= f_score[location]) and score1 <= lowest_score:
                current = location
                lowest_score = score1
        if current == goal:
            return reconstruct_path(came_from, current)
        if current in open_set:
            open_set.remove(current)
        for move in valid_moves(maze,current):
            g_score = score[current] + 1
            if g_score < score[move]:
                came_from[move] = current
                score[move] = g_score
                f_score[move] = g_score + cost_fun(move)
                open_set.add(move)
    return False

def way_out(maze, start):
    if maze.shape[0] > 25:
        return a_star.a_star(maze,start)
    else:
        maze_exit = find_exit(maze)
        return search(maze,start, maze_exit, get_cost_function(maze_exit))
        
import time
start_time = time.perf_counter()
path = way_out(maze,start)
end = time.perf_counter()
print(end-start_time)

fig = plot_maze(maze,start, path=path)