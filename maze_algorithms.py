# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 20:49:39 2026

@author: jonat
"""
import numpy as np
from numpy.typing import NDArray
from collections import defaultdict, deque
from queue import PriorityQueue

def astar_search(maze,start : (int, int),goal, cost_fun):
    """
        Implementation of a* algorithm, a generalization of dijkstra's algorithm with a heuristic.
        It looks at all the available moves, checks which one has the lowest score and assigns a score to the next moves.
        The scores is a sum of cost_fun and the amount of moves needed to reach the tile.
        If it finds a shorter path (which shouldnt happen if the heuristic is consistent) it updates the value.
    """
    start = tuple(start)
    goal = tuple(goal)
    open_queue = PriorityQueue() 
    open_queue.put((0,start))
    came_from = {}
    
    score = defaultdict(lambda: np.inf)
    score[start] = 0
    

    
    while not open_queue.empty():
        prio, current = open_queue.get()
        if current == goal:
            return reconstruct_path(came_from, current)
        cur_score = score[current]
        for move in valid_moves(maze,current):
            g_score =  cur_score + 1
            if g_score < score[move]:
                came_from[move] = current
                score[move] = g_score
                open_queue.put((g_score + cost_fun(move), move))
    return False

def bfs_search(maze, start : (int, int), goal):
    """
        Implentation of bfs search, it grows outward layer by layer using a queue until it finds the exit.
    """
    start = tuple(start)
    goal = tuple(goal)
    open_queue = deque()
    open_queue.append(start)
    came_from = {}

    score = defaultdict(lambda: np.inf)
    score[start] = 0
    

    while next_tile := open_queue.popleft():

        if next_tile == goal:
            return reconstruct_path(came_from, next_tile)
        for move in valid_moves(maze,next_tile):
            g_score = score[next_tile] + 1
            if g_score < score[move]:
                came_from[move] = next_tile
                score[move] = g_score
                open_queue.append(move)
    return False

def best_first_search(maze,start : (int, int),goal, cost_fun):
    """
        Implementation of best first search.
        A gready algorithm that considers the next move based only on how promising it seems.
        sorts by lowest cost_fun.
    """
    start = tuple(start)
    goal = tuple(goal)
    open_queue = PriorityQueue() 
    open_queue.put((cost_fun(start),start))
    came_from = {}
    
    visited = {start}
    

    
    while not open_queue.empty():
        prio, current = open_queue.get()
        if current == goal:
            return reconstruct_path(came_from, current)
        for move in valid_moves(maze,current):
            if move not in visited:
                came_from[move] = current
                open_queue.put((cost_fun(move), move))
                visited.add(move)
    return False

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

def valid_moves(maze:NDArray[np.bool_], position):
    """
        Finds the valid moves by checking if the value at the coordinates up,down,left and right are walls.
        Returns a list of all available moves.
    """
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


def find_exit(maze: NDArray[np.bool_]):
    """
        There is always 1 valid exit at the border of the maze.
        Itterates over all borders and returns the coordinate that is not a wall.
    """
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