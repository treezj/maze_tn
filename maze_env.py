# -*- coding: utf-8 -*-
"""
j.s.kanger Oct 2026
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Tuple, List, Protocol, Optional
from numpy.typing import NDArray


"""
Module for creating and plotting a maze.
functions:

def make_maze(n:int, seed:int|None=None, loop_probability: float = 0.1) -> Tuple[Maze,Loc]:

    Function that generates a maze based on recursive division algorithm
    The maze starts at a point closest to the center that is no wall
    The maze has an exit(s) on one of the four borders

    Arguments: 
    n: Int          specifying the maze size
                    The maze is square with dimension n x n,
                    n  must be uneven and at least 7!

    seed: Int or None (default: None)
                    seed for the random generator. Provide value to reproduce
                    the same maze for testing

    loop_probability: float (default: 0.1)
                    the probability that a wall between two open cells is deleted
                    to make loops.     

    Returns: maze      The maze is defined as a 2D numpy array of booleans,
                    where walls are indicated with True (1) value and open
                    space with a False (0) value.
            start   Tuple of two integers specifying the row and column
                    indices of the starting location in the maze.


def plot_maze(maze:Maze, loc:Loc, path:Optional[Path]=None, fig:Optional[Figure]=None, **kwargs) -> Figure:
    
    Plots the maze a_maze on a grid and plots the path as a blue line on top
    of it begin- and endpoint are indicated with red and green dot respectively
    
    maze:   square 2D numpy array of Booleans.
    loc:    tuple of 2 integers with the row and column index of the mouse
            location.
    path:   2D numpy array of N rows and 2 columns, in which each row
            contains the row and column index of consecutive positions in
            the maze that together form the way out of the maze.

    returns:
             instance of a matplotlib figure
    
    
"""

# type defintions
Maze = NDArray[np.bool_]
Path = NDArray[np.int_]
Loc = NDArray[np.int_]
State = Tuple[Tuple[int, int], bool]

# constants
MARKER = ('D')
MARKERCOLOR = 'r'


def plot_maze(maze:Maze, loc:Loc, path:Optional[Path]=None, fig:Optional[Figure]=None, **kwargs) -> Figure:
    """
    Plots the maze a_maze on a grid and plots the path as a blue line on top
    of it begin- and endpoint are indicated with red and green dot respectively
    
    maze:   square 2D numpy array of Booleans.
    loc:    tuple of 2 integers with the row and column index of the mouse
            location.
    path:   2D numpy array of N rows and 2 columns, in which each row
            contains the row and column index of consecutive positions in
            the maze that together form the way out of the maze.

    returns:
             instance of a matplotlib figure
    """

    fig_: Figure

    
    if fig is None:
        # create the figure for the first time
        fig_, ax = plt.subplots(**kwargs)
        plt.cla()
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.xaxis.set_label_position('top')
        ax.tick_params(labeltop=True)
        ax.tick_params(top=True)
        ax.tick_params(labelbottom=False)
        ax.tick_params(bottom=False)

        # plotting of the maze
        plt.imshow(maze, aspect='equal', cmap='Greens')
        N = len(maze)
        plt.xlim([-0.5, N - 0.5])  # skip half of the boundaries
        plt.ylim([-0.5, N - 0.5])  # idem
        plt.xlabel('Column number')
        plt.ylabel('Row number')
        plt.gca().invert_yaxis()  # invert to start at top to get row number right

        ax.plot(loc[1], loc[0], marker=MARKER, color=MARKERCOLOR)
        plt.show(block=False)

    else:  
        # use provided figure
        fig_ = fig
        ax = fig_.gca()

    
    # plot start location if provided
    if loc is not None:
        # Note x and y are flipped to match row and column of the maze.
        fig_.gca().lines[0].set_data([loc[1]], [loc[0]])
        fig_.gca().lines[0].set_marker(MARKER)

    # if a path is provided, plot it as an overlay
    if path is not None:
        # Note x and y are flipped to match row and column of the maze.
        plt.plot(path[:, 1], path[:, 0], 'xkcd:bright blue', linewidth=2)
    
    fig_.canvas.draw()
    fig_.canvas.flush_events()
    
    
    return fig_
    


def make_maze(n:int, seed:int|None=None, loop_probability: float = 0.1) -> Tuple[Maze,Loc]:
    """
    Function that generates a maze based on recursive division algorithm
    The maze starts at a point closest to the center that is no wall
    The maze has an exit(s) on one of the four borders

    Arguments: 
    n: Int          specifying the maze size
                    The maze is square with dimension n x n,
                    n  must be uneven and at least 7!

    seed: Int or None (default: None)
                    seed for the random generator. Provide value to reproduce
                    the same maze for testing

    loop_probability: float (default: 0.1)
                    the probability that a wall between two open cells is deleted
                    to make loops.     

    Returns: maze      The maze is defined as a 2D numpy array of booleans,
                    where walls are indicated with True (1) value and open
                    space with a False (0) value.
            start   Tuple of two integers specifying the row and column
                    indices of the starting location in the maze.

    """


    
    def make_exit(maze):
        """
        Make a hole in the surrounding wall of maze A at random but only where
        there is a path behind it. Changes the maze in place.
        """
        def index(s):
            """"returns a random index where s is not equal to zero"""
            candidates = np.flatnonzero(~s)
            return rng.choice(candidates)

        side = rng.integers(low=0, high=4)
        if side == 0: maze[index(maze[:,1]), 0] = False
        elif side == 1: maze[index(maze[:,-2]), -1] = False
        elif side == 2: maze[0, index(maze[1,:])] = False
        else: maze[-1, index(maze[-2,:])] = False

        return

    def split_maze(maze:Maze):
        """
        Recursive subfunction that splits the maze in two random sections
        and opens the wall in one place
        walls are always placed on even indices of the matrix and
        openings always on the uneven indices.
        """

        ydim, xdim = maze.shape

        # if maze is too small to split: return
        if (xdim < 3) or (ydim < 3):
            return

        # if xdim larger than ydim split vertical and split submazes
        if xdim >= ydim:
            xsplit = 1 + 2 * rng.integers(low=0, high=int((xdim - 1)/2))
            pos = 2 * rng.integers(low=0, high=int((ydim + 1)/2))
            maze[:, xsplit] = True
            maze[pos, xsplit] = False
            split_maze(maze[:, 0:xsplit])
            split_maze(maze[:, xsplit + 1:xdim])

        # else split horizontal and split submazes
        else:
            ysplit = 1 + 2 * rng.integers(low=0, high=int((ydim - 1)/2))
            pos = 2 * rng.integers(low=0, high=int((xdim + 1)/2))
            maze[ysplit, :] = True
            maze[ysplit, pos] = False
            split_maze(maze[0:ysplit, :])
            split_maze(maze[ysplit + 1:ydim, :])

        return

    def delete_walls(maze:Maze, epsilon:float):
        """remove walls at random with a probability of epsilon"""
        ydim, xdim = maze.shape
        
        for r in range(1, ydim - 1):
            for c in range(1, xdim - 1):
                if (
                    maze[r, c] == True
                    and (
                        (not maze[r-1, c] and not maze[r+1, c])
                        or
                        (not maze[r, c-1] and not maze[r, c+1])
                    )
                ):
                    if rng.uniform() < epsilon:
                        maze[r, c] = False
                        
    def get_start_location(maze:Maze):
        """
        Determine starting point in the maze. Default is center if this is a wall choose from
        surrounding cells
        """

        c = round((n - 1)/2)  # index of center row and column
        if not maze[c, c]:
            start = (c, c) 
        else:
            free_locations = list(zip(*np.where(maze[c - 1:c + 2, c - 1:c + 2]==False)))
            free_locations = [(loc[0]+c-1, loc[1]+c-1) for loc in free_locations]  # correct for offset
            choice = rng.integers(low=0, high=len(free_locations))
            start = free_locations[choice]
        return np.array(start)


    # check for non-valid values of n
    if np.mod(n, 2) == 0:
        raise ValueError('dimension of maze must be uneven')
    if n <= 5:
        raise ValueError('dimension of maze must be larger than 5')
    if not 0.0 <= loop_probability <= 0.2:
        raise ValueError("loop_probability must be between 0 and 0.2")

    # initialize parameters
    rng = np.random.default_rng(seed)    

    # make an empty maze surrounded by walls of dimensions n x n
    maze = np.ones((n, n), dtype=bool)
    maze[1:-1, 1:-1] = np.zeros((n - 2, n - 2), dtype=bool)

    # create walls in the empty maze
    split_maze(maze[1:-1, 1:-1])

    # remove at random some walls to create loops if required
    if loop_probability != 0.0:
        delete_walls(maze, epsilon=loop_probability)
    
    # create the exits to the maze at random sides
    make_exit(maze)

    # get the start location
    start = get_start_location(maze)

    return maze, start

