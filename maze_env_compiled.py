# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 00:08:05 2026

@author: jonat
"""

import a_star
import time
print(a_star.__file__)
import numpy as np
from numpy.typing import NDArray
from maze_env import make_maze, plot_maze


maze, start = make_maze(n=9)

start_time = time.perf_counter()
path = a_star.a_star(maze,start)
end = time.perf_counter()
print(end-start_time)
#fig = plot_maze(maze,start, path=path)