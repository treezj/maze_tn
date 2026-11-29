use pyo3::prelude::*;

/// A Python module implemented in Rust.
#[pymodule]
mod a_star {
    use super::*;
    use numpy::{
        IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods,
        ndarray::{Array2, ArrayViewMut2, s},
        random::BitGenerator,
    };
    use pyo3::exceptions::PyValueError;
    use std::{
        cmp::Reverse,
        collections::{HashMap, HashSet, VecDeque},
        ops::BitAnd,
    };

    #[pyfunction]
    fn a_star<'py>(
        py: Python<'py>,
        maze: numpy::PyReadonlyArray2<bool>,
        start: numpy::PyReadonlyArray1<i64>,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let start = (
            *start
                .get(0)
                .ok_or_else(|| PyValueError::new_err("No start coordinate"))? as usize,
            *start
                .get(1)
                .ok_or_else(|| PyValueError::new_err("No start coordinate"))? as usize,
        );
        let exit = find_exit(&maze).ok_or_else(|| PyValueError::new_err("No exit found"))?;
        if maze.get(start).copied().unwrap_or(true) {
            return Err(PyValueError::new_err("Invalid starting position"));
        }
        let mut open_set = priority_queue::PriorityQueue::new();
        open_set.push(start, Reverse(cost_fun(start, &exit)));
        let mut came_from: HashMap<(usize, usize), (usize, usize)> = HashMap::new();

        let mut g_score = HashMap::new();
        g_score.insert(start, 0);

        while let Some((current, _priority)) = open_set.pop() {
            if current == exit {
                return Ok(reconstruct_path(py, came_from, current));
            }
            let current_g = g_score[&current];
            for neighbor in valid_moves(&maze, &current) {
                let g_score_neighbor = current_g + 1;
                if g_score
                    .get(&neighbor)
                    .is_none_or(|past| *past > g_score_neighbor)
                {
                    g_score.insert(neighbor, g_score_neighbor);
                    came_from.insert(neighbor, current);

                    let f = g_score_neighbor + cost_fun(neighbor, &exit);

                    open_set.push(neighbor, Reverse(f));
                }
            }
        }
        Err(PyValueError::new_err(format!(
            "No path found. Start: {:?}, Exit: {:?}, Reachable cells: {}",
            start,
            exit,
            g_score.len()
        )))
    }
    #[pyfunction]
    fn breadth_first_search<'py>(
        py: Python<'py>,
        maze: numpy::PyReadonlyArray2<bool>,
        start: numpy::PyReadonlyArray1<i64>,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let start = (
            *start
                .get(0)
                .ok_or_else(|| PyValueError::new_err("No start coordinate"))? as usize,
            *start
                .get(1)
                .ok_or_else(|| PyValueError::new_err("No start coordinate"))? as usize,
        );
        let exit = find_exit(&maze).ok_or_else(|| PyValueError::new_err("No exit found"))?;
        if maze.get(start).copied().unwrap_or(true) {
            return Err(PyValueError::new_err("Invalid starting position"));
        }
        let dim = maze.shape()[0];
        let mut cell_queue = VecDeque::with_capacity(dim);
        cell_queue.push_back(start);
        let mut came_from: HashMap<(usize, usize), (usize, usize)> =
            HashMap::with_capacity(dim * dim);
        came_from.insert(start, start);
        while let Some(cell) = cell_queue.pop_front() {
            if cell == exit {
                return Ok(reconstruct_path(py, came_from, cell));
            }
            let neighbors = valid_moves(&maze, &cell);
            for neighbor in neighbors {
                if came_from.contains_key(&neighbor) {
                    continue;
                }
                came_from.insert(neighbor, cell);
                cell_queue.push_back(neighbor);
            }
        }
        Err(PyValueError::new_err(format!(
            "No path found. Start: {:?}, Exit: {:?}",
            start, exit
        )))
    }

    #[pyfunction]
    fn best_first_search<'py>(
        py: Python<'py>,
        maze: numpy::PyReadonlyArray2<bool>,
        start: numpy::PyReadonlyArray1<i64>,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let start = (
            *start
                .get(0)
                .ok_or_else(|| PyValueError::new_err("No start coordinate"))? as usize,
            *start
                .get(1)
                .ok_or_else(|| PyValueError::new_err("No start coordinate"))? as usize,
        );
        let exit = find_exit(&maze).ok_or_else(|| PyValueError::new_err("No exit found"))?;
        if maze.get(start).copied().unwrap_or(true) {
            return Err(PyValueError::new_err("Invalid starting position"));
        }
        let mut open_set = priority_queue::PriorityQueue::new();
        open_set.push(start, Reverse(cost_fun(start, &exit)));
        let mut came_from: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        came_from.insert(start, start);

        while let Some((cell, _)) = open_set.pop() {
            if cell == exit {
                return Ok(reconstruct_path(py, came_from, cell));
            }
            for neighbor in valid_moves(&maze, &cell) {
                if !came_from.contains_key(&neighbor) {
                    came_from.insert(neighbor, cell);
                    let f = cost_fun(neighbor, &exit);
                    open_set.push(neighbor, Reverse(f));
                }
            }
        }
        Err(PyValueError::new_err(format!(
            "No path found. Start: {:?}, Exit: {:?}",
            start, exit
        )))
    }

    fn reconstruct_path(
        py: Python<'_>,
        came_from: HashMap<(usize, usize), (usize, usize)>,
        current: (usize, usize),
    ) -> Bound<'_, PyArray2<usize>> {
        let mut total_path = Vec::from([current]);
        let mut location = current;
        while let Some(&previous) = came_from.get(&location) {
            if previous == location {
                break;
            }
            location = previous;
            total_path.push(location);
        }
        total_path.reverse();
        let array = Array2::from_shape_vec(
            (total_path.len(), 2),
            total_path.into_iter().flat_map(|(x, y)| [x, y]).collect(),
        )
        .unwrap();

        array.into_pyarray(py)
    }

    fn valid_moves(
        maze: &numpy::PyReadonlyArray2<bool>,
        coordinate: &(usize, usize),
    ) -> Vec<(usize, usize)> {
        let mut result = Vec::new();
        let (row, col) = *coordinate;

        // Right
        if let Some(c) = col.checked_add(1)
            && let Some(val) = maze.get((row, c))
            && !*val
        {
            result.push((row, c));
        }

        // Left
        if let Some(c) = col.checked_sub(1)
            && let Some(val) = maze.get((row, c))
            && !*val
        {
            result.push((row, c));
        }

        // Down
        if let Some(r) = row.checked_add(1)
            && let Some(val) = maze.get((r, col))
            && !*val
        {
            result.push((r, col));
        }

        // Up
        if let Some(r) = row.checked_sub(1)
            && let Some(val) = maze.get((r, col))
            && !*val
        {
            result.push((r, col));
        }

        result
    }

    fn cost_fun(location: (usize, usize), exit: &(usize, usize)) -> usize {
        location.0.abs_diff(exit.0) + location.1.abs_diff(exit.1)
    }

    fn find_exit(maze: &numpy::PyReadonlyArray2<bool>) -> Option<(usize, usize)> {
        let shape = maze.shape();
        let rows = shape[0];
        let cols = shape[1];

        if rows == 0 || cols == 0 {
            return None;
        }

        // Top and bottom borders
        for col in 0..cols {
            if !*maze.get((0, col)).unwrap_or(&true) {
                return Some((0, col));
            }

            if !*maze.get((rows - 1, col)).unwrap_or(&true) {
                return Some((rows - 1, col));
            }
        }

        // Left and right borders
        for row in 0..rows {
            if !*maze.get((row, 0)).unwrap_or(&true) {
                return Some((row, 0));
            }

            if !*maze.get((row, cols - 1)).unwrap_or(&true) {
                return Some((row, cols - 1));
            }
        }

        None
    }

    #[pyfunction]
    fn make_maze<'py>(
        py: Python<'py>,
        n: usize,
        rng: &Bound<'_, PyAny>,
    ) -> PyResult<(Bound<'py, PyArray2<bool>>, Bound<'py, PyArray1<i64>>)> {
        if n & 1 != 1 || n <= 5 {
            return Err(PyValueError::new_err("Size must be odd and above 5"));
        }
        let maze = PyArray2::<bool>::zeros(py, [n, n], false);

        let mut maze_view = maze.readwrite();
        let mut array = maze_view.as_array_mut();

        for i in 0..n {
            array[[i, 0]] = true;
            array[[i, n - 1]] = true;
            array[[0, i]] = true;
            array[[n - 1, i]] = true;
        }
        {
            let mut interior = array.slice_mut(s![1..n - 1, 1..n - 1]);
            split_maze_inner(&mut interior, rng)?;
        }
        delete_walls(&mut array, rng, 0.1)?;
        make_exit(&mut array, rng)?;
        let start = get_start_location(py, &mut array, rng)?;
        return Ok((maze, start));
    }
    fn split_maze_inner(maze: &mut ArrayViewMut2<bool>, rng: &Bound<'_, PyAny>) -> PyResult<()> {
        // Each entry represents (y_start, y_end, x_start, x_end)
        let mut stack = vec![(0, maze.nrows(), 0, maze.ncols())];

        while let Some((y0, y1, x0, x1)) = stack.pop() {
            let ydim = y1 - y0;
            let xdim = x1 - x0;

            if xdim < 3 || ydim < 3 {
                continue;
            }

            if xdim >= ydim {
                // Vertical split

                let random_x = rng
                    .call_method1("integers", (0, (xdim - 1) / 2))?
                    .extract::<usize>()?;

                let random_y = rng
                    .call_method1("integers", (0, (ydim + 1) / 2))?
                    .extract::<usize>()?;

                let xsplit = x0 + 1 + 2 * random_x;
                let pos = y0 + 2 * random_y;

                for y in y0..y1 {
                    maze[[y, xsplit]] = true;
                }

                maze[[pos, xsplit]] = false;

                // Push right first, so left is processed first
                stack.push((y0, y1, xsplit + 1, x1));
                stack.push((y0, y1, x0, xsplit));
            } else {
                // Horizontal split

                let random_y = rng
                    .call_method1("integers", (0, (ydim - 1) / 2))?
                    .extract::<usize>()?;

                let random_x = rng
                    .call_method1("integers", (0, (xdim + 1) / 2))?
                    .extract::<usize>()?;

                let ysplit = y0 + 1 + 2 * random_y;
                let pos = x0 + 2 * random_x;

                for x in x0..x1 {
                    maze[[ysplit, x]] = true;
                }

                maze[[ysplit, pos]] = false;

                stack.push((ysplit + 1, y1, x0, x1));
                stack.push((y0, ysplit, x0, x1));
            }
        }

        Ok(())
    }
    fn delete_walls(
        maze: &mut ArrayViewMut2<bool>,
        rng: &Bound<'_, PyAny>,
        epsilon: f64,
    ) -> PyResult<()> {
        let (ydim, xdim) = maze.dim();

        for r in 1..ydim - 1 {
            for c in 1..xdim - 1 {
                if maze[[r, c]]
                    && ((!maze[[r - 1, c]] && !maze[[r + 1, c]])
                        || (!maze[[r, c - 1]] && !maze[[r, c + 1]]))
                {
                    let random = rng.call_method0("random")?.extract::<f64>()?;

                    if random < epsilon {
                        maze[[r, c]] = false;
                    }
                }
            }
        }

        Ok(())
    }
    fn get_start_location<'py>(
        py: Python<'py>,
        maze: &mut ArrayViewMut2<bool>,
        rng: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let (ydim, xdim) = maze.dim();

        if ydim < 3 || xdim < 3 {
            return Err(PyValueError::new_err("Maze must be at least 3x3"));
        }

        // Determine centre
        let c = (ydim - 1) / 2;

        // Check whether centre is free
        if !maze[[c, c]] {
            return Ok(PyArray1::from_vec(py, vec![c as i64, c as i64]));
        }

        // Find free locations in surrounding 3x3 area
        let mut free_locations: Vec<(i64, i64)> = Vec::new();

        for r in (c - 1)..=(c + 1) {
            for col in (c - 1)..=(c + 1) {
                if !maze[[r, col]] {
                    free_locations.push((r as i64, col as i64));
                }
            }
        }

        if free_locations.is_empty() {
            return Err(PyValueError::new_err(
                "No free starting location found around the centre",
            ));
        }

        // Randomly select a free location
        let choice = rng
            .call_method1("integers", (0, free_locations.len()))?
            .extract::<usize>()?;

        let (r, col) = free_locations[choice];

        Ok(PyArray1::from_vec(py, vec![r, col]))
    }

    fn make_exit(maze: &mut ArrayViewMut2<bool>, rng: &Bound<'_, PyAny>) -> PyResult<()> {
        let (ydim, xdim) = maze.dim();

        if ydim < 3 || xdim < 3 {
            return Err(PyValueError::new_err("Maze must be at least 3x3"));
        }

        // Randomly select a side: 0=left, 1=right, 2=top, 3=bottom
        let side = rng.call_method1("integers", (0, 4))?.extract::<usize>()?;

        // Find all available positions along the selected side
        let mut candidates: Vec<usize> = Vec::new();

        match side {
            0 => {
                for r in 0..ydim {
                    if !maze[[r, 1]] {
                        candidates.push(r);
                    }
                }

                if candidates.is_empty() {
                    return Err(PyValueError::new_err("No valid exit position on left side"));
                }

                let choice = rng
                    .call_method1("integers", (0, candidates.len()))?
                    .extract::<usize>()?;

                maze[[candidates[choice], 0]] = false;
            }

            1 => {
                for r in 0..ydim {
                    if !maze[[r, xdim - 2]] {
                        candidates.push(r);
                    }
                }

                if candidates.is_empty() {
                    return Err(PyValueError::new_err(
                        "No valid exit position on right side",
                    ));
                }

                let choice = rng
                    .call_method1("integers", (0, candidates.len()))?
                    .extract::<usize>()?;

                maze[[candidates[choice], xdim - 1]] = false;
            }

            2 => {
                for c in 0..xdim {
                    if !maze[[1, c]] {
                        candidates.push(c);
                    }
                }

                if candidates.is_empty() {
                    return Err(PyValueError::new_err("No valid exit position on top side"));
                }

                let choice = rng
                    .call_method1("integers", (0, candidates.len()))?
                    .extract::<usize>()?;

                maze[[0, candidates[choice]]] = false;
            }

            _ => {
                for c in 0..xdim {
                    if !maze[[ydim - 2, c]] {
                        candidates.push(c);
                    }
                }

                if candidates.is_empty() {
                    return Err(PyValueError::new_err(
                        "No valid exit position on bottom side",
                    ));
                }

                let choice = rng
                    .call_method1("integers", (0, candidates.len()))?
                    .extract::<usize>()?;

                maze[[ydim - 1, candidates[choice]]] = false;
            }
        }

        Ok(())
    }
}
