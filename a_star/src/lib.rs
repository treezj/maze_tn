use pyo3::prelude::*;

/// A Python module implemented in Rust.
#[pymodule]
mod a_star {
    use super::*;
    use numpy::{IntoPyArray, PyArray2, PyUntypedArrayMethods, ndarray::Array2};
    use pyo3::exceptions::PyValueError;
    use std::{cmp::Reverse, collections::HashMap};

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

    fn reconstruct_path(
        py: Python<'_>,
        came_from: HashMap<(usize, usize), (usize, usize)>,
        current: (usize, usize),
    ) -> Bound<'_, PyArray2<usize>> {
        let mut total_path = Vec::from([current]);
        let mut location = current;
        while let Some(&previous) = came_from.get(&location) {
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
}
