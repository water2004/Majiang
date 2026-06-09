use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;

const ORPHAN_INDICES: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

fn read_counts(values: &Bound<'_, PyAny>) -> PyResult<[i32; 34]> {
    let sequence: Vec<i32> = values.extract()?;
    if sequence.len() < 34 {
        return Err(PyValueError::new_err(
            "tile count array must contain at least 34 values",
        ));
    }

    let mut counts = [0_i32; 34];
    counts.copy_from_slice(&sequence[..34]);
    Ok(counts)
}

fn is_complete_sets(tiles: &mut [i32; 34]) -> bool {
    if tiles.iter().all(|&count| count == 0) {
        return true;
    }

    for index in 0..34 {
        if tiles[index] >= 3 {
            tiles[index] -= 3;
            if is_complete_sets(tiles) {
                tiles[index] += 3;
                return true;
            }
            tiles[index] += 3;
        }
    }

    for index in 0..25 {
        let can_start_sequence = index < 7 || (9..16).contains(&index) || (18..25).contains(&index);
        if can_start_sequence && tiles[index] > 0 && tiles[index + 1] > 0 && tiles[index + 2] > 0
        {
            tiles[index] -= 1;
            tiles[index + 1] -= 1;
            tiles[index + 2] -= 1;
            if is_complete_sets(tiles) {
                tiles[index] += 1;
                tiles[index + 1] += 1;
                tiles[index + 2] += 1;
                return true;
            }
            tiles[index] += 1;
            tiles[index + 1] += 1;
            tiles[index + 2] += 1;
        }
    }

    false
}

fn is_seven_pairs(tiles: &[i32; 34]) -> bool {
    tiles.iter().sum::<i32>() == 14 && tiles.iter().filter(|&&count| count == 2).count() == 7
}

fn is_thirteen_orphans(tiles: &[i32; 34]) -> bool {
    if tiles.iter().sum::<i32>() != 14 {
        return false;
    }

    let mut has_pair = false;
    for &index in &ORPHAN_INDICES {
        if tiles[index] == 0 || tiles[index] > 2 {
            return false;
        }
        if tiles[index] == 2 {
            if has_pair {
                return false;
            }
            has_pair = true;
        }
    }

    has_pair
}

fn is_winning_hand(mut tiles: [i32; 34]) -> bool {
    if tiles.iter().sum::<i32>() != 14 {
        return false;
    }

    if is_seven_pairs(&tiles) || is_thirteen_orphans(&tiles) {
        return true;
    }

    for index in 0..34 {
        if tiles[index] >= 2 {
            tiles[index] -= 2;
            if is_complete_sets(&mut tiles) {
                return true;
            }
            tiles[index] += 2;
        }
    }

    false
}

fn count_waiting_tiles_impl(mut hand: [i32; 34]) -> i32 {
    let total_tiles = hand.iter().sum::<i32>();
    let mut count = 0;

    if total_tiles % 3 == 1 {
        for draw_index in 0..34 {
            if hand[draw_index] < 4 {
                hand[draw_index] += 1;
                if is_winning_hand(hand) {
                    count += 1;
                }
                hand[draw_index] -= 1;
            }
        }
        return count;
    }

    let possible_draws: Vec<usize> = (0..34).filter(|&draw_index| hand[draw_index] < 4).collect();
    for discard_index in 0..34 {
        if hand[discard_index] == 0 {
            continue;
        }

        hand[discard_index] -= 1;
        for &draw_index in &possible_draws {
            hand[draw_index] += 1;
            if is_winning_hand(hand) {
                count += 1;
            }
            hand[draw_index] -= 1;
        }
        hand[discard_index] += 1;
    }

    count
}

fn evaluate_hand_impl(hand: &[i32; 34]) -> f64 {
    let mut score = 0.0;

    score += hand.iter().filter(|&&count| count == 2).count() as f64 * 0.1;
    score += hand.iter().filter(|&&count| count >= 3).count() as f64 * 0.3;

    for start in [0_usize, 9, 18] {
        for index in start..start + 7 {
            if hand[index] > 0 && hand[index + 1] > 0 && hand[index + 2] > 0 {
                score += 0.2;
            }
        }
    }

    for index in 0..34 {
        if hand[index] == 2 {
            score += 1.0;
        }
        if index <= 24 && index % 9 <= 6 {
            if hand[index] > 0 && hand[index + 1] > 0 {
                score += 0.05;
            }
            if hand[index] > 0 && hand[index + 2] > 0 {
                score += 0.02;
            }
        }
    }

    score
}

fn is_near_win_impl(hand: &[i32; 34]) -> bool {
    if hand.iter().filter(|&&count| count == 2).count() >= 5 {
        return true;
    }

    let mut sequences = 0;
    for index in 0..27 {
        if index % 9 <= 6 && hand[index] > 0 && hand[index + 1] > 0 && hand[index + 2] > 0 {
            sequences += 1;
        }
    }

    let triplets = hand.iter().filter(|&&count| count >= 3).count();
    sequences + triplets >= 3
}

#[pyfunction]
fn check_win(tiles: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(is_winning_hand(read_counts(tiles)?))
}

#[pyfunction]
fn count_waiting_tiles(hand: &Bound<'_, PyAny>) -> PyResult<i32> {
    Ok(count_waiting_tiles_impl(read_counts(hand)?))
}

#[pyfunction]
fn evaluate_hand(hand: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(evaluate_hand_impl(&read_counts(hand)?))
}

#[pyfunction]
fn is_near_win(hand: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(is_near_win_impl(&read_counts(hand)?))
}

#[pyfunction]
fn analyze_hand(hand: &Bound<'_, PyAny>) -> PyResult<(i32, f64, bool)> {
    let counts = read_counts(hand)?;
    Ok((
        count_waiting_tiles_impl(counts),
        evaluate_hand_impl(&counts),
        is_near_win_impl(&counts),
    ))
}

#[pyfunction]
fn winning_draw_indices(hand: &Bound<'_, PyAny>, rest: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let mut hand_counts = read_counts(hand)?;
    let rest_counts = read_counts(rest)?;
    let mut winning_draws = Vec::with_capacity(34);

    for draw_index in 0..34 {
        if rest_counts[draw_index] <= 0 {
            continue;
        }

        hand_counts[draw_index] += 1;
        if is_winning_hand(hand_counts) {
            winning_draws.push(draw_index);
        }
        hand_counts[draw_index] -= 1;
    }

    Ok(winning_draws)
}

#[pyfunction]
fn index_to_card(index: i32) -> PyResult<String> {
    match index {
        0..=8 => Ok(format!("w{}", index + 1)),
        9..=17 => Ok(format!("l{}", index - 8)),
        18..=26 => Ok(format!("o{}", index - 17)),
        27 => Ok("e".to_string()),
        28 => Ok("s".to_string()),
        29 => Ok("w".to_string()),
        30 => Ok("n".to_string()),
        31 => Ok("z".to_string()),
        32 => Ok("f".to_string()),
        33 => Ok("b".to_string()),
        _ => Err(PyValueError::new_err("Invalid index")),
    }
}

#[pyfunction]
fn card_to_index(card: &str) -> PyResult<i32> {
    match card {
        "e" => return Ok(27),
        "s" => return Ok(28),
        "w" => return Ok(29),
        "n" => return Ok(30),
        "z" => return Ok(31),
        "f" => return Ok(32),
        "b" => return Ok(33),
        _ => {}
    }

    let mut chars = card.chars();
    let suit = chars.next();
    let number = chars.next();
    if chars.next().is_some() {
        return Err(PyValueError::new_err("Invalid card format"));
    }

    let number = number
        .and_then(|value| value.to_digit(10))
        .ok_or_else(|| PyValueError::new_err("Invalid card format"))?;
    if !(1..=9).contains(&number) {
        return Err(PyValueError::new_err("Invalid card number"));
    }

    let offset = match suit {
        Some('w') => 0,
        Some('l') => 9,
        Some('o') => 18,
        _ => return Err(PyValueError::new_err("Invalid card type")),
    };
    Ok(offset + number as i32 - 1)
}

#[pymodule]
fn _rules(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(check_win, module)?)?;
    module.add_function(wrap_pyfunction!(count_waiting_tiles, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_hand, module)?)?;
    module.add_function(wrap_pyfunction!(is_near_win, module)?)?;
    module.add_function(wrap_pyfunction!(analyze_hand, module)?)?;
    module.add_function(wrap_pyfunction!(winning_draw_indices, module)?)?;
    module.add_function(wrap_pyfunction!(index_to_card, module)?)?;
    module.add_function(wrap_pyfunction!(card_to_index, module)?)?;
    Ok(())
}
