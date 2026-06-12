use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use rayon::prelude::*;

const ORPHAN_INDICES: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
const SUIT_POWERS: [u32; 9] = [1, 5, 25, 125, 625, 3125, 15625, 78125, 390625];
const MAX_EVAL_CACHE_ENTRIES: usize = 200_000;
const MAX_SCORE_CACHE_ENTRIES: usize = 100_000;
const MAX_SUIT_BLOCK_CACHE_ENTRIES: usize = 16_384;
const MAX_HONOR_BLOCK_CACHE_ENTRIES: usize = 4_096;
const MAX_SUIT_MELD_CACHE_ENTRIES: usize = 16_384;
const PARALLEL_REWARD_THRESHOLD: usize = 512;
const ACTION_STATE_SIZE: usize = 109;
const ACTION_DISCARD: i32 = 0;
const ACTION_READY: i32 = 1;
const ACTION_AN_GANG: i32 = 6;

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct BlockState {
    melds: u8,
    taatsu: u8,
    pairs: u8,
}

impl BlockState {
    fn combine(self, other: Self) -> Self {
        Self {
            melds: self.melds + other.melds,
            taatsu: self.taatsu + other.taatsu,
            pairs: self.pairs + other.pairs,
        }
    }
}

#[derive(Clone, Copy)]
struct SearchState {
    melds: u8,
    taatsu: u8,
    pairs: u8,
}

struct SplitMix64 {
    state: u64,
}

thread_local! {
    static SHAPE_CACHE: RefCell<ShapeCache> = RefCell::new(ShapeCache::new());
    static EVAL_CACHE: RefCell<EvalCache> = RefCell::new(EvalCache::new());
}

fn packed_counts_key(counts: &[i32; 34]) -> u128 {
    let mut key = 0_u128;
    for (index, &count) in counts.iter().enumerate() {
        key |= (count as u128) << (index * 3);
    }
    key
}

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

fn read_flat_count_rows(values: &Bound<'_, PyAny>) -> PyResult<Vec<[i32; 34]>> {
    let flat: Vec<i32> = values.extract()?;
    if flat.len() % 34 != 0 {
        return Err(PyValueError::new_err(
            "flat tile count array length must be a multiple of 34",
        ));
    }

    flat.chunks_exact(34)
        .map(|row| {
            let mut counts = [0_i32; 34];
            counts.copy_from_slice(row);
            Ok(counts)
        })
        .collect()
}

struct EvalCache {
    win_cache: HashMap<u128, bool>,
    wait_cache: HashMap<u128, i32>,
    shanten_cache: HashMap<u128, i32>,
    score_cache: HashMap<u128, f64>,
}

struct ShapeCache {
    suit_block_cache: HashMap<u32, Arc<Vec<BlockState>>>,
    honor_block_cache: HashMap<u32, Arc<Vec<BlockState>>>,
    suit_meld_cache: HashMap<u32, bool>,
}

impl EvalCache {
    fn new() -> Self {
        Self {
            win_cache: HashMap::with_capacity(4096),
            wait_cache: HashMap::with_capacity(1024),
            shanten_cache: HashMap::with_capacity(4096),
            score_cache: HashMap::with_capacity(4096),
        }
    }

    fn trim_for_reuse(&mut self) {
        if self.win_cache.len() > MAX_EVAL_CACHE_ENTRIES {
            self.win_cache.clear();
            self.win_cache.shrink_to(4096);
        }
        if self.wait_cache.len() > MAX_EVAL_CACHE_ENTRIES {
            self.wait_cache.clear();
            self.wait_cache.shrink_to(1024);
        }
        if self.shanten_cache.len() > MAX_EVAL_CACHE_ENTRIES {
            self.shanten_cache.clear();
            self.shanten_cache.shrink_to(4096);
        }
        if self.score_cache.len() > MAX_SCORE_CACHE_ENTRIES {
            self.score_cache.clear();
            self.score_cache.shrink_to(4096);
        }
    }
}

impl ShapeCache {
    fn new() -> Self {
        Self {
            suit_block_cache: HashMap::with_capacity(2048),
            honor_block_cache: HashMap::with_capacity(512),
            suit_meld_cache: HashMap::with_capacity(2048),
        }
    }

    fn trim_for_reuse(&mut self) {
        if self.suit_block_cache.len() > MAX_SUIT_BLOCK_CACHE_ENTRIES {
            self.suit_block_cache.clear();
            self.suit_block_cache.shrink_to(2048);
        }
        if self.honor_block_cache.len() > MAX_HONOR_BLOCK_CACHE_ENTRIES {
            self.honor_block_cache.clear();
            self.honor_block_cache.shrink_to(512);
        }
        if self.suit_meld_cache.len() > MAX_SUIT_MELD_CACHE_ENTRIES {
            self.suit_meld_cache.clear();
            self.suit_meld_cache.shrink_to(2048);
        }
    }
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        value ^ (value >> 31)
    }

    fn next_bounded(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() % upper_exclusive as u64) as usize
    }
}

impl EvalCache {
    fn is_winning_hand(&mut self, tiles: [i32; 34]) -> bool {
        if tiles.iter().sum::<i32>() != 14 {
            return false;
        }

        let key = packed_counts_key(&tiles);
        if let Some(&result) = self.win_cache.get(&key) {
            return result;
        }

        let result =
            is_seven_pairs(&tiles) || is_thirteen_orphans(&tiles) || self.is_standard_win(tiles);
        self.win_cache.insert(key, result);
        result
    }

    fn hand_shanten(&mut self, tiles: [i32; 34]) -> i32 {
        let key = packed_counts_key(&tiles);
        if let Some(&result) = self.shanten_cache.get(&key) {
            return result;
        }

        let result = self
            .standard_shanten(tiles)
            .min(seven_pairs_shanten(&tiles))
            .min(thirteen_orphans_shanten(&tiles));
        self.shanten_cache.insert(key, result);
        result
    }

    fn count_waiting_tiles(&mut self, mut hand: [i32; 34]) -> i32 {
        let key = packed_counts_key(&hand);
        if let Some(&result) = self.wait_cache.get(&key) {
            return result;
        }

        let total_tiles = hand.iter().sum::<i32>();
        let mut count = 0;

        if total_tiles % 3 == 1 {
            for draw_index in 0..34 {
                if hand[draw_index] < 4 {
                    hand[draw_index] += 1;
                    if self.is_winning_hand(hand) {
                        count += 1;
                    }
                    hand[draw_index] -= 1;
                }
            }
            self.wait_cache.insert(key, count);
            return count;
        }

        for discard_index in 0..34 {
            if hand[discard_index] == 0 {
                continue;
            }

            hand[discard_index] -= 1;
            for draw_index in 0..34 {
                if hand[draw_index] < 4 {
                    hand[draw_index] += 1;
                    if self.is_winning_hand(hand) {
                        count += 1;
                    }
                    hand[draw_index] -= 1;
                }
            }
            hand[discard_index] += 1;
        }

        self.wait_cache.insert(key, count);
        count
    }

    fn is_standard_win(&mut self, mut tiles: [i32; 34]) -> bool {
        for pair_index in 0..34 {
            if tiles[pair_index] < 2 {
                continue;
            }

            tiles[pair_index] -= 2;
            if self.tiles_can_form_melds(&tiles) {
                return true;
            }
            tiles[pair_index] += 2;
        }

        false
    }

    fn tiles_can_form_melds(&mut self, tiles: &[i32; 34]) -> bool {
        for suit_start in [0, 9, 18] {
            let can_form = SHAPE_CACHE.with(|cache| {
                let mut cache = cache.borrow_mut();
                cache.trim_for_reuse();
                cache.suit_key_can_form_melds(suit_key(tiles, suit_start))
            });
            if !can_form {
                return false;
            }
        }

        (27..34).all(|index| tiles[index] % 3 == 0)
    }

    fn standard_shanten(&mut self, tiles: [i32; 34]) -> i32 {
        SHAPE_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            cache.trim_for_reuse();
            let suits = [
                cache.suit_blocks(suit_key(&tiles, 0)),
                cache.suit_blocks(suit_key(&tiles, 9)),
                cache.suit_blocks(suit_key(&tiles, 18)),
            ];
            let honors = cache.honor_blocks(honor_key(&tiles));
            let mut best = 8;

            for first in suits[0].iter() {
                for second in suits[1].iter() {
                    let partial = first.combine(*second);
                    for third in suits[2].iter() {
                        let partial = partial.combine(*third);
                        for honor in honors.iter() {
                            best = best.min(standard_shanten_from_blocks(partial.combine(*honor)));
                        }
                    }
                }
            }

            best
        })
    }
}

impl ShapeCache {
    fn suit_key_can_form_melds(&mut self, key: u32) -> bool {
        if let Some(&result) = self.suit_meld_cache.get(&key) {
            return result;
        }

        let result = match first_suit_tile(key) {
            None => true,
            Some(index) => {
                let count = suit_count(key, index);
                let mut can_form = false;

                if count >= 3 {
                    can_form = self.suit_key_can_form_melds(key - 3 * SUIT_POWERS[index]);
                }
                if !can_form
                    && index <= 6
                    && suit_count(key, index + 1) > 0
                    && suit_count(key, index + 2) > 0
                {
                    can_form = self.suit_key_can_form_melds(
                        key - SUIT_POWERS[index] - SUIT_POWERS[index + 1] - SUIT_POWERS[index + 2],
                    );
                }

                can_form
            }
        };

        self.suit_meld_cache.insert(key, result);
        result
    }

    fn suit_blocks(&mut self, key: u32) -> Arc<Vec<BlockState>> {
        if let Some(result) = self.suit_block_cache.get(&key) {
            return result.clone();
        }

        let mut results = Vec::new();
        collect_suit_blocks(
            key,
            SearchState {
                melds: 0,
                taatsu: 0,
                pairs: 0,
            },
            &mut results,
        );
        normalize_blocks(&mut results);
        let results = Arc::new(results);
        self.suit_block_cache.insert(key, Arc::clone(&results));
        results
    }

    fn honor_blocks(&mut self, key: u32) -> Arc<Vec<BlockState>> {
        if let Some(result) = self.honor_block_cache.get(&key) {
            return result.clone();
        }

        let mut results = Vec::new();
        collect_honor_blocks(
            key,
            SearchState {
                melds: 0,
                taatsu: 0,
                pairs: 0,
            },
            &mut results,
        );
        normalize_blocks(&mut results);
        let results = Arc::new(results);
        self.honor_block_cache.insert(key, Arc::clone(&results));
        results
    }
}

fn standard_shanten_from_blocks(blocks: BlockState) -> i32 {
    if blocks.melds > 4 {
        return 8;
    }

    let melds = i32::from(blocks.melds);
    let taatsu = i32::from(blocks.taatsu);
    let pairs = i32::from(blocks.pairs);
    let open_slots = (4 - melds).max(0);
    let without_head = 8 - 2 * melds - (taatsu + pairs).min(open_slots);
    if pairs > 0 {
        let with_head = 8 - 2 * melds - (taatsu + pairs - 1).min(open_slots) - 1;
        without_head.min(with_head)
    } else {
        without_head
    }
}

fn collect_suit_blocks(key: u32, state: SearchState, results: &mut Vec<BlockState>) {
    if state.melds > 4 || state.taatsu + state.pairs > 5 {
        return;
    }

    let Some(index) = first_suit_tile(key) else {
        results.push(BlockState {
            melds: state.melds,
            taatsu: state.taatsu,
            pairs: state.pairs,
        });
        return;
    };

    let count = suit_count(key, index);
    if count >= 3 {
        collect_suit_blocks(
            key - 3 * SUIT_POWERS[index],
            SearchState {
                melds: state.melds + 1,
                ..state
            },
            results,
        );
    }

    if index <= 6 && suit_count(key, index + 1) > 0 && suit_count(key, index + 2) > 0 {
        collect_suit_blocks(
            key - SUIT_POWERS[index] - SUIT_POWERS[index + 1] - SUIT_POWERS[index + 2],
            SearchState {
                melds: state.melds + 1,
                ..state
            },
            results,
        );
    }

    if count >= 2 {
        collect_suit_blocks(
            key - 2 * SUIT_POWERS[index],
            SearchState {
                pairs: state.pairs + 1,
                ..state
            },
            results,
        );
    }

    if index <= 7 && suit_count(key, index + 1) > 0 {
        collect_suit_blocks(
            key - SUIT_POWERS[index] - SUIT_POWERS[index + 1],
            SearchState {
                taatsu: state.taatsu + 1,
                ..state
            },
            results,
        );
    }

    if index <= 6 && suit_count(key, index + 2) > 0 {
        collect_suit_blocks(
            key - SUIT_POWERS[index] - SUIT_POWERS[index + 2],
            SearchState {
                taatsu: state.taatsu + 1,
                ..state
            },
            results,
        );
    }

    collect_suit_blocks(key - SUIT_POWERS[index], state, results);
}

fn collect_honor_blocks(key: u32, state: SearchState, results: &mut Vec<BlockState>) {
    if state.melds > 4 || state.taatsu + state.pairs > 5 {
        return;
    }

    let Some(index) = first_honor_tile(key) else {
        results.push(BlockState {
            melds: state.melds,
            taatsu: state.taatsu,
            pairs: state.pairs,
        });
        return;
    };

    let count = honor_count(key, index);
    if count >= 3 {
        collect_honor_blocks(
            key - 3 * SUIT_POWERS[index],
            SearchState {
                melds: state.melds + 1,
                ..state
            },
            results,
        );
    }

    if count >= 2 {
        collect_honor_blocks(
            key - 2 * SUIT_POWERS[index],
            SearchState {
                pairs: state.pairs + 1,
                ..state
            },
            results,
        );
    }

    collect_honor_blocks(key - SUIT_POWERS[index], state, results);
}

fn normalize_blocks(results: &mut Vec<BlockState>) {
    results.sort_unstable();
    results.dedup();
}

fn honor_key(tiles: &[i32; 34]) -> u32 {
    let mut key = 0;
    for offset in 0..7 {
        key += tiles[27 + offset].max(0) as u32 * SUIT_POWERS[offset];
    }
    key
}

fn honor_count(key: u32, index: usize) -> u32 {
    (key / SUIT_POWERS[index]) % 5
}

fn first_honor_tile(key: u32) -> Option<usize> {
    (0..7).find(|&index| honor_count(key, index) > 0)
}

fn suit_key(tiles: &[i32; 34], start: usize) -> u32 {
    let mut key = 0;
    for offset in 0..9 {
        key += tiles[start + offset].max(0) as u32 * SUIT_POWERS[offset];
    }
    key
}

fn suit_count(key: u32, index: usize) -> u32 {
    (key / SUIT_POWERS[index]) % 5
}

fn first_suit_tile(key: u32) -> Option<usize> {
    (0..9).find(|&index| suit_count(key, index) > 0)
}

fn is_seven_pairs(tiles: &[i32; 34]) -> bool {
    tiles.iter().sum::<i32>() == 14 && tiles.iter().filter(|&&count| count == 2).count() == 7
}

fn seven_pairs_shanten(tiles: &[i32; 34]) -> i32 {
    let pairs = tiles.iter().filter(|&&count| count >= 2).count() as i32;
    let unique = tiles.iter().filter(|&&count| count > 0).count() as i32;
    6 - pairs + (7 - unique).max(0)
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

fn thirteen_orphans_shanten(tiles: &[i32; 34]) -> i32 {
    let unique = ORPHAN_INDICES
        .iter()
        .filter(|&&index| tiles[index] > 0)
        .count() as i32;
    let has_pair = ORPHAN_INDICES.iter().any(|&index| tiles[index] >= 2);
    13 - unique - if has_pair { 1 } else { 0 }
}

#[pyfunction]
fn check_win(tiles: &Bound<'_, PyAny>) -> PyResult<bool> {
    let tile_counts = read_counts(tiles)?;
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(cache.is_winning_hand(tile_counts))
    })
}

#[pyfunction]
fn check_win_with_melds(tiles: &Bound<'_, PyAny>, meld_count: usize) -> PyResult<bool> {
    let tile_counts = read_counts(tiles)?;
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(check_win_with_melds_impl(&mut cache, tile_counts, meld_count))
    })
}

fn check_win_with_melds_impl(
    cache: &mut EvalCache,
    tile_counts: [i32; 34],
    meld_count: usize,
) -> bool {
    if meld_count == 0 {
        return cache.is_winning_hand(tile_counts);
    }
    if meld_count > 4 {
        return false;
    }
    if tile_counts.iter().sum::<i32>() != 14 - 3 * meld_count as i32 {
        return false;
    }

    let required_melds = 4 - meld_count;
    for pair_index in 0..34 {
        if tile_counts[pair_index] < 2 {
            continue;
        }
        let mut remaining = tile_counts;
        remaining[pair_index] -= 2;
        if exact_meld_count_can_form(&mut remaining, required_melds) {
            return true;
        }
    }
    false
}

fn exact_meld_count_can_form(counts: &mut [i32; 34], melds_left: usize) -> bool {
    if melds_left == 0 {
        return counts.iter().all(|&count| count == 0);
    }

    let Some(first) = counts.iter().position(|&count| count > 0) else {
        return false;
    };

    if counts[first] >= 3 {
        counts[first] -= 3;
        if exact_meld_count_can_form(counts, melds_left - 1) {
            counts[first] += 3;
            return true;
        }
        counts[first] += 3;
    }

    if first < 27 && first % 9 <= 6 && counts[first + 1] > 0 && counts[first + 2] > 0 {
        counts[first] -= 1;
        counts[first + 1] -= 1;
        counts[first + 2] -= 1;
        if exact_meld_count_can_form(counts, melds_left - 1) {
            counts[first] += 1;
            counts[first + 1] += 1;
            counts[first + 2] += 1;
            return true;
        }
        counts[first] += 1;
        counts[first + 1] += 1;
        counts[first + 2] += 1;
    }

    false
}

#[pyfunction]
fn count_waiting_tiles(hand: &Bound<'_, PyAny>) -> PyResult<i32> {
    let hand_counts = read_counts(hand)?;
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(cache.count_waiting_tiles(hand_counts))
    })
}

#[pyfunction]
fn ready_discard_indices(hand: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let hand_counts = read_counts(hand)?;
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(ready_discard_indices_impl(&mut cache, hand_counts))
    })
}

fn ready_discard_indices_impl(cache: &mut EvalCache, hand_counts: [i32; 34]) -> Vec<usize> {
    ready_discard_indices_with_melds_impl(cache, hand_counts, 0)
}

fn ready_discard_indices_with_melds_impl(
    cache: &mut EvalCache,
    mut hand_counts: [i32; 34],
    meld_count: usize,
) -> Vec<usize> {
    let mut ready_discards = Vec::with_capacity(14);
    if hand_counts.iter().sum::<i32>() % 3 != 2 {
        return ready_discards;
    }

    for discard_index in 0..34 {
        if hand_counts[discard_index] <= 0 {
            continue;
        }
        hand_counts[discard_index] -= 1;
        if has_winning_draw_with_melds(cache, hand_counts, meld_count) {
            ready_discards.push(discard_index);
        }
        hand_counts[discard_index] += 1;
    }

    ready_discards
}

fn has_winning_draw_with_melds(
    cache: &mut EvalCache,
    mut hand_counts: [i32; 34],
    meld_count: usize,
) -> bool {
    for draw_index in 0..34 {
        if hand_counts[draw_index] >= 4 {
            continue;
        }
        hand_counts[draw_index] += 1;
        if check_win_with_melds_impl(cache, hand_counts, meld_count) {
            return true;
        }
        hand_counts[draw_index] -= 1;
    }
    false
}

#[pyfunction]
fn turn_action_pairs(
    hand: &Bound<'_, PyAny>,
    meld_count: usize,
    ready: bool,
    drawn_index: i32,
) -> PyResult<Vec<(i32, i32)>> {
    let hand_counts = read_counts(hand)?;
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(turn_action_pairs_impl(
            &mut cache,
            hand_counts,
            meld_count,
            ready,
            drawn_index,
        ))
    })
}

fn turn_action_pairs_impl(
    cache: &mut EvalCache,
    hand_counts: [i32; 34],
    meld_count: usize,
    ready: bool,
    drawn_index: i32,
) -> Vec<(i32, i32)> {
    if ready {
        if drawn_index >= 0 {
            let index = drawn_index as usize;
            if index < 34 && hand_counts[index] > 0 {
                return vec![(ACTION_DISCARD, drawn_index)];
            }
        }
        return Vec::new();
    }

    let mut actions = Vec::with_capacity(18);
    for tile_index in 0..34 {
        if hand_counts[tile_index] > 0 {
            actions.push((ACTION_DISCARD, tile_index as i32));
        }
    }

    if hand_counts.iter().sum::<i32>() % 3 == 2 {
        for tile_index in ready_discard_indices_with_melds_impl(cache, hand_counts, meld_count) {
            actions.push((ACTION_READY, tile_index as i32));
        }
    }

    if meld_count < 4 {
        for tile_index in 0..34 {
            if hand_counts[tile_index] == 4 {
                actions.push((ACTION_AN_GANG, tile_index as i32));
            }
        }
    }

    actions
}

#[pyfunction]
fn winning_draw_indices(hand: &Bound<'_, PyAny>, rest: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let hand_counts = read_counts(hand)?;
    let rest_counts = read_counts(rest)?;
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(winning_draw_indices_impl(
            &mut cache,
            hand_counts,
            &rest_counts,
        ))
    })
}

fn winning_draw_indices_impl(
    cache: &mut EvalCache,
    mut hand_counts: [i32; 34],
    rest_counts: &[i32; 34],
) -> Vec<usize> {
    let mut winning_draws = Vec::with_capacity(34);

    for draw_index in 0..34 {
        if rest_counts[draw_index] <= 0 {
            continue;
        }

        hand_counts[draw_index] += 1;
        if cache.is_winning_hand(hand_counts) {
            winning_draws.push(draw_index);
        }
        hand_counts[draw_index] -= 1;
    }

    winning_draws
}

fn useful_draw_indices(
    cache: &mut EvalCache,
    mut hand: [i32; 34],
    rest: &[i32; 34],
    current_shanten: i32,
) -> Vec<usize> {
    let mut useful_draws = Vec::with_capacity(34);

    for draw_index in 0..34 {
        if rest[draw_index] <= 0 {
            continue;
        }

        hand[draw_index] += 1;
        let best_shanten_after_draw = if cache.is_winning_hand(hand) {
            -1
        } else {
            best_post_discard_shanten(cache, hand)
        };
        if best_shanten_after_draw < current_shanten {
            useful_draws.push(draw_index);
        }
        hand[draw_index] -= 1;
    }

    useful_draws
}

fn best_post_discard_shanten(cache: &mut EvalCache, mut hand_counts: [i32; 34]) -> i32 {
    let mut best_shanten = 8;
    for discard_index in 0..34 {
        if hand_counts[discard_index] == 0 {
            continue;
        }

        hand_counts[discard_index] -= 1;
        best_shanten = best_shanten.min(cache.hand_shanten(hand_counts));
        hand_counts[discard_index] += 1;
    }

    if best_shanten == 8 {
        cache.hand_shanten(hand_counts)
    } else {
        best_shanten
    }
}

fn hand_potential_impl(
    cache: &mut EvalCache,
    hand_counts: [i32; 34],
    rest_counts: &[i32; 34],
) -> (i32, i32, i32) {
    let shanten = cache.hand_shanten(hand_counts);
    if shanten < 0 {
        return (shanten, 0, 0);
    }

    if shanten == 0 {
        let live_waits = winning_draw_indices_impl(cache, hand_counts, rest_counts);
        let live_copies = live_waits
            .iter()
            .map(|&draw_index| rest_counts[draw_index].max(0))
            .sum::<i32>();
        return (0, live_waits.len() as i32, live_copies);
    }

    let useful_draws = useful_draw_indices(cache, hand_counts, rest_counts, shanten);
    let useful_copies = useful_draws
        .iter()
        .map(|&draw_index| rest_counts[draw_index].max(0))
        .sum::<i32>();
    (shanten, useful_draws.len() as i32, useful_copies)
}

fn default_rest_after_hand(hand_counts: &[i32; 34]) -> [i32; 34] {
    let mut rest = [4_i32; 34];
    for index in 0..34 {
        rest[index] = (rest[index] - hand_counts[index]).max(0);
    }
    rest
}

fn potential_score(potential: (i32, i32, i32)) -> f64 {
    let (shanten, useful_types, useful_copies) = potential;
    -f64::from(shanten) + 0.05 * f64::from(useful_types) + 0.01 * f64::from(useful_copies)
}

fn score_hand_potential(cache: &mut EvalCache, hand_counts: [i32; 34]) -> f64 {
    let key = packed_counts_key(&hand_counts);
    if let Some(&score) = cache.score_cache.get(&key) {
        return score;
    }

    let rest = default_rest_after_hand(&hand_counts);
    let score = potential_score(hand_potential_impl(cache, hand_counts, &rest));
    cache.score_cache.insert(key, score);
    score
}

#[pyfunction]
fn hand_potential(
    hand: &Bound<'_, PyAny>,
    rest: Option<&Bound<'_, PyAny>>,
) -> PyResult<(i32, i32, i32)> {
    let hand_counts = read_counts(hand)?;
    let rest_counts = match rest {
        Some(values) => read_counts(values)?,
        None => default_rest_after_hand(&hand_counts),
    };
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(hand_potential_impl(&mut cache, hand_counts, &rest_counts))
    })
}

#[pyfunction]
fn discard_reward_for_action(hand_before: &Bound<'_, PyAny>, action_index: usize) -> PyResult<f64> {
    let hand_counts = read_counts(hand_before)?;
    validate_discard_action(&hand_counts, action_index)?;
    Ok(discard_reward_for_action_with_thread_cache(
        hand_counts,
        action_index,
    ))
}

#[pyfunction]
fn discard_rewards_for_actions(
    flat_hand_befores: &Bound<'_, PyAny>,
    action_indices: &Bound<'_, PyAny>,
) -> PyResult<Vec<f64>> {
    let hands = read_flat_count_rows(flat_hand_befores)?;
    let actions: Vec<usize> = action_indices.extract()?;
    if hands.len() != actions.len() {
        return Err(PyValueError::new_err(
            "hand row count must match action count",
        ));
    }

    for (row_index, (hand_counts, &action_index)) in hands.iter().zip(actions.iter()).enumerate() {
        validate_discard_action(hand_counts, action_index).map_err(|_| {
            PyValueError::new_err(format!(
                "action index is not available in hand at row {row_index}"
            ))
        })?;
    }

    if hands.len() >= PARALLEL_REWARD_THRESHOLD {
        Ok(hands
            .into_par_iter()
            .zip(actions.into_par_iter())
            .map(|(hand_counts, action_index)| {
                discard_reward_for_action_with_thread_cache(hand_counts, action_index)
            })
            .collect())
    } else {
        EVAL_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            cache.trim_for_reuse();
            Ok(hands
                .into_iter()
                .zip(actions)
                .map(|(hand_counts, action_index)| {
                    discard_reward_for_action_impl(&mut cache, hand_counts, action_index)
                })
                .collect())
        })
    }
}

fn validate_discard_action(hand_counts: &[i32; 34], action_index: usize) -> PyResult<()> {
    if action_index >= 34 || hand_counts[action_index] <= 0 {
        return Err(PyValueError::new_err(
            "action index is not available in hand",
        ));
    }
    Ok(())
}

fn discard_reward_for_action_with_thread_cache(hand_counts: [i32; 34], action_index: usize) -> f64 {
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        discard_reward_for_action_impl(&mut cache, hand_counts, action_index)
    })
}

fn discard_reward_for_action_impl(
    cache: &mut EvalCache,
    mut hand_counts: [i32; 34],
    action_index: usize,
) -> f64 {
    let mut best_score = f64::NEG_INFINITY;
    let mut chosen_score = f64::NEG_INFINITY;

    for discard_index in 0..34 {
        if hand_counts[discard_index] == 0 {
            continue;
        }

        hand_counts[discard_index] -= 1;
        let score = score_hand_potential(cache, hand_counts);
        hand_counts[discard_index] += 1;
        best_score = best_score.max(score);
        if discard_index == action_index {
            chosen_score = score;
        }
    }

    (chosen_score - best_score - 0.01).clamp(-8.0, 8.0)
}

#[pyfunction]
fn discard_reward_candidates(hand_before: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, f64)>> {
    let hand_counts = read_counts(hand_before)?;
    EVAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.trim_for_reuse();
        Ok(discard_reward_candidates_impl(&mut cache, hand_counts))
    })
}

#[pyfunction]
fn generate_supervised_dataset(data_size: usize, seed: u64) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let mut rng = SplitMix64::new(seed);
    let mut cache = EvalCache::new();
    let mut states = vec![0.0_f32; data_size * ACTION_STATE_SIZE];
    let mut rewards = vec![0.0_f32; data_size];
    let mut cursor = 0;

    while cursor < data_size {
        cache.trim_for_reuse();
        let hand_counts = sample_hand_counts(&mut rng, 14);
        let candidates = discard_reward_candidates_impl(&mut cache, hand_counts);

        for (action_index, reward) in candidates {
            if cursor >= data_size {
                break;
            }

            let offset = cursor * ACTION_STATE_SIZE;
            states[offset] = 0.0;
            states[offset + 1] = action_index as f32;
            states[offset + 5] = -1.0;
            states[offset + 6] = -1.0;
            for tile_index in 0..34 {
                states[offset + 7 + tile_index] = hand_counts[tile_index] as f32;
            }
            rewards[cursor] = reward.clamp(-8.0, 8.0) as f32;
            cursor += 1;
        }
    }

    Ok((states, rewards))
}

fn discard_reward_candidates_impl(
    cache: &mut EvalCache,
    mut hand_counts: [i32; 34],
) -> Vec<(usize, f64)> {
    let mut scores = Vec::with_capacity(14);
    let mut best_score = f64::NEG_INFINITY;

    for discard_index in 0..34 {
        if hand_counts[discard_index] == 0 {
            continue;
        }

        hand_counts[discard_index] -= 1;
        let score = score_hand_potential(cache, hand_counts);
        hand_counts[discard_index] += 1;
        best_score = best_score.max(score);
        scores.push((discard_index, score));
    }

    scores
        .into_iter()
        .map(|(discard_index, score)| (discard_index, (score - best_score - 0.01).clamp(-8.0, 8.0)))
        .collect()
}

fn sample_hand_counts(rng: &mut SplitMix64, tile_count: usize) -> [i32; 34] {
    let mut wall = [0_usize; 136];
    for (offset, tile) in wall.iter_mut().enumerate() {
        *tile = offset / 4;
    }

    for index in 0..tile_count {
        let swap_index = index + rng.next_bounded(wall.len() - index);
        wall.swap(index, swap_index);
    }

    let mut counts = [0_i32; 34];
    for &tile_index in &wall[..tile_count] {
        counts[tile_index] += 1;
    }
    counts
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
    module.add_function(wrap_pyfunction!(check_win_with_melds, module)?)?;
    module.add_function(wrap_pyfunction!(count_waiting_tiles, module)?)?;
    module.add_function(wrap_pyfunction!(ready_discard_indices, module)?)?;
    module.add_function(wrap_pyfunction!(turn_action_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(winning_draw_indices, module)?)?;
    module.add_function(wrap_pyfunction!(hand_potential, module)?)?;
    module.add_function(wrap_pyfunction!(discard_reward_for_action, module)?)?;
    module.add_function(wrap_pyfunction!(discard_rewards_for_actions, module)?)?;
    module.add_function(wrap_pyfunction!(discard_reward_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(generate_supervised_dataset, module)?)?;
    module.add_function(wrap_pyfunction!(index_to_card, module)?)?;
    module.add_function(wrap_pyfunction!(card_to_index, module)?)?;
    Ok(())
}
