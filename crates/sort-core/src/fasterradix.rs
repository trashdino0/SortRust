//! `FastRadixSort` — Rust port of `SortingBenchmarks.java`.
//!
//! The documented optimizations ([1]–[9] match the Java header; [10] is a
//! Rust addition):
//!
//! - [1] Sign-bit fix: the Java XORs `0x80000000` on the MSB pass. Here the
//!   bias (`x as u32 ^ 0x8000_0000`, an order-preserving `i32 → u32` map) is
//!   folded into the first bucket extraction and the final store, so `arr`
//!   doubles as one of the two ping-pong buffers — no full-array bias copy.
//! - [2] Uniform-pass skip: any pass whose global histogram has a single
//!   full bucket is skipped (MSB included).
//! - [3] No internal clone: `sort` borrows `&mut [i32]` and allocates one
//!   scratch buffer; [`fast_radix_sort_with_buf`] lets callers reuse it.
//!   The other n-sized buffer is `arr` itself, reinterpreted as `[u32]`.
//! - [4] 64-int scatter buffers per bucket (256 B; 64 KiB per task, so the
//!   whole set stays cache-resident). Allocated once per chunk and reused
//!   across passes.
//! - [5] Chunk count `parallelism × 2` (not clamped by THRESHOLD; see below).
//! - [6] Single pre-scan builds all four global histograms + pass-0
//!   per-chunk rows; globals are order-independent so they stay valid.
//! - [7] Per-chunk histogram rows (no false sharing by construction).
//! - [8] Coarse 500 K threshold decides the chunk count (serial below it).
//! - [9] Per-thread offset rows are cloned locally before the hot loop.
//! - [10] Rust addition: on arrays past LLC, the scatter also counts the
//!   byte of the next *executed* pass into per-destination-chunk rows, so
//!   later passes skip the full-array `count_pass` re-read (even across
//!   uniform passes, which do not move data). Below `FUSE_MIN_N` the count
//!   pass is LLC-resident and cheaper, so the optimisation is disabled.

use rayon::prelude::*;

const BITS: u32 = 8;
const BUCKETS: usize = 1 << BITS; // 256
const MASK: u32 = (BUCKETS as u32) - 1;
const BUFFER_SIZE: usize = 64; // [4]
const THRESHOLD: usize = 500_000; // [8]
const BIAS: u32 = 0x8000_0000; // order-preserving i32 -> u32 sign fix
const MSB_XOR: u32 = 0x80; // same fix applied to one byte

/// Below this size the next pass's count is LLC-resident and a plain re-read
/// beats fused counting (tuned on the 96 MB L3 box: 32 M i32 = 128 MB).
#[cfg(not(test))]
const FUSE_MIN_N: usize = 32_000_000;
/// Unit tests force fusion on so small inputs cover the fused paths too.
#[cfg(test)]
const FUSE_MIN_N: usize = 1;
/// Cap on total per-source-chunk row storage (chunks² × BUCKETS × usize) so
/// high thread counts cannot blow up the cache/memory budget.
const FUSE_ROW_BUDGET: usize = 8 << 20;

#[cfg(test)]
thread_local! {
    /// Test-only: how many full-array `count_pass` re-reads the last sorts did.
    static COUNT_PASS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Sorts `arr` in place with the Java `FastRadixSort` algorithm.
pub fn fast_radix_sort(arr: &mut [i32]) {
    let n = arr.len();
    if n <= 1 {
        return;
    }
    let mut buf = vec![0u32; n];
    fast_radix_sort_with_buf(arr, &mut buf);
}

/// Same as [`fast_radix_sort`] but reuses caller-provided scratch space
/// (`buf.len() >= arr.len()`). Saves the 400 MB-class alloc at 100 M ([3]).
pub fn fast_radix_sort_with_buf(arr: &mut [i32], buf: &mut [u32]) {
    let n = arr.len();
    assert!(buf.len() >= n, "scratch buffer too small");
    if n <= 1 {
        return;
    }

    // Ping-pong between `arr` and the caller's scratch. Between passes `arr`
    // holds raw u32 keys, so view it as u32: i32 and u32 have identical size
    // and alignment, and every bit pattern is valid for both.
    //
    // SAFETY: the cast preserves length, alignment, and provenance; the
    // resulting unique borrow covers exactly `arr` for the rest of the call.
    let keys: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(arr.as_mut_ptr().cast::<u32>(), n) };
    let scratch: &mut [u32] = &mut buf[..n];

    let t = rayon::current_num_threads().max(1);
    // [5][8]: parallelism*2 chunks. Deviation from Java noted: Java clamps
    // chunk *count* by the 500 K task-split threshold (ForkJoin tree
    // overhead); with rayon's flat `par_iter` a chunk is one task, so
    // oversplitting costs nothing and clamping only idles threads
    // (at 1 M / 4 threads the literal rule yields 2 chunks!). Serial
    // fallback below THRESHOLD is kept.
    let mut chunks = (t * 2).max(1).min(n);
    if n <= THRESHOLD {
        chunks = 1;
    }
    let chunk = n.div_ceil(chunks);

    // Fused counting trades a DRAM re-read for L1-hot increments; it only
    // wins once the array no longer fits in LLC, and the private row set must
    // stay affordable at high thread counts.
    let fuse_enabled = n >= FUSE_MIN_N
        && chunks
            .saturating_mul(chunks)
            .saturating_mul(BUCKETS)
            .saturating_mul(std::mem::size_of::<usize>())
            <= FUSE_ROW_BUDGET;

    // [6] one parallel pre-scan over the plain i32 bit patterns: pass-0 rows
    // + all four globals (the MSB histogram applies the sign XOR).
    let (mut h0, g) = prescan(keys, n, chunks, chunk);

    // Which passes will actually scatter? The last one can store un-biased
    // keys when it lands in `arr`, removing the final copy-back entirely.
    let executed: Vec<bool> = g.iter().map(|global| !global.contains(&n)).collect();
    let Some(last_pass) = executed.iter().rposition(|&e| e) else {
        // Every byte is uniform: all keys are equal and `arr` is untouched.
        return;
    };

    // [4] Scatter buffers: one set per chunk, allocated once and reused by
    // every pass (stale contents are never read; `counts` resets per pass).
    let mut bufs: Vec<Vec<u32>> = vec![vec![0u32; BUCKETS * BUFFER_SIZE]; chunks];

    let mut live_in_arr = true;
    let mut live_biased = false; // arr starts as plain i32 bit patterns
    let mut fused: Option<Vec<[usize; BUCKETS]>> = None;

    for (pass, global) in g.iter().enumerate() {
        let shift = pass as u32 * BITS;

        // [2] uniform skip. Any fused rows belong to the next executed pass
        // and stay valid: a skipped pass does not move data.
        if !executed[pass] {
            continue;
        }

        // Per-chunk histogram of the CURRENT array. Pass 0 comes from the
        // pre-scan; later passes normally come from the previous scatter's
        // fused counting (L1-hot), with `count_pass` as the fallback.
        if pass > 0 {
            let xor = if live_biased { 0 } else { BIAS };
            h0 = match fused.take() {
                Some(rows) => {
                    #[cfg(test)]
                    {
                        let live: &[u32] = if live_in_arr { keys } else { scratch };
                        assert_eq!(
                            rows,
                            count_rows(live, chunks, chunk, shift, xor),
                            "fused rows disagree with an explicit count (pass {pass})"
                        );
                    }
                    rows
                }
                None => {
                    let live: &[u32] = if live_in_arr { keys } else { scratch };
                    count_pass(live, chunks, chunk, shift, xor)
                }
            };
        }

        let mut global_offsets = [0usize; BUCKETS];
        for i in 1..BUCKETS {
            global_offsets[i] = global_offsets[i - 1] + global[i - 1];
        }

        // Scatter offsets per chunk.
        let mut thread_offsets = vec![[0usize; BUCKETS]; chunks];
        for j in 0..BUCKETS {
            let mut cur = global_offsets[j];
            for c in 0..chunks {
                thread_offsets[c][j] = cur;
                cur += h0[c][j];
            }
        }

        let src_bias = if live_biased { 0 } else { BIAS };
        // Can this pass write the final un-biased result straight into arr?
        let unbias = pass == last_pass && !live_in_arr;
        // While writing this pass, count the byte of the next pass that will
        // actually execute, so it needs no full re-read.
        let next_shift = if fuse_enabled {
            (pass + 1..4)
                .find(|&q| executed[q])
                .map(|q| q as u32 * BITS)
        } else {
            None
        };
        fused = if live_in_arr {
            scatter(
                keys,
                scratch,
                n,
                chunks,
                chunk,
                shift,
                &thread_offsets,
                src_bias,
                unbias,
                next_shift,
                &mut bufs,
            )
        } else {
            scatter(
                scratch,
                keys,
                n,
                chunks,
                chunk,
                shift,
                &thread_offsets,
                src_bias,
                unbias,
                next_shift,
                &mut bufs,
            )
        };
        live_in_arr = !live_in_arr;
        live_biased = !unbias;
    }

    // Odd number of executed passes: the live data sits in scratch, biased.
    // When the last pass lands in `arr` it already wrote un-biased keys.
    debug_assert!(!(live_in_arr && live_biased), "arr left biased");
    if !live_in_arr {
        keys.par_iter_mut()
            .zip(scratch.par_iter())
            .for_each(|(dst, &key)| *dst = key ^ BIAS);
    }
}

/// [6] Pre-scan of plain i32 bit patterns: pass-0 per-chunk rows + four
/// global histograms. The MSB histogram applies the sign-bit XOR ([1]).
fn prescan(
    a: &[u32],
    n: usize,
    chunks: usize,
    chunk: usize,
) -> (Vec<[usize; BUCKETS]>, [[usize; BUCKETS]; 4]) {
    if chunks == 1 {
        let mut h0 = [0usize; BUCKETS];
        let mut l1 = [0usize; BUCKETS];
        let mut l2 = [0usize; BUCKETS];
        let mut l3 = [0usize; BUCKETS];
        for &v in a {
            h0[(v & MASK) as usize] += 1;
            l1[((v >> 8) & MASK) as usize] += 1;
            l2[((v >> 16) & MASK) as usize] += 1;
            l3[((v >> 24) ^ MSB_XOR) as usize] += 1;
        }
        return (vec![h0], [h0, l1, l2, l3]);
    }
    let rows: Vec<[[usize; BUCKETS]; 4]> = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let s = (c * chunk).min(n);
            let e = (s + chunk).min(n);
            let mut h = [[0usize; BUCKETS]; 4];
            for &v in &a[s..e] {
                h[0][(v & MASK) as usize] += 1;
                h[1][((v >> 8) & MASK) as usize] += 1;
                h[2][((v >> 16) & MASK) as usize] += 1;
                h[3][((v >> 24) ^ MSB_XOR) as usize] += 1;
            }
            h
        })
        .collect();
    let mut h0 = vec![[0usize; BUCKETS]; chunks];
    let mut globals = [[0usize; BUCKETS]; 4];
    for (c, h) in rows.into_iter().enumerate() {
        h0[c] = h[0];
        for p in 0..4 {
            for i in 0..BUCKETS {
                globals[p][i] += h[p][i];
            }
        }
    }
    (h0, globals)
}

/// Per-pass per-chunk histogram of the live array (passes 1-3). `xor` is
/// `BIAS` while the live data is still plain i32, else 0.
fn count_pass(
    live: &[u32],
    chunks: usize,
    chunk: usize,
    shift: u32,
    xor: u32,
) -> Vec<[usize; BUCKETS]> {
    #[cfg(test)]
    COUNT_PASS_CALLS.with(|c| c.set(c.get() + 1));
    count_rows(live, chunks, chunk, shift, xor)
}

fn count_rows(
    live: &[u32],
    chunks: usize,
    chunk: usize,
    shift: u32,
    xor: u32,
) -> Vec<[usize; BUCKETS]> {
    let n = live.len();
    if chunks == 1 {
        let mut h = [0usize; BUCKETS];
        for &v in live {
            h[(((v ^ xor) >> shift) & MASK) as usize] += 1;
        }
        return vec![h];
    }
    (0..chunks)
        .into_par_iter()
        .map(|c| {
            let s = (c * chunk).min(n);
            let e = (s + chunk).min(n);
            let mut h = [0usize; BUCKETS];
            for &v in &live[s..e] {
                h[(((v ^ xor) >> shift) & MASK) as usize] += 1;
            }
            h
        })
        .collect()
}

/// Parallel buffered scatter `src -> dst` ([4][9]).
///
/// `src_bias` is folded into every key as it is read, normalising plain i32
/// input to the biased key space; `unbias` reverses it during the flush so
/// the final pass can write directly into `arr` ([1]).
///
/// When `next_shift` is set, each flushed run also counts that byte into
/// per-destination-chunk rows. Returning those rows lets the next executed
/// pass skip `count_pass`: the values are still hot in the scatter buffers.
///
/// `bufs` holds one `BUCKETS * BUFFER_SIZE` buffer per chunk, reused across
/// passes.
#[allow(clippy::too_many_arguments)]
fn scatter(
    src: &[u32],
    dst: &mut [u32],
    n: usize,
    chunks: usize,
    chunk: usize,
    shift: u32,
    thread_offsets: &[[usize; BUCKETS]],
    src_bias: u32,
    unbias: bool,
    next_shift: Option<u32>,
    bufs: &mut [Vec<u32>],
) -> Option<Vec<[usize; BUCKETS]>> {
    debug_assert_eq!(bufs.len(), chunks);
    if chunks == 1 {
        // Serial buffered path (also the THRESHOLD fallback [8]).
        let buffers = &mut bufs[0];
        let mut my = thread_offsets[0]; // [9] local copy
        let mut counts = [0usize; BUCKETS];
        let mut h_next = next_shift.map(|_| vec![[0usize; BUCKETS]; 1]);
        for &raw in src {
            let v = raw ^ src_bias;
            let bk = ((v >> shift) & MASK) as usize;
            buffers[bk * BUFFER_SIZE + counts[bk]] = v;
            counts[bk] += 1;
            if counts[bk] == BUFFER_SIZE {
                let at = my[bk];
                let base = bk * BUFFER_SIZE;
                if unbias {
                    for (d, &k) in dst[at..at + BUFFER_SIZE]
                        .iter_mut()
                        .zip(&buffers[base..base + BUFFER_SIZE])
                    {
                        *d = k ^ BIAS;
                    }
                } else {
                    dst[at..at + BUFFER_SIZE].copy_from_slice(&buffers[base..base + BUFFER_SIZE]);
                }
                if let (Some(ns), Some(rows)) = (next_shift, h_next.as_mut()) {
                    fuse_count(&buffers[base..base + BUFFER_SIZE], at, chunk, ns, rows);
                }
                my[bk] += BUFFER_SIZE;
                counts[bk] = 0;
            }
        }
        for bk in 0..BUCKETS {
            let cnt = counts[bk];
            if cnt > 0 {
                let at = my[bk];
                let base = bk * BUFFER_SIZE;
                if unbias {
                    for (d, &k) in dst[at..at + cnt].iter_mut().zip(&buffers[base..base + cnt]) {
                        *d = k ^ BIAS;
                    }
                } else {
                    dst[at..at + cnt].copy_from_slice(&buffers[base..base + cnt]);
                }
                if let (Some(ns), Some(rows)) = (next_shift, h_next.as_mut()) {
                    fuse_count(&buffers[base..base + cnt], at, chunk, ns, rows);
                }
            }
        }
        return h_next;
    }
    #[derive(Clone, Copy)]
    struct DstPtr(*mut u32);
    // SAFETY: thread_offsets partitions dst into disjoint per-chunk ranges;
    // par_iter joins before return.
    unsafe impl Send for DstPtr {}
    unsafe impl Sync for DstPtr {}
    let dst_ptr = DstPtr(dst.as_mut_ptr());
    let locals: Vec<Option<Vec<[usize; BUCKETS]>>> = bufs
        .par_iter_mut()
        .enumerate()
        .map(|(c, buffers)| {
            // Copy the whole wrapper by value (new name avoids the
            // redundant-locals lint): guarantees the closure captures
            // `DstPtr` (which is Sync) rather than its raw-pointer field.
            let my_dst = dst_ptr;
            let s = (c * chunk).min(n);
            let e = (s + chunk).min(n);
            let mut my = thread_offsets[c]; // [9] local copy, no 2-D traffic
            let mut counts = [0usize; BUCKETS];
            let mut h_next = next_shift.map(|_| vec![[0usize; BUCKETS]; chunks]);
            for &raw in &src[s..e] {
                let v = raw ^ src_bias;
                let bk = ((v >> shift) & MASK) as usize;
                buffers[bk * BUFFER_SIZE + counts[bk]] = v;
                counts[bk] += 1;
                if counts[bk] == BUFFER_SIZE {
                    // SAFETY: each chunk owns a disjoint sub-range of dst and
                    // flushes stay within it (thread_offsets + counts).
                    unsafe {
                        flush_parallel(
                            my_dst.0,
                            my[bk],
                            buffers,
                            bk * BUFFER_SIZE,
                            BUFFER_SIZE,
                            unbias,
                        );
                    }
                    if let (Some(ns), Some(rows)) = (next_shift, h_next.as_mut()) {
                        fuse_count(
                            &buffers[bk * BUFFER_SIZE..bk * BUFFER_SIZE + BUFFER_SIZE],
                            my[bk],
                            chunk,
                            ns,
                            rows,
                        );
                    }
                    my[bk] += BUFFER_SIZE;
                    counts[bk] = 0;
                }
            }
            for bk in 0..BUCKETS {
                let cnt = counts[bk];
                if cnt > 0 {
                    // SAFETY: same disjoint-range argument as above.
                    unsafe {
                        flush_parallel(my_dst.0, my[bk], buffers, bk * BUFFER_SIZE, cnt, unbias);
                    }
                    if let (Some(ns), Some(rows)) = (next_shift, h_next.as_mut()) {
                        fuse_count(
                            &buffers[bk * BUFFER_SIZE..bk * BUFFER_SIZE + cnt],
                            my[bk],
                            chunk,
                            ns,
                            rows,
                        );
                    }
                }
            }
            h_next
        })
        .collect();

    // Merge the per-source-chunk private rows into destination-chunk rows.
    let mut merged = next_shift.map(|_| vec![[0usize; BUCKETS]; chunks]);
    if let Some(dst_rows) = merged.as_mut() {
        for local in locals.into_iter().flatten() {
            for (dst_row, src_row) in dst_rows.iter_mut().zip(local.iter()) {
                for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                    *d += s;
                }
            }
        }
    }
    merged
}

/// Counts the next executed pass's byte for one flushed run, attributing
/// each value to its destination chunk. A run is contiguous, so it crosses
/// at most one chunk boundary unless `chunk` is smaller than the buffer.
#[inline]
fn fuse_count(keys: &[u32], at: usize, chunk: usize, shift: u32, rows: &mut [[usize; BUCKETS]]) {
    let end_all = at + keys.len();
    let mut i = 0;
    while i < keys.len() {
        let dest = (at + i) / chunk;
        let end = ((dest + 1) * chunk).min(end_all) - at;
        let row = &mut rows[dest];
        for &v in &keys[i..end] {
            row[((v >> shift) & MASK) as usize] += 1;
        }
        i = end;
    }
}

/// Writes one buffered bucket run to `dst + at`, optionally un-biasing.
///
/// # Safety
/// `at..at + len` must be writable and must not overlap `buf`.
#[inline]
unsafe fn flush_parallel(
    dst: *mut u32,
    at: usize,
    buf: &[u32],
    base: usize,
    len: usize,
    unbias: bool,
) {
    let d = std::slice::from_raw_parts_mut(dst.add(at), len);
    if unbias {
        for (slot, &key) in d.iter_mut().zip(&buf[base..base + len]) {
            *slot = key ^ BIAS;
        }
    } else {
        std::ptr::copy_nonoverlapping(buf.as_ptr().add(base), d.as_mut_ptr(), len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::{assert_sorted_vs_std, random_vec};

    fn count_pass_calls<F: FnOnce()>(f: F) -> usize {
        COUNT_PASS_CALLS.with(|c| c.set(0));
        f();
        COUNT_PASS_CALLS.with(|c| c.get())
    }

    #[test]
    fn matches_std_random_and_negatives() {
        for seed in [101, 202] {
            let src = random_vec(20_000, -1_000_000, 1_000_000, seed);
            let mut v = src.clone();
            fast_radix_sort(&mut v);
            assert_sorted_vs_std(&src, &v);
        }
        // Full-range incl. extremes (sign-bit path [1]).
        let src = vec![i32::MIN, i32::MAX, 0, -1, 1, i32::MIN + 1, i32::MAX - 1];
        let mut v = src.clone();
        fast_radix_sort(&mut v);
        assert_sorted_vs_std(&src, &v);
    }

    #[test]
    fn uniform_and_sorted_inputs_skip_cleanly() {
        let src = vec![42; 5000];
        let mut v = src.clone();
        fast_radix_sort(&mut v);
        assert_sorted_vs_std(&src, &v);
        let mut s: Vec<i32> = (0..5000).collect();
        let src = s.clone();
        fast_radix_sort(&mut s);
        assert_sorted_vs_std(&src, &s);
    }

    #[test]
    fn with_buf_reuses_scratch_and_matches_sort() {
        let src = random_vec(50_000, -1_000_000, 1_000_000, 303);
        let mut expected = src.clone();
        fast_radix_sort(&mut expected);

        let mut v = src.clone();
        let mut scratch = vec![0u32; src.len()];
        fast_radix_sort_with_buf(&mut v, &mut scratch);
        assert_eq!(v, expected);
        assert_sorted_vs_std(&src, &v);

        // Dirty scratch must not leak into the result.
        scratch.fill(0xDEAD_BEEF);
        let mut v = src.clone();
        fast_radix_sort_with_buf(&mut v, &mut scratch);
        assert_sorted_vs_std(&src, &v);
    }

    #[test]
    fn skipped_passes_and_copy_back_paths() {
        // Low byte only: passes 1-3 uniform -> one scatter (dest scratch) ->
        // parallel copy-back.
        let src: Vec<i32> = (0..20_000).map(|i| i % 251).collect();
        let mut v = src.clone();
        fast_radix_sort(&mut v);
        assert_sorted_vs_std(&src, &v);

        // Second byte only: pass 0 uniform, pass 1 reads plain arr and must
        // normalise the sign bias itself -> copy-back.
        let src: Vec<i32> = (0..20_000).map(|i| (i % 251) << 8).collect();
        let mut v = src.clone();
        fast_radix_sort(&mut v);
        assert_sorted_vs_std(&src, &v);

        // Low two bytes only: passes 0-1 run and the last one lands in arr,
        // so it must store un-biased keys directly (no copy-back).
        let src: Vec<i32> = (0..20_000).map(|i| (i * 37) % 65_536).collect();
        let mut v = src.clone();
        fast_radix_sort(&mut v);
        assert_sorted_vs_std(&src, &v);

        // MSB only: passes 0-2 skipped; the source is still plain arr.
        let src: Vec<i32> = (0..20_000).map(|i| (i % 100) * 0x0100_0000).collect();
        let mut v = src.clone();
        fast_radix_sort(&mut v);
        assert_sorted_vs_std(&src, &v);
    }

    #[test]
    fn parallel_path_with_fused_histograms() {
        // n > THRESHOLD exercises the parallel scatter and the fused
        // per-destination-chunk histogram counting.
        let src = random_vec(600_000, -1_000_000, 1_000_000, 404);
        let mut v = src.clone();
        let mut scratch = vec![0u32; src.len()];
        fast_radix_sort_with_buf(&mut v, &mut scratch);
        assert_sorted_vs_std(&src, &v);
    }

    #[test]
    fn fusion_carries_across_a_skipped_pass() {
        // Bytes 0 and 2 vary, bytes 1 and 3 are uniform: passes 0 and 2 run.
        // Pass 0's scatter must fuse-count byte 2, so no explicit re-read.
        for n in [20_000usize, 600_000] {
            let src: Vec<i32> = (0..n as i32)
                .map(|i| ((i * 7) % 251) | (((i * 13) % 97) << 16))
                .collect();
            let mut v = src.clone();
            let calls = count_pass_calls(|| fast_radix_sort(&mut v));
            assert_sorted_vs_std(&src, &v);
            assert_eq!(calls, 0, "pass 2 re-read the array (n = {n})");
        }
    }

    #[test]
    fn many_chunks_fused_parallel() {
        // 16 threads -> 32 chunks: flushes straddle chunk boundaries often,
        // and fused rows are merged from 32 sources (still within
        // FUSE_ROW_BUDGET, so fusion stays on and is cross-checked).
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap();
        pool.install(|| {
            for seed in [505, 606] {
                let src = random_vec(600_000, i32::MIN, i32::MAX, seed);
                let mut v = src.clone();
                fast_radix_sort(&mut v);
                assert_sorted_vs_std(&src, &v);
            }
        });
    }

    #[test]
    fn oversized_scratch_buffer() {
        let src = random_vec(10_000, -50_000, 50_000, 707);
        let mut v = src.clone();
        let mut scratch = vec![0xFFFF_FFFFu32; src.len() + 1234];
        fast_radix_sort_with_buf(&mut v, &mut scratch);
        assert_sorted_vs_std(&src, &v);
    }
}
