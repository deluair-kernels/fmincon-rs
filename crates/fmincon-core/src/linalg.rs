use std::collections::BTreeMap;

/// In-place row-pivoted elimination. The right-hand side receives the solution.
#[inline(always)]
pub fn solve(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    if n.checked_mul(n) != Some(a.len()) {
        return false;
    }
    // Factor two columns at a time. Delaying the trailing update lets
    // each pair of eliminations share one load and store per entry.
    for start in (0..n).step_by(2) {
        let end = (start + 2).min(n);
        for k in start..end {
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].abs() > a[p * n + k].abs() {
                    p = i
                }
            }
            if p != k {
                for j in start..n {
                    a.swap(k * n + j, p * n + j)
                }
                b.swap(k, p)
            }
            let pivot = a[k * n + k];
            if pivot == 0. || !pivot.is_finite() {
                return false;
            }
            if k != start {
                let f = a[k * n + start];
                let (prev, tail) = a.split_at_mut(k * n);
                for (v, &u) in tail[end..n].iter_mut().zip(&prev[start * n + end..]) {
                    *v -= f * u
                }
            }
            for i in k + 1..n {
                let f = a[i * n + k] / pivot;
                a[i * n + k] = f;
                if k + 1 < end {
                    a[i * n + k + 1] -= f * a[k * n + k + 1]
                }
                b[i] -= f * b[k];
            }
        }
        if end < n {
            let (top, tail) = a.split_at_mut(end * n);
            let u = &top[start * n + end..(start + 1) * n];
            let v = &top[(start + 1) * n + end..];
            for row in tail.chunks_exact_mut(n) {
                let (f, g) = (row[start], row[start + 1]);
                for ((t, &a), &b) in row[end..].iter_mut().zip(u).zip(v) {
                    *t = (*t - f * a) - g * b;
                }
            }
        }
    }
    for i in (0..n).rev() {
        b[i] = (b[i] - crate::dot(&a[i * n + i + 1..(i + 1) * n], &b[i + 1..])) / a[i * n + i];
    }
    b.iter().all(|v| v.is_finite())
}

/// Row-pivoted sparse LU with dynamic fill. Input triplets are zero-based and additive.
pub struct SparseLu {
    offsets: Vec<usize>,
    diagonal: Vec<usize>,
    factors: Vec<(usize, f64)>,
    swaps: Vec<usize>,
}
impl SparseLu {
    pub fn factor(
        n: usize,
        entries: impl IntoIterator<Item = (usize, usize, f64)>,
    ) -> Option<Self> {
        let mut rows = vec![BTreeMap::new(); n];
        for (i, j, v) in entries {
            if i >= n || j >= n || !v.is_finite() {
                return None;
            }
            *rows[i].entry(j).or_insert(0.) += v;
        }
        // Column lists hold original row identifiers, so pivoting only
        // changes the permutation. New fill is registered once per entry.
        let mut cols = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            for &j in row.keys() {
                cols[j].push(i)
            }
        }
        let mut ids: Vec<_> = (0..n).collect();
        let mut pos = ids.clone();
        let mut swaps = Vec::with_capacity(n);
        for k in 0..n {
            let candidates = std::mem::take(&mut cols[k]);
            let mut p = k;
            let mut best = 0.;
            for &id in &candidates {
                let i = pos[id];
                if i >= k {
                    let v = rows[i][&k].abs();
                    if v > best {
                        p = i;
                        best = v
                    }
                }
            }
            if best == 0. || !best.is_finite() {
                return None;
            }
            rows.swap(k, p);
            ids.swap(k, p);
            pos[ids[k]] = k;
            pos[ids[p]] = p;
            swaps.push(p);
            let (prev, rest) = rows.split_at_mut(k + 1);
            let pivot = &prev[k];
            for id in candidates {
                let i = pos[id];
                if i <= k {
                    continue;
                }
                let row = &mut rest[i - k - 1];
                let f = row[&k] / pivot[&k];
                row.insert(k, f);
                if f != 0. {
                    for (&j, &t) in pivot.range(k + 1..) {
                        if t != 0. {
                            let u = row.entry(j).or_insert_with(|| {
                                cols[j].push(id);
                                0.
                            });
                            *u -= f * t;
                            if !u.is_finite() {
                                return None;
                            }
                        }
                    }
                }
            }
        }
        let mut offsets = vec![0];
        let mut factors = Vec::new();
        let mut diagonal = Vec::with_capacity(n);
        for (i, row) in rows.into_iter().enumerate() {
            for (j, v) in row {
                if j == i {
                    diagonal.push(factors.len())
                }
                if v != 0. {
                    factors.push((j, v))
                }
            }
            offsets.push(factors.len());
        }
        Some(Self {
            offsets,
            diagonal,
            factors,
            swaps,
        })
    }
    pub fn solve(&self, b: &mut [f64]) -> bool {
        if b.len() != self.swaps.len() {
            return false;
        }
        for (i, &p) in self.swaps.iter().enumerate() {
            b.swap(i, p)
        }
        for (i, &d) in self.diagonal.iter().enumerate() {
            for &(j, v) in &self.factors[self.offsets[i]..d] {
                b[i] -= v * b[j]
            }
        }
        for (i, &d) in self.diagonal.iter().enumerate().rev() {
            for &(j, v) in &self.factors[d + 1..self.offsets[i + 1]] {
                b[i] -= v * b[j]
            }
            b[i] /= self.factors[d].1;
        }
        b.iter().all(|v| v.is_finite())
    }
}
#[inline(always)]
pub fn kkt(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    if n.checked_mul(n) != Some(a.len()) {
        return false;
    }
    if n < 64 || a.iter().filter(|&&v| v != 0.).take(a.len() / 8).count() >= a.len() / 8 {
        return solve(a, b);
    }
    SparseLu::factor(
        n,
        a.iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.)
            .map(|(i, &v)| (i / n, i % n, v)),
    )
    .is_some_and(|lu| lu.solve(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_indefinite_pivots_and_reuse() {
        let n = 80;
        let mut entries = Vec::new();
        for i in 0..n - 1 {
            entries.extend([
                (i, i + 1, 1.),
                (i + 1, i, 1.),
                (i, i, if i % 2 == 0 { 0. } else { 2. }),
            ]);
        }
        let lu = SparseLu::factor(n, entries.iter().copied()).unwrap();
        for offset in [0., 2.] {
            let x: Vec<_> = (0..n).map(|i| i as f64 - offset).collect();
            let mut a = vec![0.; n * n];
            let mut b = vec![0.; n];
            for &(i, j, v) in &entries {
                b[i] += v * x[j];
                a[i * n + j] += v
            }
            let mut c = b.clone();
            assert!(lu.solve(&mut b) && kkt(&mut a, &mut c));
            assert_eq!(x, b);
            assert_eq!(x, c);
        }
        assert!(SparseLu::factor(2, [(0, 0, 1.)]).is_none());
    }
}
