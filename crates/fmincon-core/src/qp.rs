use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QpMethod {
    ActiveSet,
    InteriorPoint,
}

// A bound contributes just one nonzero to the Schur complement.
#[derive(Clone, Copy)]
struct Row<'a> {
    offset: usize,
    coeff: &'a [f64],
    rhs: f64,
    index: usize,
    fixed: bool,
}
impl Row<'_> {
    fn eval(&self, x: &[f64]) -> f64 {
        dot(self.coeff, &x[self.offset..self.offset + self.coeff.len()])
    }
    fn add(&self, x: &mut [f64], alpha: f64) {
        for (v, &c) in x[self.offset..].iter_mut().zip(self.coeff) {
            *v += alpha * c;
        }
    }
}

#[derive(Clone, Copy)]
enum Rows<'a> {
    Mixed(&'a [Row<'a>]),
    Dense(Linear<'a>),
}
impl Rows<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Mixed(rows) => rows.len(),
            Self::Dense(l) => l.b.len(),
        }
    }
    fn get(&self, i: usize, n: usize) -> Row<'_> {
        match self {
            Self::Mixed(rows) => rows[i],
            Self::Dense(l) => Row {
                offset: 0,
                coeff: &l.a[i * n..(i + 1) * n],
                rhs: l.b[i],
                index: i,
                fixed: false,
            },
        }
    }
}

struct Qp<'a> {
    h: &'a [f64],
    g: &'a [f64],
    rows: Rows<'a>,
    eq: usize,
}

struct Point {
    x: Vec<f64>,
    z: Vec<f64>,
    grad: Vec<f64>,
    residual: Vec<f64>,
    violation: f64,
    optimality: f64,
}

impl Qp<'_> {
    fn measure(&self, p: &mut Point) {
        let n = self.g.len();
        for ((v, row), g) in p.grad.iter_mut().zip(self.h.chunks_exact(n)).zip(self.g) {
            *v = dot(row, &p.x) + g;
        }
        p.violation = 0.;
        p.optimality = 0.;
        for i in 0..self.rows.len() {
            let row = self.rows.get(i, n);
            let r = row.eval(&p.x) - row.rhs;
            p.residual[i] = r;
            row.add(&mut p.grad, p.z[i]);
            if i < self.eq {
                p.violation = p.violation.max(r.abs());
            } else {
                p.violation = p.violation.max(r);
                p.optimality = p.optimality.max(-p.z[i]).max((r * p.z[i]).abs());
            }
        }
        p.optimality = p.optimality.max(norm_inf(&p.grad));
        if !p
            .grad
            .iter()
            .chain(&p.residual)
            .chain(&p.z)
            .chain(&p.x)
            .all(|v| v.is_finite())
        {
            p.optimality = f64::INFINITY;
        }
    }

    // The condensed system has one row per primal variable and working equality.
    fn step(
        &self,
        p: &Point,
        w: &mut System,
        set: &[usize],
        barrier: Option<(&[f64], &[f64])>,
    ) -> bool {
        let n = self.g.len();
        let d = n + set.len();
        let a = &mut w.matrix[..d * d];
        let b = &mut w.rhs[..d];
        for shift in [0., 1e-12, 1e-8] {
            a.fill(0.);
            for i in 0..n {
                a[i * d..i * d + n].copy_from_slice(&self.h[i * n..i * n + n]);
                a[i * d + i] += shift;
                b[i] = -p.grad[i];
            }
            for (j, &k) in set.iter().enumerate() {
                let row = self.rows.get(k, n);
                let i = n + j;
                row.add(&mut a[i * d..i * d + n], 1.);
                for (c, &v) in row.coeff.iter().enumerate() {
                    a[(row.offset + c) * d + i] = v;
                }
                a[i * d + i] = -shift;
                b[i] = -p.residual[k];
            }
            if let Some((s, q)) = barrier {
                for j in 0..self.rows.len() - self.eq {
                    let row = self.rows.get(self.eq + j, n);
                    let ratio = p.z[self.eq + j] / s[j];
                    row.add(b, -q[j]);
                    for (c, &v) in row.coeff.iter().enumerate() {
                        if v != 0. {
                            row.add(&mut a[(row.offset + c) * d..], ratio * v);
                        }
                    }
                }
            }
            if kkt(a, b) && b.iter().all(|v| v.is_finite()) {
                return true;
            }
        }
        false
    }

    fn interior(&self, p: &mut Point, opts: Options, work: &mut Workspace) -> (Status, usize) {
        let Workspace {
            set, w, s, ds, dz, ..
        } = work;
        let n = self.g.len();
        let m = self.rows.len() - self.eq;
        set.clear();
        set.extend(0..self.eq);
        for (j, v) in s.iter_mut().enumerate() {
            let row = self.rows.get(self.eq + j, n);
            *v = (row.rhs - row.eval(&p.x)).max(1.);
        }
        p.z.fill(0.);
        p.z[self.eq..].fill(1.);
        for iter in 0..=opts.max_iter {
            self.measure(p);
            if !p.optimality.is_finite() {
                return (Status::NumericalFailure, iter);
            }
            let z = &p.z[self.eq..];
            let mu = dot(s, z) / m.max(1) as f64;
            if p.optimality.max(p.violation) <= opts.tol && mu <= opts.tol {
                return (Status::Converged, iter);
            }
            if iter == opts.max_iter {
                break;
            }
            let mut target = 0.;
            let mut ap = 1.;
            let mut ad = 1.;
            for pass in 0..=usize::from(m > 0) {
                for j in 0..m {
                    let product = if pass == 0 { 0. } else { ds[j] * dz[j] };
                    dz[j] = (z[j] * p.residual[self.eq + j] + target - product) / s[j];
                }
                if !self.step(p, w, set, Some((s, dz))) {
                    return (Status::NumericalFailure, iter);
                }
                for j in 0..self.rows.len() - self.eq {
                    let row = self.rows.get(self.eq + j, n);
                    let dx = row.eval(&w.rhs);
                    ds[j] = -s[j] - p.residual[self.eq + j] - dx;
                    dz[j] += z[j] * dx / s[j];
                }
                let fraction = if pass == 0 { 1. } else { 0.995 };
                ap = limit(s, ds, fraction);
                ad = limit(z, dz, fraction);
                if pass == 0 && m > 0 {
                    let aff = (0..m)
                        .map(|j| (s[j] + ap * ds[j]) * (z[j] + ad * dz[j]))
                        .sum::<f64>()
                        / m as f64;
                    target = mu * (aff / mu).clamp(0., 1.).powi(3);
                }
            }
            for i in 0..n {
                p.x[i] += ap * w.rhs[i];
            }
            for i in 0..self.eq {
                p.z[i] += ad * w.rhs[n + i];
            }
            for j in 0..m {
                s[j] += ap * ds[j];
                p.z[self.eq + j] += ad * dz[j];
            }
        }
        (Status::MaxIterations, opts.max_iter)
    }
}

fn limit(x: &[f64], d: &[f64], fraction: f64) -> f64 {
    x.iter()
        .zip(d)
        .filter(|(_, v)| **v < 0.)
        .fold(1f64, |a, (x, v)| a.min(-fraction * x / v))
}

struct System {
    matrix: Vec<f64>,
    rhs: Vec<f64>,
}
impl System {
    fn new(n: usize) -> Self {
        Self {
            matrix: vec![0.; n * n],
            rhs: vec![0.; n],
        }
    }
}

struct Workspace {
    w: System,
    set: Vec<usize>,
    active: Vec<bool>,
    s: Vec<f64>,
    ds: Vec<f64>,
    dz: Vec<f64>,
    eye: Vec<f64>,
    projection_g: Vec<f64>,
}
impl Workspace {
    fn new(n: usize, eq: usize, m: usize, active: bool) -> Self {
        let extra = if active { n.min(m - eq) } else { 0 };
        Self {
            w: System::new(n + eq + extra),
            set: Vec::with_capacity(eq + extra),
            active: vec![false; m],
            s: vec![0.; m - eq],
            ds: vec![0.; m - eq],
            dz: vec![0.; m - eq],
            eye: Vec::new(),
            projection_g: vec![0.; n],
        }
    }
}

// SQP already represents all bounds as rows. Borrow its current linearization
// and keep the working set, projection and KKT buffers across subproblems.
pub(super) struct Subproblem {
    work: Workspace,
    point: Point,
}
impl Subproblem {
    pub(super) fn new(n: usize, eq: usize, m: usize) -> Self {
        Self {
            work: Workspace::new(n, eq, m, true),
            point: Point {
                x: vec![0.; n],
                z: vec![0.; m],
                grad: vec![0.; n],
                residual: vec![0.; m],
                violation: 0.,
                optimality: 0.,
            },
        }
    }
    pub(super) fn solve(
        &mut self,
        h: &[f64],
        g: &[f64],
        linear: Linear,
        opts: Options,
    ) -> Option<(&[f64], &[f64])> {
        let qp = Qp {
            h,
            g,
            rows: Rows::Dense(linear),
            eq: linear.eq,
        };
        self.point.x.fill(0.);
        self.point.z.fill(0.);
        let (status, _) = qp.active(&mut self.point, opts, &mut self.work);
        (status == Status::Converged).then_some((&self.point.x, &self.point.z))
    }
}

impl Qp<'_> {
    fn active(&self, p: &mut Point, opts: Options, work: &mut Workspace) -> (Status, usize) {
        let n = self.g.len();
        let mut used = 0;
        self.measure(p);
        if p.violation > opts.tol && self.eq < self.rows.len() {
            // Project the infeasible initial point onto the feasible polyhedron.
            let mut eye = std::mem::take(&mut work.eye);
            eye.resize(n * n, 0.);
            for j in 0..n {
                eye[j * n + j] = 1.;
            }
            let mut g = std::mem::take(&mut work.projection_g);
            for (v, x) in g.iter_mut().zip(&p.x) {
                *v = -x;
            }
            let projection = Qp {
                g: &g,
                h: &eye,
                ..*self
            };
            let (status, it) = projection.interior(p, opts, work);
            work.eye = eye;
            work.projection_g = g;
            used = it;
            p.z.fill(0.);
            self.measure(p);
            if p.violation > opts.tol {
                return (status, used);
            }
        }
        let Workspace { set, active, w, .. } = work;
        set.clear();
        set.extend(0..self.eq);
        active.fill(false);
        for iter in used..=opts.max_iter {
            self.measure(p);
            if !p.optimality.is_finite() {
                return (Status::NumericalFailure, iter);
            }
            if p.optimality.max(p.violation) <= opts.tol {
                return (Status::Converged, iter);
            }
            if iter == opts.max_iter {
                break;
            }
            if n + set.len() > w.rhs.len() {
                return (Status::Stalled, iter);
            }
            if !self.step(p, w, set, None) {
                return (Status::NumericalFailure, iter);
            }
            let mut blocker = None;
            let mut alpha = 1.;
            for (i, &used) in active.iter().enumerate().skip(self.eq) {
                let row = self.rows.get(i, n);
                if used {
                    continue;
                }
                let den = row.eval(&w.rhs);
                if den > 0. && den * alpha > -p.residual[i] {
                    alpha = (-p.residual[i] / den).max(0.);
                    blocker = Some(i);
                }
            }
            for i in 0..n {
                p.x[i] += alpha * w.rhs[i];
            }
            for (j, &i) in set.iter().enumerate() {
                p.z[i] += alpha * w.rhs[n + j];
            }
            if let Some(i) = blocker {
                set.push(i);
                active[i] = true;
            } else if let Some((j, &i)) = set
                .iter()
                .enumerate()
                .skip(self.eq)
                .filter(|(_, i)| p.z[**i] < -opts.tol)
                .min_by(|(_, a), (_, b)| p.z[**a].total_cmp(&p.z[**b]))
            {
                active[i] = false;
                p.z[i] = 0.;
                set.swap_remove(j);
            }
        }
        (Status::MaxIterations, opts.max_iter)
    }
}

/// Minimize 0.5 x' H x + g' x for symmetric positive semidefinite H.
/// Multipliers correspond to linear rows, lower bounds, then upper bounds.
pub fn qp_dual(
    h: &[f64],
    g: &[f64],
    linear: Linear,
    bounds: Bounds,
    x0: &[f64],
    method: QpMethod,
    opts: Options,
) -> (Solution, Vec<f64>) {
    let n = g.len();
    let m = linear.b.len();
    if n == 0
        || x0.len() != n
        || h.len() != n * n
        || linear.a.len() != n * m
        || linear.eq > m
        || !bounds.valid(n)
        || !opts.tol.is_finite()
        || opts.tol <= 0.
        || !h
            .iter()
            .chain(g)
            .chain(linear.a)
            .chain(linear.b)
            .chain(x0)
            .all(|v| v.is_finite())
        || (0..n).any(|i| (0..i).any(|j| h[i * n + j] != h[j * n + i]))
    {
        return (Solution::invalid(), vec![]);
    }
    let mut rows = Vec::with_capacity(m + 2 * n);
    for i in 0..m {
        rows.push(Row {
            offset: 0,
            coeff: &linear.a[i * n..(i + 1) * n],
            rhs: linear.b[i],
            index: i,
            fixed: false,
        });
    }
    let mut eq = linear.eq;
    for i in 0..n {
        let l = bounds.lower[i];
        let u = bounds.upper[i];
        if l == u {
            rows.push(Row {
                offset: i,
                coeff: &[1.],
                rhs: u,
                index: m + n + i,
                fixed: true,
            });
            let last = rows.len() - 1;
            rows.swap(eq, last);
            eq += 1;
        } else {
            if l.is_finite() {
                rows.push(Row {
                    offset: i,
                    coeff: &[-1.],
                    rhs: -l,
                    index: m + i,
                    fixed: false,
                });
            }
            if u.is_finite() {
                rows.push(Row {
                    offset: i,
                    coeff: &[1.],
                    rhs: u,
                    index: m + n + i,
                    fixed: false,
                });
            }
        }
    }
    let problem = Qp {
        h,
        g,
        rows: Rows::Mixed(&rows),
        eq,
    };
    let mut p = Point {
        x: x0.to_vec(),
        z: vec![0.; rows.len()],
        grad: vec![0.; n],
        residual: vec![0.; rows.len()],
        violation: 0.,
        optimality: 0.,
    };
    let mut work = Workspace::new(n, eq, rows.len(), method == QpMethod::ActiveSet);
    let (status, iterations) = match method {
        QpMethod::ActiveSet => problem.active(&mut p, opts, &mut work),
        QpMethod::InteriorPoint => problem.interior(&mut p, opts, &mut work),
    };
    let mut dual = vec![0.; m + 2 * n];
    for (row, z) in rows.iter().zip(p.z) {
        if row.fixed && z < 0. {
            dual[row.index - n] = -z;
        } else {
            dual[row.index] = z;
        }
    }
    let value = h
        .chunks_exact(n)
        .zip(&p.x)
        .zip(g)
        .map(|((row, x), g)| x * (0.5 * dot(row, &p.x) + g))
        .sum();
    (
        Solution {
            x: p.x,
            value,
            iterations,
            status,
            optimality: p.optimality,
            violation: p.violation,
        },
        dual,
    )
}

pub fn quadprog(
    h: &[f64],
    g: &[f64],
    linear: Linear,
    bounds: Bounds,
    x0: &[f64],
    method: QpMethod,
    opts: Options,
) -> Solution {
    qp_dual(h, g, linear, bounds, x0, method, opts).0
}

/// Minimize half the squared residual via the normal equations.
pub fn lsqlin(
    design: &[f64],
    target: &[f64],
    linear: Linear,
    bounds: Bounds,
    x0: &[f64],
    method: QpMethod,
    opts: Options,
) -> Solution {
    let n = x0.len();
    if n == 0 || design.len() != n * target.len() {
        return Solution::invalid();
    }
    let mut h = vec![0.; n * n];
    let mut g = vec![0.; n];
    for (a, t) in design.chunks_exact(n).zip(target) {
        for j in 0..n {
            g[j] -= a[j] * t;
            for i in 0..=j {
                h[j * n + i] += a[j] * a[i];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            h[j * n + i] = h[i * n + j];
        }
    }
    let mut sol = quadprog(&h, &g, linear, bounds, x0, method, opts);
    if sol.status != Status::InvalidInput {
        sol.value = 0.5
            * design
                .chunks_exact(n)
                .zip(target)
                .map(|(a, t)| (dot(a, &sol.x) - t).powi(2))
                .sum::<f64>();
    }
    sol
}

#[cfg(test)]
mod tests {
    use super::*;
    const METHODS: [QpMethod; 2] = [QpMethod::ActiveSet, QpMethod::InteriorPoint];
    const NONE: Linear = Linear {
        a: &[],
        b: &[],
        eq: 0,
    };
    #[test]
    fn active_linear_row_and_duals() {
        for method in METHODS {
            let (s, z) = qp_dual(
                &[2., 0., 0., 2.],
                &[-4., 0.],
                Linear {
                    a: &[1., 1., 1., 0.],
                    b: &[1., 0.75],
                    eq: 1,
                },
                Bounds {
                    lower: &[0.; 2],
                    upper: &[1.; 2],
                },
                &[-2., 3.],
                method,
                Options::default(),
            );
            assert_eq!(s.status, Status::Converged, "{s:?}");
            assert!((s.x[0] - 0.75).abs() < 1e-8 && (s.x[1] - 0.25).abs() < 1e-8);
            assert!((z[0] + 0.5).abs() < 1e-7 && (z[1] - 3.).abs() < 1e-7);
            assert!((s.value + 2.375).abs() < 1e-8);
        }
    }
    #[test]
    fn fixed_and_one_sided() {
        for method in METHODS {
            let (s, z) = qp_dual(
                &[1., 0., 0., 1.],
                &[1., -3.],
                NONE,
                Bounds {
                    lower: &[1., f64::NEG_INFINITY],
                    upper: &[1., 2.],
                },
                &[0.; 2],
                method,
                Options::default(),
            );
            assert_eq!(s.status, Status::Converged, "{s:?}");
            assert!((z[0] - 2.).abs() < 1e-8 && (z[3] - 1.).abs() < 1e-7);
        }
    }
    #[test]
    fn linear_fit_residual() {
        for method in METHODS {
            let s = lsqlin(
                &[1., 0., 1., 1., 1., 2.],
                &[1., 3., 5.],
                NONE,
                Bounds {
                    lower: &[0.; 2],
                    upper: &[5., 1.],
                },
                &[0.; 2],
                method,
                Options::default(),
            );
            assert_eq!(s.status, Status::Converged, "{s:?}");
            assert!((s.x[0] - 2.).abs() < 1e-8 && (s.x[1] - 1.).abs() < 1e-8);
            assert!((s.value - 1.).abs() < 1e-8);
        }
    }
}
