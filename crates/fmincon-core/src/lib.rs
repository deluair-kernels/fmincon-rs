#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(i32)]
pub enum Status {
    Converged = 0,
    MaxIterations,
    NumericalFailure,
    Infeasible,
    Stalled,
    InvalidInput,
}
#[derive(Debug)]
pub struct Solution {
    pub x: Vec<f64>,
    pub value: f64,
    pub iterations: usize,
    pub status: Status,
    pub optimality: f64,
    pub violation: f64,
}
#[derive(Clone, Copy)]
pub struct Options {
    pub tol: f64,
    pub max_iter: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 200,
        }
    }
}
#[derive(Clone, Copy)]
pub struct Bounds<'a> {
    pub lower: &'a [f64],
    pub upper: &'a [f64],
}
impl Bounds<'_> {
    pub fn valid(self, n: usize) -> bool {
        self.lower.len() == n
            && self.upper.len() == n
            && self
                .lower
                .iter()
                .zip(self.upper)
                .all(|(&l, &u)| l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY)
    }
}
#[derive(Clone, Copy)]
pub struct Linear<'a> {
    pub a: &'a [f64],
    pub b: &'a [f64],
    pub eq: usize,
}
impl Solution {
    pub fn invalid() -> Self {
        Self {
            x: vec![],
            value: f64::NAN,
            iterations: 0,
            status: Status::InvalidInput,
            optimality: f64::INFINITY,
            violation: f64::INFINITY,
        }
    }
}
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
pub fn norm_inf(x: &[f64]) -> f64 {
    x.iter().fold(0f64, |v, a| v.max(a.abs()))
}
mod linalg;
pub use linalg::*;
mod qp;
pub use qp::*;
mod nlp;
pub use nlp::*;
mod ffi;
mod least;
pub use least::*;
