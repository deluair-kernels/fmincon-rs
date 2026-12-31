use fmincon_core::*;
use std::io::{self, Read};

fn run() -> Result<(), String> {
    let arg = std::env::args().nth(1);
    let method=match arg.as_deref(){
 Some("active")=>QpMethod::ActiveSet, Some("ip")=>QpMethod::InteriorPoint,
 _=>return Err("usage: fmincon-cli active|ip < qp.txt\nstdin: n m eq H g A b lower upper x0 (row-major)".into())};
    let mut s = String::new();
    io::stdin()
        .read_to_string(&mut s)
        .map_err(|e| e.to_string())?;
    let mut it = s.split_whitespace();
    let mut size = || {
        it.next()
            .and_then(|t| t.parse::<usize>().ok())
            .ok_or("invalid dimension")
    };
    let (n, m, eq) = (size()?, size()?, size()?);
    let mut take = |len: usize| -> Result<Vec<f64>, String> {
        if len > s.len() {
            return Err("invalid length".into());
        }
        (0..len)
            .map(|_| {
                it.next()
                    .and_then(|t| t.parse().ok())
                    .ok_or_else(|| "invalid or missing coefficient".into())
            })
            .collect()
    };
    let h = take(n.checked_mul(n).ok_or("dimension overflow")?)?;
    let g = take(n)?;
    let a = take(m.checked_mul(n).ok_or("dimension overflow")?)?;
    let b = take(m)?;
    let lower = take(n)?;
    let upper = take(n)?;
    let x = take(n)?;
    if it.next().is_some() {
        return Err("extra input".into());
    }
    let r = quadprog(
        &h,
        &g,
        Linear { a: &a, b: &b, eq },
        Bounds {
            lower: &lower,
            upper: &upper,
        },
        &x,
        method,
        Options::default(),
    );
    if r.status != Status::Converged {
        return Err(format!("{:?}", r.status));
    }
    println!("{:?}", r.x);
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
