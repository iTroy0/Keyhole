//! NemoChonk-Nano's drafting head on the card, without a model file (`kbench nemo head`), on the made-up numbers of `nemo_token.rs`.
//!
//!   kbench nemo head [POS] [ROUNDS]
//!
//! It prints a step of the head's from its call until its logits are in RAM, and by the GPU's clock from its first kernel to its last
//! with the longest of them; then what its entries add to a written token by that clock, beside the whole token with them and without;
//! then the entries of longer runs alone, from their submission to their end.

use crate::nemo_token::Bench;
use keyhole_engine::nemo::exec::Exec;
use keyhole_engine::nemo::plan::{self, Plan, Step};
use keyhole_engine::nemo::shape::Shape;
use keyhole_engine::nemo_kernels::carry::OWN;
use keyhole_engine::search::bench::median;
use std::collections::BTreeMap;
use std::time::Instant;

/// Milliseconds from the first of these times to the last.
fn span(times: &[[u64; 2]]) -> f64 {
    let stamped = || times.iter().filter(|t| t[1] > 0);
    let first = stamped().map(|t| t[0]).min().expect("a step");
    (stamped().map(|t| t[1]).max().expect("a step") - first) as f64 / 1e6
}

/// The steps behind the logits.
fn entries(plan: &Plan) -> usize {
    plan.steps.iter().position(|s| *s == Step::Given).expect("a plan with a head") + 1
}

pub fn head(args: &[String]) {
    let numbers: Vec<usize> = args.iter().filter_map(|a| a.parse().ok()).collect();
    let (from, rounds) = (numbers.first().copied().unwrap_or(100), numbers.get(1).copied().unwrap_or(40));
    let mut bench = Bench::new(Shape { head: true, ..Shape::nano() });
    let draft = |bench: &Bench, nth: usize| plan::draft(&bench.shape, &bench.sizes, &bench.kernels, from + nth, if nth == 0 { bench.copy } else { OWN[(nth - 1) % 2] });

    // Three steps, then the token, as a pass has them.
    let (mut steps, mut spans, mut kinds, mut token, mut added, mut whole) = (vec![], vec![], BTreeMap::<String, Vec<f64>>::new(), vec![], vec![], vec![]);
    for round in 0..rounds + 2 {
        for nth in 0..3 {
            let (plan, copy) = (draft(&bench, nth), bench.copy);
            let warm = round > 1;
            if round % 2 == 0 {
                let (_, took) = bench.token(&plan, |card, plan, part| card.run(plan, part));
                steps.extend(warm.then_some(1e3 * took));
            } else {
                let (times, _) = bench.token(&plan, |card, plan, part| card.timed(plan, part));
                if warm {
                    spans.push(span(&times));
                    let mut one = BTreeMap::<String, f64>::new();
                    for (step, t) in plan.steps.iter().zip(&times) {
                        let Step::Run { kernel, .. } = step else { continue };
                        *one.entry(bench.kernels.list[*kernel].name.clone()).or_default() += (t[1] - t[0]) as f64 / 1e3;
                    }
                    one.into_iter().for_each(|(kind, us)| kinds.entry(kind).or_default().push(us));
                }
            }
            bench.copy = copy;
        }
        bench.pos = from;
        let plan = bench.plan_of(1);
        if round % 2 == 0 {
            let began = Instant::now();
            let (given, took) = bench.token(&plan, |card, plan, part| {
                card.run(plan, part)?;
                card.given();
                Ok(began.elapsed().as_secs_f64())
            });
            if round > 1 {
                token.push(1e3 * given);
                whole.push(1e3 * took);
            }
        } else {
            let (times, _) = bench.token(&plan, |card, plan, part| card.timed(plan, part));
            let behind = entries(&plan);
            let last = times[..behind].iter().map(|t| t[1]).max().expect("a step");
            let end = times.iter().map(|t| t[1]).max().expect("a step");
            if round > 1 {
                added.push((end - last) as f64 / 1e6);
            }
        }
    }
    println!("a step of the head at {from} to {}: {:.3} ms until its logits are in RAM (the median), {:.3} by the GPU's clock; its longest kernels, us:", from + 2, median(&steps), median(&spans));
    let mut kinds: Vec<(String, f64)> = kinds.into_iter().map(|(kind, us)| (kind, median(&us))).collect();
    kinds.sort_by(|a, b| b.1.total_cmp(&a.1));
    kinds.iter().take(8).for_each(|(kind, us)| println!("  {kind:<44} {us:>7.1}"));
    println!("a written token: its logits are in RAM after {:.3} ms, its entries done after {:.3}; by the GPU's clock the entries take {:.3}", median(&token), median(&whole), median(&added));
    for count in [2, 4, 64, 256, 1024] {
        let (mut alone, mut both) = (vec![], vec![]);
        for round in 0..rounds.min(9) + 1 {
            bench.pos = from;
            let mut plan = bench.plan_of(count);
            let (_, took) = bench.token(&plan, |card, plan, part| card.run(plan, part));
            plan.steps.drain(..entries(&plan));
            // On what the run left: `X` is no longer what it was, which changes no time.
            let began = Instant::now();
            bench.card.run(&plan, &mut |_: usize, _: &[u32], _: &mut [f32]| Ok(())).expect("no stage");
            bench.card.ended();
            if round > 0 {
                alone.push(1e3 * began.elapsed().as_secs_f64());
                both.push(1e3 * took);
            }
        }
        println!("{count:>5} positions: the entries alone {:.3} ms, {:.1} us a position; the run with them {:.1} ms", median(&alone), 1e3 * median(&alone) / count as f64, median(&both));
    }
}
