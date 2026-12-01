//! MQF search state: per-tile secant/bisection search for the coarsest
//! quantization whose quality score still meets the threshold.

/// Start MQF by minimal non-zero dequantized luma symbol (quality index 0).
const START_MQF: [f64; 9] = [0.0, 65.0, 60.0, 50.0, 40.0, 32.0, 26.0, 22.0, 20.0];
const MIN_SPAN: f64 = 30.0;
const MIN_FLOOR: f64 = 15.0;
const MAX_SPAN: f64 = 30.0;

#[derive(Clone, Copy, Debug)]
pub struct Prev {
    pub mqf: f64,
    pub score: f64,
}

pub struct MqfLogic {
    pub min_static: f64,
    pub max_static: f64,
    pub cur: f64,
    pub org: f64,
    pub confidence: f64,
    pub step: f64,
    pub min: f64,
    pub max: f64,
    pub qmin: f64,
    pub qmax: f64,
    pub iter: usize,
    pub prev: Vec<Prev>,
    pub max_iter: usize,
    /// Use a wider bisection epsilon / neighbour step tracking.
    pub p6: bool,
    pub w: usize,
    pub h: usize,
    /// grid[n][m] of selected tile MQFs (-1 = unset).
    pub grid: Vec<Vec<f64>>,
    pub smooth: Vec<Vec<f64>>,
}

impl MqfLogic {
    pub fn new(min_iq_symbol: i32, w: usize, h: usize, max_iter: usize) -> Self {
        let idx = (min_iq_symbol as f64).min(8.01) as usize;
        let new = START_MQF[idx.min(8)];
        let mut min = new - MIN_SPAN;
        if new - MIN_SPAN <= MIN_FLOOR {
            min = MIN_FLOOR;
        }
        let mut max = MAX_SPAN + new;
        if 95.0 <= max {
            max = 95.0;
        }
        MqfLogic {
            min_static: min,
            max_static: max,
            cur: new,
            org: 0.0,
            confidence: 0.5,
            step: 8.0,
            min: 0.0,
            max: 0.0,
            qmin: 0.0,
            qmax: 0.0,
            iter: 0,
            prev: vec![
                Prev {
                    mqf: 0.0,
                    score: 0.0
                };
                max_iter
            ],
            max_iter,
            p6: true,
            w,
            h,
            grid: vec![vec![-1.0; w]; h],
            smooth: vec![vec![0.0; w]; h],
        }
    }

    /// Starting MQF for tile (m = column, n = row), from already-processed neighbours.
    pub fn set_tile(&mut self, m: usize, n: usize) {
        if m == 0 && n == 0 {
            return;
        }
        self.cur = 0.0;
        if n < 1 {
            if m > 0 {
                self.cur = self.grid[n][m - 1];
            }
        } else if m < 1 {
            self.cur = self.grid[n - 1][m];
        } else {
            let above = self.grid[n - 1][m];
            let left = self.grid[n][m - 1];
            let avg = (above + left) * 0.5;
            let mut r = (avg.abs() + 0.5) as i32;
            if avg < 0.0 {
                r = -r;
            }
            self.cur = r as f64;
            if self.p6 {
                let d = (above - left).abs() * 0.5;
                self.step = if d <= self.step { self.step } else { d };
            }
        }
    }

    pub fn set_min_max(&mut self) {
        self.org = self.cur;
        self.min = self.min_static;
        self.max = self.max_static;
        self.qmin = self.min_static;
        self.qmax = self.max_static;
    }

    pub fn visited(&self, mqf: f64, iter: usize) -> bool {
        self.prev[..iter].iter().any(|p| (p.mqf - mqf).abs() < 0.01)
    }

    fn best_valid(&self, n: usize, thr: f64, score: f64, mqf: f64) -> f64 {
        let mut best = 100.0f64;
        for p in &self.prev[..n] {
            if thr < p.score && p.mqf < best {
                best = p.mqf;
            }
        }
        if thr < score && mqf < best {
            best = mqf;
        }
        best
    }

    fn secant(&mut self, mqf: f64, score: f64, thr: f64, finished: &mut bool) {
        let n = self.iter;
        let prev = &self.prev[..n];
        if thr < score {
            let min_score =
                prev.iter().fold(
                    4026531839.0f64,
                    |a, p| if a <= p.score { a } else { p.score },
                );
            if thr < min_score {
                let min_mqf = prev
                    .iter()
                    .fold(4294967295.0f64, |a, p| if a <= p.mqf { a } else { p.mqf });
                self.cur = (if mqf <= min_mqf { mqf } else { min_mqf }) - 4.0;
                return;
            }
        } else if score < thr {
            let max_score = prev
                .iter()
                .fold(-1.0f64, |a, p| if p.score <= a { a } else { p.score });
            if max_score < thr {
                let max_mqf = prev
                    .iter()
                    .fold(-1.0f64, |a, p| if p.mqf <= a { a } else { p.mqf });
                self.cur = (if max_mqf <= mqf { mqf } else { max_mqf }) + 4.0;
                return;
            }
        }
        // bracket between the current point and the most recent point on the other side
        let (a, da, b, db);
        if thr <= score {
            b = mqf;
            db = score - thr;
            let mut found = (-1.0, -1.0);
            for p in prev.iter().rev() {
                if p.score < thr {
                    found = (p.mqf, p.score - thr);
                    break;
                }
            }
            a = found.0;
            da = found.1;
        } else {
            a = mqf;
            da = score - thr;
            let mut found = (-1.0, -1.0);
            for p in prev.iter().rev() {
                if thr < p.score {
                    found = (p.mqf, p.score - thr);
                    break;
                }
            }
            b = found.0;
            db = found.1;
        }
        let eps = if self.p6 { 0.5 } else { 0.1 };
        if (a - b).abs() < eps {
            *finished = true;
            self.cur = self.best_valid(n, thr, score, mqf);
            return;
        }
        let x = (a * db - da * b) / (db - da);
        self.cur = x;
        if a <= x && x <= b {
            let d = if self.p6 { 1.0 } else { 0.5 };
            if d <= (mqf - x).abs() {
                return;
            }
        }
        self.cur = (a + b) * 0.5;
    }

    /// One iteration of the per-tile search. Returns `finished`.
    pub fn update(&mut self, score: f64, thr: f64, tol: f64, iter: usize, mqf: &mut f64) -> bool {
        let last = self.max_iter - 1;
        self.iter = iter;
        let mut finished;
        if (score - thr).abs() < tol {
            finished = true;
            self.cur = *mqf;
        } else if iter == last {
            finished = true;
            self.cur = self.best_valid(iter, thr, score, *mqf);
        } else {
            finished = false;
            if iter == 0 {
                if 0.0 <= score - thr {
                    self.cur = *mqf - self.step;
                } else {
                    self.cur = *mqf + self.step;
                }
            } else {
                self.secant(*mqf, score, thr, &mut finished);
            }
            if self.min <= self.cur {
                if self.max < self.cur {
                    self.cur = self.max;
                }
            } else {
                self.cur = self.min;
            }
        }
        let rec = if finished {
            *mqf = self.cur;
            self.cur
        } else {
            *mqf
        };
        self.prev[iter] = Prev { mqf: rec, score };
        finished
    }

    /// Step-size / confidence adaptation after a tile (laqspl).
    pub fn adapt(&mut self, m: usize, n: usize, evals: usize, mqf: f64) {
        let org = self.org;
        if mqf == org {
            let c = self.confidence + 0.1;
            self.confidence = if 0.9 <= c { 0.9 } else { c };
        } else {
            if m + n == 0 {
                self.step *= 0.5;
            } else if evals >= 3 {
                let d = (org - mqf).abs();
                let conf = if self.confidence <= 0.5 {
                    0.5
                } else {
                    self.confidence
                };
                if (d - self.step).abs() < 2e-6 || (d <= self.step && self.step != d) {
                    self.step *= conf;
                } else {
                    self.step /= conf;
                }
            }
            let c = self.confidence - 0.1;
            self.confidence = if c <= 0.1 { 0.1 } else { c };
        }
    }

    /// Fill unset (-1) entries of the last row / column.
    pub fn handle_last_row_col(&mut self) {
        let (w, h) = (self.w, self.h);
        let g = &mut self.grid;
        if h >= 2 {
            if w >= 2 && g[h - 1][w - 1] == -1.0 {
                let mut v = g[h - 1][w - 2];
                if v == -1.0 {
                    v = g[h - 2][w - 1];
                }
                if v != -1.0 {
                    g[h - 1][w - 1] = v;
                }
            }
            if w >= 1 {
                for j in 0..w {
                    if g[h - 1][j] == -1.0 {
                        g[h - 1][j] = g[h - 2][j];
                    }
                }
            }
        }
        if w > 1 {
            for i in 0..h {
                if g[i][w - 1] == -1.0 {
                    g[i][w - 1] = g[i][w - 2];
                }
            }
        }
    }

    pub fn smooth(&mut self, image_mqf: f64) {
        let (w, h) = (self.w, self.h);
        for x in 0..w {
            for y in 0..h {
                let left = if x > 0 { self.grid[y][x - 1] } else { 0.0 };
                let above = if y > 0 { self.grid[y - 1][x] } else { 0.0 };
                let below = if y + 1 < h { self.grid[y + 1][x] } else { 0.0 };
                let right = if x + 1 < w { self.grid[y][x + 1] } else { 0.0 };
                let mut m = if below <= above { above } else { below };
                if m <= right {
                    m = right;
                }
                if m <= left {
                    m = left;
                }
                let mut d = m - 4.0;
                let cur = self.grid[y][x];
                if d <= cur {
                    d = cur;
                }
                let mut s = image_mqf - 12.0;
                if s <= d {
                    s = d;
                }
                self.smooth[y][x] = s;
            }
        }
    }
}
