//! Numeric study only: no proof, Model implementation or production rounding.
//! Native calculation is tanh(x+y); inputs are a fixed, exhaustive grid.
#[derive(Clone, Copy, Debug)]
enum Rounding { NearestAway, TowardZero }
impl Rounding {
    fn quantize(self, value: f64, scale: i32) -> i32 {
        let scaled = value * f64::from(scale);
        match self { Self::NearestAway => scaled.round() as i32, Self::TowardZero => scaled.trunc() as i32 }
    }
}
#[derive(Debug)]
struct Stats { cases: usize, residual_nonzero: usize, residual_max: i32, max_error: f64, square_error: f64, table_entries: usize }

fn study(scale: i32, rounding: Rounding) -> Stats {
    assert!([8,16,32].contains(&scale));
    // Candidate table covers the complete integer range [-8*scale,8*scale].
    // Table entries are candidate quantized outputs, not approved constants.
    let bound=8*scale;
    let table: Vec<i32>=(-bound..=bound).map(|i| rounding.quantize((f64::from(i)/f64::from(scale)).tanh(),scale)).collect();
    let mut stats=Stats{cases:0,residual_nonzero:0,residual_max:0,max_error:0.0,square_error:0.0,table_entries:table.len()};
    // 257 x 257 samples, each exact in binary: [-4,4] in steps of 1/32.
    for i in -128..=128 { for j in -128..=128 {
        let x=f64::from(i)/32.0; let y=f64::from(j)/32.0;
        let native_sum=x+y;
        let separate=rounding.quantize(x,scale)+rounding.quantize(y,scale);
        let boundary=rounding.quantize(native_sum,scale);
        assert!(separate.abs()<=bound && boundary.abs()<=bound);
        let residual=(separate-boundary).abs();
        if residual!=0 {stats.residual_nonzero+=1;}
        stats.residual_max=stats.residual_max.max(residual);
        // Here the table uses the quantized native boundary; using separate
        // inputs would require proving the potentially nonzero residual.
        let approx=f64::from(table[(boundary+bound) as usize])/f64::from(scale);
        let error=(approx-native_sum.tanh()).abs();
        stats.max_error=stats.max_error.max(error); stats.square_error+=error*error; stats.cases+=1;
    }}
    stats
}
fn main() {
    println!("numeric candidate study: tanh(x+y), no proof; f64 tanh, exhaustive grid, empirical errors");
    println!("scale,rounding,cases,table_entries,table_i32_bytes,add_residual_nonzero,add_residual_max,max_abs_error,rmse");
    for scale in [8,16,32] {for rounding in [Rounding::NearestAway,Rounding::TowardZero] {
        let s=study(scale,rounding);
        println!("{scale},{rounding:?},{},{},{},{},{},{:.9},{:.9}",s.cases,s.table_entries,s.table_entries*4,s.residual_nonzero,s.residual_max,s.max_error,(s.square_error/s.cases as f64).sqrt());
    }}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_ties_and_exact_boundaries_are_explicit() {
        assert_eq!(Rounding::NearestAway.quantize(0.0625,8),1);
        assert_eq!(Rounding::NearestAway.quantize(-0.0625,8),-1);
        assert_eq!(Rounding::TowardZero.quantize(0.0625,8),0);
        assert_eq!(Rounding::TowardZero.quantize(-0.0625,8),0);
        for r in [Rounding::NearestAway,Rounding::TowardZero] {assert_eq!(r.quantize(4.0,8),32);assert_eq!(r.quantize(-4.0,8),-32);}
    }
    #[test]
    fn fixed_grid_and_table_extent_are_checked() {
        let s=study(8,Rounding::NearestAway);
        assert_eq!(s.cases,257*257); assert_eq!(s.table_entries,129);
        assert!(s.residual_nonzero>0); assert_eq!(s.residual_max,1);
        assert!(s.max_error.is_finite() && s.square_error.is_finite());
    }
}
