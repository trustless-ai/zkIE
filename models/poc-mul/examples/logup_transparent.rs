//! Transparent LogUp experiment. Full query/value/count columns are disclosed.
//! No GKR, zero knowledge, production encoding or private lookup claim.
use p3_field::{Field, PrimeField64};
use zkie_core::{OpeningVerifier, Transcript};
use zkie_core::pcs::whir::{Backend, Commitment, Opening, Parameters, Scalar};

const N: usize = 256;
const BITS: usize = 8;
struct Proof { roots: [Commitment; 3], columns: [Vec<Scalar>; 3], openings: [Opening; 3] }
fn absorb_statement(t: &mut impl Transcript<Challenge=Scalar>, table: &[Scalar], indices: &[usize]) {
    t.append(b"transparent-indexed-logup-v1", b"");
    t.append(b"table-len", &(table.len() as u64).to_le_bytes());
    for v in table { t.append(b"table-value", &v.as_canonical_u64().to_le_bytes()); }
    t.append(b"query-len", &(indices.len() as u64).to_le_bytes());
    for i in indices { t.append(b"query-index", &(*i as u64).to_le_bytes()); }
}
fn shape(table: &[Scalar], indices: &[usize]) -> bool {
    !table.is_empty() && table.len() <= N && !indices.is_empty() && indices.len() <= N && indices.iter().all(|&i| i < table.len())
}
fn columns(table: &[Scalar], indices: &[usize], values: &[Scalar]) -> Option<[Vec<Scalar>; 3]> {
    if !shape(table, indices) || values.len() != indices.len() { return None; }
    let mut x=vec![Scalar::new(0);N]; let mut y=x.clone(); let mut counts=x.clone();
    for (k,(&i,&v)) in indices.iter().zip(values).enumerate() { x[k]=Scalar::new(i as u64); y[k]=v; counts[i]+=Scalar::new(1); }
    Some([x,y,counts])
}
fn reveal(t: &mut impl Transcript<Challenge=Scalar>, columns: &[Vec<Scalar>;3]) {
    for column in columns { for value in column { t.append(b"disclosed-column", &value.as_canonical_u64().to_le_bytes()); } }
}
fn eval(values: &[Scalar], point: &[Scalar]) -> Scalar {
    let mut a=values.to_vec();
    for r in point { for i in 0..a.len()/2 { a[i]=a[2*i]+*r*(a[2*i+1]-a[2*i]); } a.truncate(a.len()/2); }
    a[0]
}
fn relation(table: &[Scalar], n: usize, c: &[Vec<Scalar>;3], alpha: Scalar, beta: Scalar) -> bool {
    let mut sum=Scalar::new(0);
    for i in 0..n { let d=alpha+c[0][i]+beta*c[1][i]; if d==Scalar::new(0) {return false;} sum+=d.inverse(); }
    for (j,v) in table.iter().enumerate() { let d=alpha+Scalar::new(j as u64)+beta**v; if d==Scalar::new(0) {return false;} sum-=c[2][j]*d.inverse(); }
    sum==Scalar::new(0)
}
fn prove(backend: &Backend, table: &[Scalar], indices: &[usize], values: &[Scalar]) -> Option<Proof> {
    let columns=columns(table,indices,values)?;
    let mut t=backend.context(); absorb_statement(&mut t,table,indices);
    let (r0,d0)=backend.commit(&columns[0],&mut t).ok()?;
    let (r1,d1)=backend.commit(&columns[1],&mut t).ok()?;
    let (r2,d2)=backend.commit(&columns[2],&mut t).ok()?;
    let alpha=t.challenge(b"alpha"); let beta=t.challenge(b"beta");
    if !relation(table,indices.len(),&columns,alpha,beta) {return None;}
    reveal(&mut t,&columns);
    let point:Vec<_>=(0..BITS).map(|_|t.challenge(b"opening-coordinate")).collect();
    let (o0,v0)=backend.open(d0,&point,&mut t).ok()?;
    let (o1,v1)=backend.open(d1,&point,&mut t).ok()?;
    let (o2,v2)=backend.open(d2,&point,&mut t).ok()?;
    if [v0,v1,v2] != [eval(&columns[0],&point),eval(&columns[1],&point),eval(&columns[2],&point)] {return None;}
    Some(Proof { roots:[r0,r1,r2],columns,openings:[o0,o1,o2] })
}
fn verify(backend: &Backend, table: &[Scalar], indices: &[usize], proof: &Proof) -> bool {
    if !shape(table,indices) || proof.columns.iter().any(|c| c.len()!=N) {return false;}
    let mut t=backend.context(); absorb_statement(&mut t,table,indices);
    for r in &proof.roots { if backend.bind_commitment(r,&mut t).is_err() {return false;} }
    let alpha=t.challenge(b"alpha"); let beta=t.challenge(b"beta");
    let c=&proof.columns;
    let Some(expected)=columns(table,indices,&c[1][..indices.len()]) else {return false;};
    if c[0]!=expected[0] || c[2]!=expected[2] || c[1][indices.len()..].iter().any(|v| *v!=Scalar::new(0)) {return false;}
    if !relation(table,indices.len(),c,alpha,beta) {return false;}
    reveal(&mut t,c);
    let point:Vec<_>=(0..BITS).map(|_|t.challenge(b"opening-coordinate")).collect();
    for i in 0..3 { if backend.verify_opening(&proof.roots[i],&point,&eval(&c[i],&point),&proof.openings[i],&mut t).is_err() {return false;} }
    true
}
fn backend() -> Backend { Backend::new(Parameters {version:1,num_variables:BITS,security_bits:32,pow_bits:10}).unwrap() }
fn main() {
    let table:Vec<_>=[2,7,11,19].into_iter().map(Scalar::new).collect();
    let indices=[2,0,2,3];
    let values:Vec<_>=indices.iter().map(|&i|table[i]).collect();
    let b=backend(); let proof=prove(&b,&table,&indices,&values).expect("valid example");
    assert!(verify(&b,&table,&indices,&proof));
    println!("transparent LogUp example verified; disclosed indices, values, counts; test parameters only");
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn oracle_and_defensive_cases() {
        let b=backend(); let table:Vec<_>=[2,7,11,19].into_iter().map(Scalar::new).collect();
        let indices=[2,0,2,3]; let values:Vec<_>=indices.iter().map(|&i|table[i]).collect();
        let mut p=prove(&b,&table,&indices,&values).unwrap();
        assert!(verify(&b,&table,&indices,&p));
        assert_eq!(&p.columns[1][..indices.len()],values.as_slice());
        assert_eq!(p.columns[2][2],Scalar::new(2));
        assert!(!verify(&b,&table,&[0,2,2,3],&p));
        let mut other=table.clone(); other[2]+=Scalar::new(1);
        assert!(!verify(&b,&other,&indices,&p));
        let mut wrong=values.clone(); wrong[1]+=Scalar::new(1);
        assert!(prove(&b,&table,&indices,&wrong).is_none());
        p.columns[1][1]+=Scalar::new(1);
        assert!(!verify(&b,&table,&indices,&p));
        p.columns[1][1]-=Scalar::new(1);
        p.columns[2][2]+=Scalar::new(1);
        assert!(!verify(&b,&table,&indices,&p));
        p.columns[2][2]-=Scalar::new(1);
        p.columns[0][indices.len()]=Scalar::new(1);
        assert!(!verify(&b,&table,&indices,&p));
        p.columns[0][indices.len()]=Scalar::new(0);
        p.columns[1][indices.len()]=Scalar::new(1);
        assert!(!verify(&b,&table,&indices,&p));
        assert!(prove(&b,&table,&[4],&[Scalar::new(0)]).is_none());
    }
}
