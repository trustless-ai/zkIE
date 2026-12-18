//! Reduction of an elementwise product evaluation to two input evaluations.
//! This does not authenticate the output claim or either input commitment.
use crate::{product_sumcheck::ProductField, Transcript};

/// Characteristic must be neither two nor three; inverse_six is 1/6.
pub trait CubicField: ProductField { fn inverse_six() -> Self::Element; }
#[derive(Clone,Debug,PartialEq,Eq)] pub struct Round<E> { pub values: [E;4] }
#[derive(Clone,Debug,PartialEq,Eq)] pub struct Proof<E> { pub rounds: Vec<Round<E>> }
#[derive(Clone,Debug,PartialEq,Eq)] pub struct Terminal<E> { pub point: Vec<E>, pub claim: E, pub weight: E }
#[derive(Clone,Debug,PartialEq,Eq)] pub struct ProverTerminal<E> { pub claim: Terminal<E>, pub left: E, pub right: E }
#[derive(Clone,Copy,Debug,PartialEq,Eq)] pub enum Error { InvalidShape, DimensionTooLarge, WrongRounds, RoundMismatch(usize) }
fn one<F:CubicField>() -> F::Element { F::add(&F::inverse_two(), &F::inverse_two()) }
fn shape(n:usize) -> Result<usize,Error> {
 let n=u32::try_from(n).map_err(|_|Error::DimensionTooLarge)?;
 1usize.checked_shl(n).ok_or(Error::DimensionTooLarge)
}
fn start<F:CubicField,T:Transcript<Challenge=F::Element>>(out:&[F::Element], value:&F::Element,t:&mut T) -> Result<(),Error> {
 let n=u64::try_from(out.len()).map_err(|_|Error::DimensionTooLarge)?;
 t.append(b"zkie-mul-evaluation-sumcheck-v1",b""); t.append(b"variables",&n.to_le_bytes());
 for x in out { t.append(b"output-point-coordinate",&F::encode(x)); }
 t.append(b"output-claim",&F::encode(value)); Ok(())
}
fn absorb<F:CubicField,T:Transcript<Challenge=F::Element>>(m:&Round<F::Element>,t:&mut T)->F::Element {
 for x in &m.values { t.append(b"cubic-round-evaluation",&F::encode(x)); }
 t.challenge(b"mul-sumcheck-challenge")
}
fn evaluate<F:CubicField>(m:&Round<F::Element>,r:&F::Element)->F::Element {
 let [v0,v1,v2,v3]=&m.values;
 let d0=F::sub(v1,v0); let d1=F::sub(v2,v1); let d2=F::sub(v3,v2);
 let dd0=F::sub(&d1,&d0); let dd1=F::sub(&d2,&d1); let ddd=F::sub(&dd1,&dd0);
 let r1=F::sub(r,&one::<F>()); let r2=F::sub(&r1,&one::<F>());
 let q=F::mul(r,&r1);
 F::add(&F::add(v0,&F::mul(r,&d0)),&F::add(&F::mul(&F::mul(&q,&F::inverse_two()),&dd0),
   &F::mul(&F::mul(&F::mul(&q,&r2),&F::inverse_six()),&ddd)))
}
/// Equality-polynomial value, in LSB-first coordinate order.
pub fn equality<F:CubicField>(a:&[F::Element],b:&[F::Element])->Result<F::Element,Error> {
 if a.len()!=b.len() { return Err(Error::InvalidShape); }
 let mut v=one::<F>();
 for (x,y) in a.iter().zip(b) {
  let term=F::add(&F::mul(x,y),&F::mul(&F::sub(&one::<F>(),x),&F::sub(&one::<F>(),y)));
  v=F::mul(&v,&term);
 }
 Ok(v)
}
/// Caller binds statement and both input commitments before invoking this.
/// Returns the honest output MLE evaluation; verifier must supply its own claim.
pub fn prove<F:CubicField,T:Transcript<Challenge=F::Element>>(a:&[F::Element],b:&[F::Element],out:&[F::Element],t:&mut T)
 ->Result<(F::Element,Proof<F::Element>,ProverTerminal<F::Element>),Error> {
 let len=shape(out.len())?; if a.len()!=len || b.len()!=len { return Err(Error::InvalidShape); }
 let mut weights=Vec::with_capacity(len);
 for i in 0..len {
  let mut w=one::<F>(); for (bit,r) in out.iter().enumerate() {
   let factor=if (i>>bit)&1==1 {r.clone()} else {F::sub(&one::<F>(),r)}; w=F::mul(&w,&factor);
  } weights.push(w);
 }
 let sum=(0..len).fold(F::zero(),|s,i|F::add(&s,&F::mul(&weights[i],&F::mul(&a[i],&b[i]))));
 start::<F,T>(out,&sum,t)?;
 let mut x=a.to_vec(); let mut y=b.to_vec(); let mut w=weights;
 let mut rounds=Vec::with_capacity(out.len()); let mut point=Vec::with_capacity(out.len());
 while x.len()>1 {
  let mut vals=std::array::from_fn(|_|F::zero());
  for i in 0..x.len()/2 {
   let dx=F::sub(&x[2*i+1],&x[2*i]); let dy=F::sub(&y[2*i+1],&y[2*i]); let dw=F::sub(&w[2*i+1],&w[2*i]);
   let mut xx=x[2*i].clone(); let mut yy=y[2*i].clone(); let mut ww=w[2*i].clone();
   for val in &mut vals { *val=F::add(val,&F::mul(&ww,&F::mul(&xx,&yy))); xx=F::add(&xx,&dx); yy=F::add(&yy,&dy); ww=F::add(&ww,&dw); }
  }
  let m=Round{values:vals}; let r=absorb::<F,T>(&m,t);
  for i in 0..x.len()/2 {
   x[i]=F::add(&x[2*i],&F::mul(&r,&F::sub(&x[2*i+1],&x[2*i])));
   y[i]=F::add(&y[2*i],&F::mul(&r,&F::sub(&y[2*i+1],&y[2*i])));
   w[i]=F::add(&w[2*i],&F::mul(&r,&F::sub(&w[2*i+1],&w[2*i])));
  }
  x.truncate(x.len()/2); y.truncate(y.len()/2); w.truncate(w.len()/2); rounds.push(m); point.push(r);
 }
 let left=x.remove(0); let right=y.remove(0); let weight=w.remove(0);
 Ok((sum,Proof{rounds},ProverTerminal{claim:Terminal{point,claim:F::mul(&weight,&F::mul(&left,&right)),weight},left,right}))
}
/// Replays the reduction against verifier-owned output claim. Success still
/// requires authenticating both input values and checking weight*left*right.
pub fn verify<F:CubicField,T:Transcript<Challenge=F::Element>>(out:&[F::Element],value:&F::Element,proof:&Proof<F::Element>,t:&mut T)->Result<Terminal<F::Element>,Error> {
 shape(out.len())?; if proof.rounds.len()!=out.len() {return Err(Error::WrongRounds);}
 start::<F,T>(out,value,t)?; let mut claim=value.clone(); let mut point=Vec::with_capacity(out.len());
 for (i,m) in proof.rounds.iter().enumerate() {
  if F::add(&m.values[0],&m.values[1])!=claim {return Err(Error::RoundMismatch(i));}
  let r=absorb::<F,T>(m,t); claim=evaluate::<F>(m,&r); point.push(r);
 }
 let weight=equality::<F>(out,&point)?; Ok(Terminal{point,claim,weight})
}
